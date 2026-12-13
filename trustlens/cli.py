"""
Command-line interface - run a full audit without an IDE or a browser.

Examples
--------
    python -m trustlens.cli --synthetic
    python -m trustlens.cli --data data/hmda_2024_state.csv --attribute race_group
    python -m trustlens.cli --data my.csv --cost 5 --model XGBoost --out reports/audit.md
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from . import config as C
from .carbon import CarbonLog, track
from .data import clean_hmda, load_csv, summarise
from .explain import compute_shap, global_importance
from .fairness import mitigate, tradeoff_table
from .report import build_report
from .segments import segment
from .synthetic import generate_hmda_like
from .train import MODEL_NAMES, train_models


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="trustlens", description="Explainable & responsible loan-model audit")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="HMDA public LAR CSV file")
    src.add_argument("--synthetic", action="store_true", help="use generated HMDA-shaped demo data")
    p.add_argument("--rows", type=int, default=50_000, help="stratified sample size (default 50k)")
    p.add_argument("--model", choices=MODEL_NAMES, default=None, help="model to audit (default: lowest validation cost)")
    p.add_argument("--attribute", choices=list(C.SENSITIVE_ATTRIBUTES), default="age_group")
    p.add_argument("--constraint", choices=["Equalised odds", "Demographic parity"], default="Equalised odds")
    p.add_argument("--cost", type=float, default=5.0, help="cost of a false approval relative to a false denial")
    p.add_argument("--out", type=Path, default=Path("reports/trustlens_audit.md"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    args = parse_args(argv)
    log = CarbonLog()
    pd.set_option("display.width", 160)

    raw = generate_hmda_like(max(args.rows, 20_000)) if args.synthetic else load_csv(args.data)
    df, rep = clean_hmda(raw, sample_size=args.rows)
    print(f"[data] {len(df):,} applications, approval rate {df[C.TARGET].mean():.1%}")

    with track(log, "Train models"):
        tr = train_models(df, cost_false_approval=args.cost)
    name = args.model or tr.best_name
    print("\n[models]\n", tr.leaderboard.round(3).to_string(index=False))

    with track(log, "SHAP explanations"):
        sr = compute_shap(tr.models[name], tr.X_test, tr.numeric, tr.categorical)
    imp = global_importance(sr)
    print("\n[top drivers]\n", imp.head(5).round(3).to_string(index=False))

    with track(log, "Fairness mitigation"):
        base, mits = mitigate(tr, name, args.attribute, args.constraint)
    table = tradeoff_table(base, mits, name)
    print(f"\n[fairness: {args.attribute}] rating = {base.rating[1]}\n", table.round(3).to_string(index=False))

    with track(log, "Clustering"):
        pred = tr.models[name].predict(tr.X_test)[sr.index]
        seg = segment(sr, tr.y_test.values[sr.index], pred,
                      tr.s_test.iloc[sr.index].reset_index(drop=True), projection="PCA")
    print("\n[segments]\n", seg.profiles.drop(columns=["Main drivers"]).round(3).to_string(index=False))

    ctx = {"source": "synthetic demo data" if args.synthetic else args.data.name,
           "summary": summarise(df), "cleaning": rep.as_frame(),
           "leaderboard": tr.leaderboard, "model_name": name,
           "threshold": tr.models[name].threshold, "costs": (args.cost, 1.0),
           "importance": imp, "fairness_attr": C.SENSITIVE_ATTRIBUTES[args.attribute],
           "fairness_table": table, "fairness_by_group": base.by_group,
           "fairness_after_by_group": [(m.name, m.audit.by_group) for m in mits], "rating": base.rating,
           "segments": seg.profiles, "carbon_totals": log.totals(), "carbon_table": log.as_frame()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_report(ctx), encoding="utf-8")
    t = log.totals()
    print(f"\n[carbon] {t['seconds']:.1f}s, {t['wh']:.3f} Wh, {t['g_co2']:.4f} g CO2e")
    print(f"[report] written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
