"""
Audit report ("model card") generation.

The report is assembled ONLY from numbers TrustLens has measured, using a
fixed template - nothing is invented. Sections that have not been run yet
are marked as such, so a partial audit is never mistaken for a full one.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra deps)."""
    if df is None or df.empty:
        return "_No data._"
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


NOT_RUN = "_This stage has not been run in the current session._"


def build_report(ctx: dict) -> str:
    """
    ctx keys (all optional except 'source'):
      source, summary, cleaning, leaderboard, model_name, threshold, costs,
      importance, fairness_attr, fairness_table, fairness_by_group, fairness_after_by_group, rating,
      segments, carbon_totals, carbon_table
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = ["# TrustLens audit report", "",
           f"*Generated {now}. Data source: {ctx['source']}.*", ""]

    # 1. Data -------------------------------------------------------------------
    out += ["## 1. Data", ""]
    s = ctx.get("summary")
    if s:
        out += [f"- Applications analysed: **{s['rows']:,}**",
                f"- Observed approval rate: **{s['approval_rate']:.1%}** "
                f"(denial rate {s['denial_rate']:.1%})",
                f"- Model inputs: {s['n_features']} (protected attributes are used for auditing only)", ""]
        if ctx.get("cleaning") is not None:
            out += ["**Cleaning steps**", "", md_table(ctx["cleaning"], "{:,.0f}"), ""]
    else:
        out += [NOT_RUN, ""]

    # 2. Model ------------------------------------------------------------------
    out += ["## 2. Model performance (held-out test set)", ""]
    if ctx.get("leaderboard") is not None:
        cfa, cfd = ctx["costs"]
        out += [f"Selected model: **{ctx['model_name']}**, approval threshold "
                f"**{ctx['threshold']:.2f}**, chosen to minimise expected cost with a false approval "
                f"costing {cfa:g}x a false denial.", "",
                md_table(ctx["leaderboard"]), ""]
    else:
        out += [NOT_RUN, ""]

    # 3. Explanations -----------------------------------------------------------
    out += ["## 3. What drives decisions (SHAP)", ""]
    if ctx.get("importance") is not None:
        imp = ctx["importance"][["label", "mean_abs_shap"]].head(8)
        imp.columns = ["Feature", "Mean |SHAP|"]
        out += [md_table(imp), ""]
    else:
        out += [NOT_RUN, ""]

    # 4. Fairness ---------------------------------------------------------------
    out += ["## 4. Fairness audit", ""]
    if ctx.get("fairness_table") is not None:
        colour, label = ctx["rating"]
        out += [f"Protected attribute audited: **{ctx['fairness_attr']}**. "
                f"Baseline rating: **{label}** (four-fifths rule reference: disparate impact ratio >= 0.80).", "",
                "**By group (original model)**", "", md_table(ctx["fairness_by_group"]), "",
                "**Mitigation comparison**", "", md_table(ctx["fairness_table"]), "",
                "False denial is a model denial on an application the lender approved.", ""]
        for method, groups in ctx.get("fairness_after_by_group", []):
            out += [f"**By group after {method}**", "", md_table(groups), ""]
    else:
        out += [NOT_RUN, ""]

    # 5. Segments ---------------------------------------------------------------
    out += ["## 5. Error segments (clustering of SHAP values)", ""]
    if ctx.get("segments") is not None:
        out += [md_table(ctx["segments"]), ""]
    else:
        out += [NOT_RUN, ""]

    # 6. Environmental ------------------------------------------------------------
    out += ["## 6. Environmental footprint (CodeCarbon estimate)", ""]
    ct = ctx.get("carbon_totals")
    if ct and ct["seconds"] > 0:
        out += [f"Total compute this session: **{ct['seconds']:.1f} s**, "
                f"**{ct['wh']:.3f} Wh**, **{ct['g_co2']:.4f} g CO2e** (UK grid intensity).", "",
                md_table(ctx["carbon_table"], "{:.4f}"), ""]
    else:
        out += [NOT_RUN, ""]

    # 7. Limitations ------------------------------------------------------------
    out += ["## 7. Known limitations", "",
            "- Public HMDA data does not include credit scores, so some differences between groups "
            "may reflect creditworthiness the model cannot see. Disparities are therefore *indicators* "
            "for investigation, not proof of discrimination.",
            "- The label is the lender's historical decision. The model learns past lending behaviour, "
            "including any bias in it (label bias).",
            "- Fairness metrics can conflict: improving one (e.g. demographic parity) can worsen another "
            "(e.g. equalised odds). The choice of metric is a policy decision, not a purely technical one.",
            "- Group-specific thresholds (ThresholdOptimizer) require the protected attribute at decision "
            "time, which may be unlawful in production.",
            "- Small groups produce unstable estimates; groups below the minimum size were excluded.",
            "", "## 8. Intended use", "",
            "Decision *support* and model auditing only. Not for fully automated credit decisions "
            "without meaningful human review and a route for applicants to challenge outcomes.", ""]
    return "\n".join(out)


def build_json(ctx: dict) -> str:
    """Machine-readable version of the key metrics."""
    def clean(v):
        if isinstance(v, pd.DataFrame):
            return v.replace({np.nan: None}).to_dict(orient="records")
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, (list, tuple)):
            return [clean(item) for item in v]
        return v
    return json.dumps({k: clean(v) for k, v in ctx.items()}, indent=2, default=str)
