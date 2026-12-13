"""
Data loading and cleaning for HMDA public LAR files.

Pipeline (each step is logged so the UI can show exactly what happened):
    1. normalise column names (hyphens -> underscores, lower case)
    2. keep only decided applications (approved or denied) and build the target
    3. apply like-for-like population filters (home purchase, first lien, ...)
    4. convert HMDA's text/binned fields into numbers
    5. engineer features (loan_to_income, has_co_applicant)
    6. derive simplified sensitive-attribute groups for fairness auditing
    7. drop leakage columns and rows missing the core inputs
    8. optional stratified sample to keep laptops / free tiers responsive
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case names and replace hyphens/spaces with underscores."""
    df = df.copy()
    df.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in df.columns]
    return df


# Columns without which the pipeline cannot work at all.
REQUIRED_COLUMNS = ["action_taken", "loan_amount", "income", "loan_type"]

# Alternative spellings seen in different HMDA exports -> TrustLens name.
COLUMN_ALIASES = {
    "loan_to_value_ratio": "combined_loan_to_value_ratio",
    "cltv": "combined_loan_to_value_ratio",
    "combined_ltv": "combined_loan_to_value_ratio",
    "debt_to_income": "debt_to_income_ratio",
    "dti_ratio": "debt_to_income_ratio",
}


def to_numeric(series: pd.Series) -> pd.Series:
    """HMDA uses 'NA', 'Exempt' and blanks for missing values -> NaN."""
    return pd.to_numeric(series.replace({"Exempt": np.nan, "NA": np.nan, "": np.nan}),
                         errors="coerce")


def parse_dti(value) -> float:
    """
    Convert HMDA's binned debt-to-income ratio into a single number.

    Public bins: '<20%', '20%-<30%', '30%-<36%', '36'..'49' (exact),
    '50%-60%', '>60%', 'NA', 'Exempt'. Ranges are mapped to their midpoint;
    open-ended bins use a reasonable representative value.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    mapping = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0,
               "50%-60%": 55.0, ">60%": 65.0}
    if s in mapping:
        return mapping[s]
    try:
        return float(s)          # exact values 36..49
    except ValueError:
        return np.nan            # 'NA', 'Exempt', anything unexpected


def race_groups(df: pd.DataFrame) -> pd.Series:
    """
    Combine derived_ethnicity and derived_race into one audit group
    (vectorised with np.select so it is fast on large state files).
    Hispanic ethnicity takes precedence, mirroring common fair-lending practice.
    """
    eth = df.get("derived_ethnicity", pd.Series("", index=df.index)).astype(str)
    race = df.get("derived_race", pd.Series("", index=df.index)).astype(str)
    conditions = [
        eth == "Hispanic or Latino",
        race == "White",
        race == "Black or African American",
        race == "Asian",
        race.isin(["Race Not Available", "Free Form Text Only", "", "nan"]),
        race == "Joint",
    ]
    choices = ["Hispanic", "White", "Black", "Asian", "Not available", "Joint"]
    return pd.Series(np.select(conditions, choices, default="Other"), index=df.index)


AGE_MAP = {"<25": "Under 25", "25-34": "25-34", "35-44": "35-44", "45-54": "45-54",
           "55-64": "55-64", "65-74": "65-74", ">74": "75+"}


# ---------------------------------------------------------------------------
# Cleaning report (displayed in the UI)
# ---------------------------------------------------------------------------
@dataclass
class CleaningReport:
    steps: list[tuple[str, int]] = field(default_factory=list)
    leakage_removed: list[str] = field(default_factory=list)
    filters_skipped: list[str] = field(default_factory=list)
    derived: list[str] = field(default_factory=list)       # columns rebuilt because they were missing

    def log(self, step: str, rows: int) -> None:
        self.steps.append((step, rows))

    def as_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.steps, columns=["Step", "Rows remaining"])
        df["Rows removed"] = (-df["Rows remaining"].diff()).fillna(0).astype(int)
        return df


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def load_csv(path_or_buffer) -> pd.DataFrame:
    """Read an HMDA CSV as strings (types are fixed during cleaning)."""
    return pd.read_csv(path_or_buffer, dtype=str, low_memory=False)


def clean_hmda(raw: pd.DataFrame, apply_population_filters: bool = True,
               sample_size: int | None = 50_000,
               random_state: int = C.RANDOM_STATE) -> tuple[pd.DataFrame, CleaningReport]:
    """Turn a raw HMDA LAR extract into a model-ready table."""
    rep = CleaningReport()
    df = normalise_columns(raw)
    df = df.rename(columns={a: c for a, c in COLUMN_ALIASES.items()
                            if a in df.columns and c not in df.columns})
    rep.log("Raw file loaded", len(df))

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "This file is missing required HMDA columns: " + ", ".join(missing)
            + ". Make sure you downloaded the loan-level dataset (Download Dataset), "
              "not a summary table. Columns found: " + ", ".join(sorted(df.columns)[:40]))
    action = to_numeric(df["action_taken"])
    df = df[action.isin(C.APPROVED_CODES | C.DENIED_CODES)].copy()
    df[C.TARGET] = to_numeric(df["action_taken"]).isin(C.APPROVED_CODES).astype(int)
    rep.log("Kept approved/denied decisions (dropped withdrawn, incomplete, purchased)", len(df))

    # -- 2. like-for-like population -------------------------------------------
    if apply_population_filters:
        for col, allowed in C.POPULATION_FILTERS.items():
            if col not in df.columns:
                rep.filters_skipped.append(col)
                continue
            df = df[to_numeric(df[col]).isin(allowed)]
        dcol, dval = C.DWELLING_FILTER
        if dcol in df.columns:
            df = df[df[dcol] == dval]
        else:
            rep.filters_skipped.append(dcol)
        rep.log("Like-for-like filter: home purchase, first lien, owner-occupied, single family", len(df))

    # -- 3. numeric conversion ---------------------------------------------------
    for col in ["loan_amount", "income", "property_value", "combined_loan_to_value_ratio",
                "loan_term", "tract_to_msa_income_percentage",
                "ffiec_msa_md_median_family_income", C.PROXY_FEATURE]:
        if col in df.columns:
            df[col] = to_numeric(df[col])
    df["dti"] = df["debt_to_income_ratio"].map(parse_dti) if "debt_to_income_ratio" in df else np.nan

    # Loan-to-value: use the reported combined LTV; if the column is absent,
    # derive it from loan amount and property value (both in dollars).
    if "combined_loan_to_value_ratio" not in df.columns:
        if "property_value" in df.columns:
            df["combined_loan_to_value_ratio"] = df["loan_amount"] / df["property_value"] * 100
            rep.derived.append("combined_loan_to_value_ratio (from loan_amount / property_value)")
        else:
            df["combined_loan_to_value_ratio"] = np.nan
            rep.derived.append("combined_loan_to_value_ratio (unavailable - left empty)")
    if "property_value" not in df.columns:
        df["property_value"] = np.nan

    # Income <= 0 is not meaningful for affordability ratios.
    df.loc[df["income"] <= 0, "income"] = np.nan

    # -- 4. engineered features --------------------------------------------------
    df["loan_to_income"] = df["loan_amount"] / (df["income"] * 1000)
    co_age = df.get("co_applicant_age", pd.Series("9999", index=df.index)).astype(str)
    df["has_co_applicant"] = np.where(co_age == "9999", "No", "Yes")
    df["loan_type"] = df["loan_type"].astype(str).map(C.LOAN_TYPE_LABELS).fillna("Other")
    if "applicant_credit_score_type" in df.columns:
        df["applicant_credit_score_type"] = df["applicant_credit_score_type"].astype(str)

    # -- 5. sensitive groups (audit only) ---------------------------------------
    df["race_group"] = race_groups(df)
    df["sex_group"] = df.get("derived_sex", pd.Series("Sex Not Available", index=df.index)) \
        .replace({"Sex Not Available": "Not available"})
    df["age_group"] = df.get("applicant_age", pd.Series("8888", index=df.index)).map(AGE_MAP) \
        .fillna("Not available")

    # -- 6. leakage + missing core inputs ---------------------------------------
    rep.leakage_removed = [c for c in C.LEAKAGE_COLUMNS if c in df.columns]
    # Only insist on inputs that actually contain data in this file.
    core = [c for c in ["loan_amount", "income", "combined_loan_to_value_ratio", "dti"]
            if c in df.columns and df[c].notna().any()]
    df = df.dropna(subset=core)
    rep.log("Dropped rows missing loan amount, income, loan-to-value or DTI", len(df))

    # Trim extreme values (data-entry errors) at the 0.5th / 99.5th percentiles.
    for col in ["loan_amount", "income", "property_value", "combined_loan_to_value_ratio",
                "loan_to_income"]:
        if col not in df.columns or df[col].isna().all():
            continue
        lo, hi = df[col].quantile([0.005, 0.995])
        df = df[df[col].between(lo, hi) | df[col].isna()]
    rep.log("Removed extreme outliers (outside 0.5%-99.5% range)", len(df))

    keep = (C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES + [C.PROXY_FEATURE]
            + list(C.SENSITIVE_ATTRIBUTES) + [C.TARGET])
    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
    # Drop optional inputs that are completely empty in this file (e.g. not exported).
    empty = [c for c in C.NUMERIC_FEATURES + [C.PROXY_FEATURE] if c in df.columns and df[c].isna().all()]
    if empty:
        df = df.drop(columns=empty)
        rep.derived += [f"{c} (empty in this file - not used)" for c in empty]

    # -- 7. optional stratified sample -----------------------------------------
    if sample_size and len(df) > sample_size:
        # train_test_split with stratify keeps the approve/deny ratio identical.
        df, _ = train_test_split(df, train_size=sample_size, stratify=df[C.TARGET],
                                 random_state=random_state)
        df = df.reset_index(drop=True)
        rep.log(f"Stratified sample for speed ({sample_size:,} rows)", len(df))

    if df[C.TARGET].nunique() < 2:
        raise ValueError("After cleaning, only one outcome class remains - check the file and filters.")
    return df, rep


def summarise(df: pd.DataFrame) -> dict:
    """Headline numbers for the Data page and the report."""
    return {
        "rows": int(len(df)),
        "approval_rate": float(df[C.TARGET].mean()),
        "denial_rate": float(1 - df[C.TARGET].mean()),
        "n_features": len(C.NUMERIC_FEATURES) + len(C.CATEGORICAL_FEATURES),
    }


def group_outcomes(df: pd.DataFrame, attribute: str, min_count: int = 30) -> pd.DataFrame:
    """Observed approval rate per group in the data itself (before any model)."""
    g = df.groupby(attribute)[C.TARGET].agg(["count", "mean"]).reset_index()
    g.columns = [attribute, "Applications", "Approval rate"]
    g = g[g["Applications"] >= min_count].sort_values("Approval rate", ascending=False)
    return g
