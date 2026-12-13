"""
Synthetic data in the exact *raw* HMDA public LAR format.

Why this exists
---------------
* lets the app, tests and CI run without downloading a multi-GB file;
* gives a controlled "ground truth": we KNOW which biases were planted,
  so we can check that TrustLens detects them.

How it is generated (all numbers are illustrative, not real statistics)
-----------------------------------------------------------------------
* A hidden credit score drives approval but is NOT written to the file -
  exactly like real HMDA, where credit scores are withheld. Structural
  inequality is simulated by shifting that score for some groups and by
  linking it to neighbourhood (tract) characteristics.
* A small *direct* penalty for some groups is also planted so the fairness
  audit has something to find even after controlling for the inputs.

The output is clearly synthetic and must never be presented as real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _dti_bin(x: float) -> str:
    """Re-create HMDA's public DTI binning from an exact value."""
    if x < 20:
        return "<20%"
    if x < 30:
        return "20%-<30%"
    if x < 36:
        return "30%-<36%"
    if x < 50:
        return str(int(x))
    if x <= 60:
        return "50%-60%"
    return ">60%"


def _age_bin(age: float) -> str:
    for upper, label in [(25, "<25"), (35, "25-34"), (45, "35-44"), (55, "45-54"),
                         (65, "55-64"), (75, "65-74")]:
        if age < upper:
            return label
    return ">74"


def generate_hmda_like(n: int = 25_000, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Return a raw (string-typed) DataFrame shaped like an HMDA state extract."""
    rng = np.random.default_rng(seed)

    # --- demographics -------------------------------------------------------
    race_choices = ["White", "Hispanic", "Black", "Asian", "Not available", "Other"]
    race = rng.choice(race_choices, size=n, p=[0.60, 0.14, 0.11, 0.08, 0.06, 0.01])
    sex = rng.choice(["Male", "Female", "Joint", "Sex Not Available"], size=n,
                     p=[0.42, 0.30, 0.23, 0.05])
    age = np.clip(rng.normal(41, 12, n), 19, 85)

    # --- neighbourhood ----------------------------------------------------------
    minority_mean = np.select([race == "White"], [0.22], default=0.52)
    tract_minority = np.clip(rng.beta(2, 2, n) * 0.6 + minority_mean - 0.3, 0.01, 0.99) * 100
    tract_income_pct = np.clip(rng.normal(115 - 0.6 * tract_minority, 25), 30, 250)
    msa_income = rng.choice([78_000, 92_000, 105_000, 121_000], size=n)

    # --- hidden credit score (NOT exported) -------------------------------------
    score_shift = np.select([race == "Black", race == "Hispanic"], [-28, -15], default=0)
    credit = np.clip(rng.normal(722, 48, n) + score_shift - 0.25 * (tract_minority - 30), 540, 850)

    # --- financials ---------------------------------------------------------------
    income = np.exp(rng.normal(4.45, 0.45, n)) * (tract_income_pct / 100) ** 0.35   # $000s
    lti = np.clip(rng.lognormal(np.log(3.3), 0.30, n), 0.8, 8.0)
    loan_amount = np.round(income * 1000 * lti / 10_000) * 10_000 + 5_000          # midpoint rounding
    ltv = np.clip(rng.beta(6, 1.6, n) * 100 + rng.normal(0, 3, n), 25, 103)
    property_value = np.round(loan_amount / (ltv / 100) / 10_000) * 10_000 + 5_000
    dti = np.clip(22 + 6.5 * (lti - 3) + rng.normal(0, 7, n), 5, 75)
    fha = (credit < 680) | (ltv > 96)
    loan_type = np.where(fha & (rng.random(n) < 0.7), "2",
                         rng.choice(["1", "1", "1", "3", "4"], size=n))
    loan_term = rng.choice(["360", "360", "360", "180", "240"], size=n)
    has_co = (sex == "Joint") | (rng.random(n) < 0.15)

    # --- the "lender": approval probability ---------------------------------------
    logit = (1.8
             - 0.085 * (dti - 36)
             - 0.050 * np.maximum(ltv - 85, 0)
             + 0.028 * (credit - 700)
             - 0.30 * (lti - 3.5)
             + 0.25 * has_co
             - np.select([race == "Black", race == "Hispanic"], [0.45, 0.25], default=0)  # planted bias
             - 0.15 * (sex == "Female")                                                    # planted bias
             + rng.normal(0, 0.6, n))
    approved = rng.random(n) < 1 / (1 + np.exp(-logit))

    action = np.where(approved, np.where(rng.random(n) < 0.92, "1", "2"), "3")
    # ~8% of records have no decision (withdrawn / incomplete) - cleaning must drop them.
    no_decision = rng.random(n) < 0.08
    action = np.where(no_decision, rng.choice(["4", "5"], size=n), action)

    # --- map back to HMDA "derived" race/ethnicity fields ------------------------
    derived_race = np.select(
        [race == "White", race == "Black", race == "Asian", race == "Not available",
         race == "Other", race == "Hispanic"],
        ["White", "Black or African American", "Asian", "Race Not Available",
         "American Indian or Alaska Native", "White"], default="Race Not Available")
    derived_eth = np.where(race == "Hispanic", "Hispanic or Latino", "Not Hispanic or Latino")

    denial_reason = np.where(action == "3",
                             rng.choice(["1", "3", "4", "5", "7"], size=n), "10")
    interest_rate = np.where(np.isin(action, ["1"]),
                             np.round(rng.normal(6.6, 0.5, n), 3).astype(str), "NA")

    df = pd.DataFrame({
        "activity_year": "2024",
        "state_code": "XX",
        "derived_dwelling_category": "Single Family (1-4 Units):Site-Built",
        "derived_ethnicity": derived_eth,
        "derived_race": derived_race,
        "derived_sex": sex,
        "action_taken": action,
        "loan_type": loan_type,
        "loan_purpose": np.where(rng.random(n) < 0.9, "1", "31"),   # 10% refinances -> filtered
        "lien_status": "1",
        "reverse_mortgage": "2",
        "open-end_line_of_credit": "2",          # hyphen on purpose, like the real file
        "business_or_commercial_purpose": "2",
        "loan_amount": loan_amount.astype(int).astype(str),
        "combined_loan_to_value_ratio": np.round(ltv, 3).astype(str),
        "interest_rate": interest_rate,
        "loan_term": loan_term,
        "property_value": property_value.astype(int).astype(str),
        "occupancy_type": "1",
        "income": np.round(income).astype(int).astype(str),
        "debt_to_income_ratio": [_dti_bin(x) for x in dti],
        "applicant_credit_score_type": rng.choice(["1", "2", "3", "9"], size=n,
                                                  p=[0.35, 0.3, 0.3, 0.05]),
        "applicant_age": [_age_bin(a) for a in age],
        "co-applicant_age": np.where(has_co, [_age_bin(a + rng.normal(0, 4)) for a in age], "9999"),
        "denial_reason-1": denial_reason,
        "tract_minority_population_percent": np.round(tract_minority, 2).astype(str),
        "ffiec_msa_md_median_family_income": msa_income.astype(str),
        "tract_to_msa_income_percentage": np.round(tract_income_pct, 2).astype(str),
    })
    # A few HMDA-style missing values so the cleaning step is exercised.
    for col in ["income", "debt_to_income_ratio", "property_value"]:
        idx = rng.random(n) < 0.02
        df.loc[idx, col] = rng.choice(["NA", "Exempt"], size=int(idx.sum()))
    return df
