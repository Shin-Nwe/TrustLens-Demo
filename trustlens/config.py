"""
Central configuration for TrustLens.

Everything that describes the HMDA public Loan/Application Register (LAR)
schema lives here, so the rest of the code never hard-codes column names.
Reference: FFIEC "Public HMDA - LAR Data Fields" documentation
https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/

NOTE: the raw HMDA CSV uses hyphens in some names (e.g. "co-applicant_age",
"denial_reason-1"). data.normalise_columns() converts every hyphen to an
underscore, so all names below use underscores only.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Target definition
# ---------------------------------------------------------------------------
# action_taken codes: 1 originated, 2 approved-not-accepted, 3 denied,
# 4 withdrawn, 5 file closed for incompleteness (+ 6/7/8 purchased/preapproval).
APPROVED_CODES = {1, 2}   # lender said "yes"
DENIED_CODES = {3}        # lender said "no"
TARGET = "approved"       # 1 = approved, 0 = denied

# ---------------------------------------------------------------------------
# "Like-for-like" population filters (field -> allowed values).
# Restricting to one loan type means we compare comparable applications.
# ---------------------------------------------------------------------------
POPULATION_FILTERS: dict[str, set] = {
    "loan_purpose": {1},                     # home purchase
    "lien_status": {1},                      # first lien
    "occupancy_type": {1},                   # principal residence
    "business_or_commercial_purpose": {2},   # not primarily business
    "open_end_line_of_credit": {2},          # closed-end loans only
    "reverse_mortgage": {2},                 # not a reverse mortgage
}
DWELLING_FILTER = ("derived_dwelling_category", "Single Family (1-4 Units):Site-Built")

# ---------------------------------------------------------------------------
# Columns that leak the outcome. They are only filled in (or only
# meaningful) AFTER the lender's decision, so a model that sees them would
# "cheat". They are always removed before modelling.
# ---------------------------------------------------------------------------
LEAKAGE_COLUMNS = [
    "action_taken", "denial_reason_1", "denial_reason_2", "denial_reason_3",
    "denial_reason_4", "interest_rate", "rate_spread", "total_loan_costs",
    "total_points_and_fees", "origination_charges", "discount_points",
    "lender_credits", "purchaser_type", "hoepa_status",
]

# ---------------------------------------------------------------------------
# Model inputs
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "loan_amount",                       # dollars (midpoint-rounded in public data)
    "income",                            # thousands of dollars
    "property_value",                    # dollars (rounded to $10k midpoint)
    "combined_loan_to_value_ratio",      # %
    "dti",                               # engineered from binned debt_to_income_ratio
    "loan_term",                         # months
    "loan_to_income",                    # engineered: loan_amount / (income * 1000)
    "tract_to_msa_income_percentage",    # neighbourhood income vs metro median
    "ffiec_msa_md_median_family_income", # metro median family income
]
CATEGORICAL_FEATURES = [
    "loan_type",                     # 1 conventional, 2 FHA, 3 VA, 4 FSA/RHS
    "applicant_credit_score_type",   # scoring MODEL used (the score itself is NOT public)
    "has_co_applicant",              # engineered from co_applicant_age == 9999
]
# A "neutral looking" neighbourhood variable that can act as a proxy for race.
# It is excluded from the main model and only used in the proxy experiment.
PROXY_FEATURE = "tract_minority_population_percent"

# ---------------------------------------------------------------------------
# Sensitive (protected) attributes - used ONLY for fairness auditing,
# never as model inputs.
# ---------------------------------------------------------------------------
SENSITIVE_ATTRIBUTES = {
    "race_group": "Race / ethnicity",
    "sex_group": "Sex",
    "age_group": "Age band",
}

# Human-readable labels used across the UI and the report.
FEATURE_LABELS = {
    "loan_amount": "Loan amount ($)",
    "income": "Income ($000s)",
    "property_value": "Property value ($)",
    "combined_loan_to_value_ratio": "Loan-to-value (%)",
    "dti": "Debt-to-income (%)",
    "loan_term": "Loan term (months)",
    "loan_to_income": "Loan-to-income ratio",
    "tract_to_msa_income_percentage": "Area income vs metro (%)",
    "ffiec_msa_md_median_family_income": "Metro median income ($)",
    "loan_type": "Loan type",
    "applicant_credit_score_type": "Credit score model",
    "has_co_applicant": "Has co-applicant",
    "tract_minority_population_percent": "Area minority population (%)",
}

LOAN_TYPE_LABELS = {"1": "Conventional", "2": "FHA", "3": "VA", "4": "FSA/RHS"}

# Okabe-Ito palette: distinguishable for the common forms of colour blindness.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
           "#D55E00", "#F0E442", "#000000"]

RANDOM_STATE = 42
