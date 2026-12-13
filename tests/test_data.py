"""Data cleaning must be correct - every later result depends on it."""
import numpy as np
import pandas as pd
import pytest

from trustlens import config as C
from trustlens.data import clean_hmda, normalise_columns, parse_dti


@pytest.mark.parametrize("raw, expected", [
    ("<20%", 15.0), ("20%-<30%", 25.0), ("30%-<36%", 33.0), ("42", 42.0),
    ("50%-60%", 55.0), (">60%", 65.0)])
def test_parse_dti_bins(raw, expected):
    assert parse_dti(raw) == expected


@pytest.mark.parametrize("raw", ["NA", "Exempt", None, "garbage"])
def test_parse_dti_missing(raw):
    assert np.isnan(parse_dti(raw))


def test_hyphenated_columns_are_normalised():
    df = normalise_columns(pd.DataFrame(columns=["co-applicant_age", "Denial_Reason-1"]))
    assert list(df.columns) == ["co_applicant_age", "denial_reason_1"]


def test_only_decided_applications_kept(clean):
    df, _ = clean
    assert set(df[C.TARGET].unique()) == {0, 1}


def test_no_leakage_or_protected_columns_in_features(clean):
    df, rep = clean
    for col in C.LEAKAGE_COLUMNS:
        assert col not in df.columns
    assert "action_taken" in rep.leakage_removed
    model_inputs = set(C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES)
    assert model_inputs.isdisjoint(C.SENSITIVE_ATTRIBUTES)


def test_core_inputs_have_no_missing_values(clean):
    df, _ = clean
    assert df[["loan_amount", "income", "combined_loan_to_value_ratio", "dti"]].notna().all().all()


def test_stratified_sample_preserves_approval_rate(raw, clean):
    full, _ = clean
    sampled, _ = clean_hmda(raw, sample_size=2_000)
    assert len(sampled) == 2_000
    assert abs(sampled[C.TARGET].mean() - full[C.TARGET].mean()) < 0.01


def test_rejects_non_hmda_file():
    with pytest.raises(ValueError):
        clean_hmda(pd.DataFrame({"a": [1, 2]}))


def test_missing_cltv_is_derived_from_loan_and_property_value(raw):
    df, rep = clean_hmda(raw.drop(columns=["combined_loan_to_value_ratio"]), sample_size=None)
    assert df["combined_loan_to_value_ratio"].notna().all()
    assert any("combined_loan_to_value_ratio" in d for d in rep.derived)


def test_alias_column_names_are_accepted(raw):
    df, _ = clean_hmda(raw.rename(columns={"combined_loan_to_value_ratio": "loan_to_value_ratio"}),
                       sample_size=None)
    assert "combined_loan_to_value_ratio" in df.columns


def test_missing_required_column_gives_clear_message(raw):
    with pytest.raises(ValueError, match="missing required HMDA columns: income"):
        clean_hmda(raw.drop(columns=["income"]))


def test_pipeline_runs_without_optional_columns(raw):
    from trustlens.train import train_models
    slim = raw.drop(columns=["combined_loan_to_value_ratio", "property_value",
                             "applicant_credit_score_type", "tract_to_msa_income_percentage"])
    df, _ = clean_hmda(slim, sample_size=3000)
    tr = train_models(df, models=["Logistic Regression"])
    assert tr.models["Logistic Regression"].metrics["ROC-AUC"] > 0.5
