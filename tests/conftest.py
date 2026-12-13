"""Shared fixtures: small synthetic dataset so tests run in seconds."""
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from trustlens.data import clean_hmda            # noqa: E402
from trustlens.synthetic import generate_hmda_like  # noqa: E402
from trustlens.train import train_models         # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return generate_hmda_like(8_000, seed=1)


@pytest.fixture(scope="session")
def clean(raw):
    df, rep = clean_hmda(raw, sample_size=None)
    return df, rep


@pytest.fixture(scope="session")
def trained(clean):
    df, _ = clean
    return train_models(df, models=["Logistic Regression", "XGBoost"])
