"""
TrustLens - Explainable & Responsible AI platform.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""

import sys
import warnings
from pathlib import Path

import streamlit as st

# Make the `trustlens` package (repo root) and `ui` helpers (this folder) importable.
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

st.set_page_config(page_title="TrustLens · Responsible AI audit",
                   page_icon=str(ROOT / "app" / "assets" / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")

pages = st.navigation({
    "": [st.Page("views/home.py", title="Home", icon=":material/home:", default=True)],
    "Audit steps": [
        st.Page("views/data.py", title="Data", icon=":material/database:"),
        st.Page("views/models.py", title="Train & compare", icon=":material/model_training:"),
        st.Page("views/explain.py", title="Explain (XAI)", icon=":material/psychology:"),
        st.Page("views/fairness.py", title="Fairness", icon=":material/balance:"),
        st.Page("views/segments.py", title="Error segments", icon=":material/scatter_plot:"),
        st.Page("views/report.py", title="Audit report", icon=":material/description:"),
    ],
})
pages.run()
