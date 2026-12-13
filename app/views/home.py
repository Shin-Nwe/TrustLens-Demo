"""Home page for starting an HMDA audit or trying the demo."""

import streamlit as st

from trustlens.carbon import track
from trustlens.data import clean_hmda
from trustlens.synthetic import generate_hmda_like
from trustlens.train import train_models
from ui import refresh_status, reset_from, setup_page

setup_page()

st.title("Mortgage lending audit")
st.write("Train and review a mortgage approval model using HMDA data.")

with st.container(border=True, key="trustlens_upload"):
    heading, actions = st.columns([3, 1], vertical_alignment="top")
    heading.subheader("Add your dataset")
    heading.caption("Upload an HMDA CSV to begin.")
    with actions.container(horizontal=True, horizontal_alignment="right", key="trustlens_demo"):
        demo = st.button("Try demo", type="tertiary",
                         help="Train the models with synthetic sample data.")
    upload = st.file_uploader("HMDA CSV", type="csv", label_visibility="collapsed")

with st.container(key="trustlens_next", gap="xxsmall"):
    st.caption("Next step")
    if upload is not None:
        if st.button("Review dataset", type="primary", icon=":material/arrow_forward:"):
            st.session_state.pending_hmda_upload = upload
            st.switch_page("views/data.py")
    elif "df" in st.session_state:
        st.page_link("views/models.py", label="Train & compare", icon=":material/arrow_forward:")
    else:
        st.markdown("**Train & compare**")
        st.caption("Add a dataset to continue.")

if demo:
    with st.status("Preparing your demo audit...", expanded=True) as status:
        st.write("Generating HMDA-format sample data...")
        df, rep = clean_hmda(generate_hmda_like(42_000), sample_size=30_000)
        reset_from("df")
        st.session_state.pop("pending_hmda_upload", None)
        st.session_state.update(df=df, cleaning=rep, data_source="Synthetic demo")
        st.write("Training Logistic Regression, Random Forest and XGBoost...")
        with track(st.session_state.carbon, "Train & compare models"):
            tr = train_models(df)
        st.session_state.update(tr=tr, model_name=tr.best_name)
        status.update(label="Demo ready", state="complete")
    refresh_status()
    st.switch_page("views/models.py")
