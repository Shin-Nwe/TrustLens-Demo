"""
Design system and shared helpers for the TrustLens web app.

Components
----------
setup_page(key)       - styles, logo, sidebar progress panel (call first on every page)
hero(...)             - page header with step chip and 6-step progress track
kpi_row(items)        - row of KPI cards with icon, value, hint and tone
insight(text, tone)   - plain-English callout that interprets a result
section(title, sub)   - section heading
next_step(page, ...)  - call-to-action card leading to the next step
empty_state(...)      - friendly placeholder before a stage has been run

Accessibility choices
---------------------
* Okabe-Ito colour palette (safe for common colour-vision deficiencies);
* status is always shown with an icon AND text, never colour alone;
* every chart has a text caption / alt text describing what it shows;
* body text contrast is at least WCAG AA on all backgrounds used.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from trustlens import config as C
from trustlens.carbon import CarbonLog

ASSETS = Path(__file__).parent / "assets"

# ---------------------------------------------------------------------------
# Plotly theme - matches the app's typography and palette
# ---------------------------------------------------------------------------
pio.templates["trustlens"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#342119"),
        title=dict(font=dict(size=15, color="#342119"), x=0, xanchor="left"),
        colorway=C.PALETTE,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#EEF2F5", zerolinecolor="#CBD5DD", linecolor="#CBD5DD"),
        yaxis=dict(gridcolor="#EEF2F5", zerolinecolor="#CBD5DD", linecolor="#CBD5DD"),
        margin=dict(l=10, r=10, t=48, b=10),
        hoverlabel=dict(font_size=12, bgcolor="#FFFFFF", bordercolor="#CBD5DD"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    ))
pio.templates.default = "plotly_white+trustlens"

BRAND, BRAND_DARK, INK, MUTED = "#795B2C", "#0B2530", "#342119", "#5B6B78"

# ---------------------------------------------------------------------------
# Pages / steps (order matters - used for the progress track and next-step links)
# ---------------------------------------------------------------------------
STEPS = [
    # key in session_state, label, page file, material icon
    ("df", "Data", "views/data.py", "database"),
    ("tr", "Train & compare", "views/models.py", "model_training"),
    ("shap", "Explain", "views/explain.py", "psychology"),
    ("fair", "Fairness", "views/fairness.py", "balance"),
    ("seg", "Segments", "views/segments.py", "scatter_plot"),
    ("report", "Report", "views/report.py", "description"),
]
STAGES = [(k, l) for k, l, _, _ in STEPS[:5]]   # stages that produce results

CSS = """
<style>
/* ---------- layout ---------- */
.block-container {padding-top: 3.2rem; padding-bottom: 4rem; max-width: 1240px;}
h1, h2, h3, h4 {letter-spacing: -0.02em;}
.ms {font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
     font-size: 22px; line-height: 1; display: inline-block; vertical-align: middle;
     -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga';}

/* ---------- hero (page header) ---------- */
.tl-hero {position: relative; overflow: hidden; border-radius: 20px; padding: 1.6rem 1.9rem 1.3rem;
          background: #FCFAF6;
          border: 1px solid #E2E8EE; margin-bottom: 1.4rem;}
.tl-hero::after {display: none; content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
                 border-radius: 50%; background: radial-gradient(circle, rgba(14,124,123,.12), transparent 70%);}
.tl-hero .row {display: flex; gap: 1rem; align-items: flex-start;}
.tl-hero .icon {flex: 0 0 auto; width: 52px; height: 52px; border-radius: 14px; display: grid; place-items: center;
                background: #795B2C; color: #fff; box-shadow: 0 6px 16px rgba(14,124,123,.25);}
.tl-hero .icon .ms {font-size: 28px;}
.tl-chip {display: inline-flex; align-items: center; gap: .35rem; font-size: .72rem; font-weight: 700;
          letter-spacing: .06em; text-transform: uppercase; color: #795B2C; background: #F6F0E5;
          padding: .22rem .6rem; border-radius: 999px; margin-bottom: .45rem;}
.tl-chip.adv {color: #7A3E9D; background: #F3E8FA;}
.tl-hero h1 {font-family: Georgia, serif;font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0; color: #342119;}
.tl-hero p {margin: 0; color: #4D5D6A; font-size: 1rem; max-width: 820px; line-height: 1.55;}
.tl-track {display: grid; grid-template-columns: repeat(6, 1fr); gap: .4rem; margin-top: 1.2rem;}
.tl-track div {font-size: .72rem; font-weight: 600; color: #7B8A96; padding-top: .45rem;
               border-top: 4px solid #DDE5EB; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.tl-track .done {border-top-color: #795B2C; color: #795B2C;}
.tl-track .current {border-top-color: #A9874D; color: #342119;}

/* ---------- KPI cards ---------- */
.tl-kpis {display: grid; gap: .9rem; margin: .2rem 0 1.1rem;}
.tl-kpi {background: #fff; border: 1px solid #E2E8EE; border-radius: 16px; padding: 1rem 1.1rem;
         display: flex; gap: .85rem; align-items: flex-start; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
.tl-kpi .ki {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; flex: 0 0 auto;}
.tl-kpi .lbl {font-size: .8rem; color: #5B6B78; font-weight: 600; margin-bottom: .1rem;}
.tl-kpi .val {font-size: 1.55rem; font-weight: 800; color: #342119; line-height: 1.15;}
.tl-kpi .hint {font-size: .78rem; color: #6B7A86; margin-top: .2rem;}
.tone-brand .ki {background: #F6F0E5; color: #795B2C;}
.tone-blue .ki {background: #E3F0FD; color: #0B63B8;}
.tone-green .ki {background: #E3F5EE; color: #0B6B4F;}
.tone-amber .ki {background: #FDF1DC; color: #8A5A00;}
.tone-red .ki {background: #FBE6DD; color: #9A3412;}
.tone-purple .ki {background: #F3E8FA; color: #7A3E9D;}

/* ---------- callouts ---------- */
.tl-insight {display: flex; gap: .75rem; align-items: flex-start; border-radius: 14px; padding: .9rem 1.1rem;
             margin: .4rem 0 1rem; border: 1px solid; font-size: .95rem; line-height: 1.5;}
.tl-insight .ms {font-size: 22px; margin-top: 1px;}
.tl-insight.info {background: #F0F7FE; border-color: #CFE3F8; color: #123A5E;}
.tl-insight.good {background: #EFFAF5; border-color: #C8EBDB; color: #0B4F3A;}
.tl-insight.warn {background: #FFF8EB; border-color: #F6DFB0; color: #6B4600;}
.tl-insight.bad {background: #FFF3EE; border-color: #F6CDBD; color: #7A2A0C;}
.tl-badge {display: inline-flex; align-items: center; gap: .3rem; padding: .3rem .75rem; border-radius: 999px;
           font-weight: 700; font-size: .85rem; vertical-align: middle;}
.tl-badge .ms {font-size: 18px;}
.tl-green {background: #E3F5EE; color: #0B6B4F;} .tl-amber {background: #FDF1DC; color: #8A5A00;}
.tl-red {background: #FBE6DD; color: #9A3412;}  .tl-grey {background: #EEF1F4; color: #4A5868;}

/* ---------- sections, cards ---------- */
.tl-section {margin: 1.6rem 0 .6rem;}
.tl-section h3 {font-size: 1.2rem; margin: 0; padding: 0;}
.tl-section p {margin: .15rem 0 0; color: #5B6B78; font-size: .92rem;}
.tl-card {background: #fff; border: 1px solid #E2E8EE; border-radius: 16px; padding: 1.15rem 1.2rem;
          height: 100%; transition: box-shadow .15s ease, transform .15s ease;}
.tl-card:hover {box-shadow: 0 8px 24px rgba(16,24,40,.08); transform: translateY(-2px);}
.tl-card .top {display: flex; align-items: center; justify-content: space-between; margin-bottom: .6rem;}
.tl-card .ki {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
              background: #F6F0E5; color: #795B2C;}
.tl-card h4 {margin: 0 0 .3rem 0; font-size: 1.02rem;}
.tl-card p {margin: 0; color: #5B6B78; font-size: .9rem; line-height: 1.5;}
.tl-status {font-size: .72rem; font-weight: 700; padding: .18rem .55rem; border-radius: 999px;}
.tl-status.done {background: #E3F5EE; color: #0B6B4F;}
.tl-status.ready {background: #E3F0FD; color: #0B63B8;}
.tl-status.locked {background: #EEF1F4; color: #6B7A86;}
.tl-empty {text-align: center; padding: 2.4rem 1rem; border: 2px dashed #D5DEE5; border-radius: 18px;
           background: #FBFCFD; color: #5B6B78; margin: .5rem 0 1rem;}
.tl-empty .ms {font-size: 40px; color: #795B2C; margin-bottom: .4rem;}
.tl-empty h4 {color: #342119; margin: .2rem 0 .3rem;}
.tl-next small {font-size: .72rem; letter-spacing: .07em; font-weight: 700; color: #6B7A86;}
.tl-next b {font-size: 1.05rem; color: #342119;}
[class*="st-key-tlnext"] {background: #F6F0E5; margin-top: 1.6rem;}

/* ---------- data intake ---------- */
.tl-hero-df {padding: .45rem 0 .65rem; border: 0;}
.tl-hero-df .row {justify-content: center; text-align: center;}
.tl-hero-df .icon {display: none;}
.tl-hero-df h1 {font-size: clamp(1.9rem, 4vw, 2.75rem);}

.st-key-trustlens_upload h3 {font-family: Georgia, serif;}
.st-key-trustlens_upload {padding: clamp(1rem, 2vw, 1.5rem);}
.st-key-trustlens_demo button {padding-inline: 0; text-decoration: underline;}
.st-key-trustlens_next {
    border-top: 1px solid #DCCCB4;
    margin-top: .5rem;
    padding-top: .85rem;
}
.block-container:has(.st-key-trustlens_upload) {max-width: 1090px;}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzone"] {
    background: #F6F0E5;
    border: 1px dashed #A9874D;
    border-radius: 12px;
    min-height: 9rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: .65rem;
    padding: 1rem;
    text-align: center;
}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzone"]::before {
    content: "Drop your CSV here";
    font-weight: 600;
}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzoneInstructions"] {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin: 0;
}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzoneInstructions"] > div {
    align-items: center;
}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzone"] button {
    order: 1;
    margin: 0;
    align-self: center;
    background: #40281F;
    border-color: #40281F;
    color: #fff;
}
.st-key-trustlens_upload [data-testid="stFileUploaderDropzone"] button:hover {
    background: #5A382B;
}

/* ---------- Streamlit widgets ---------- */
div[data-testid="stMetric"] {background: #fff; border: 1px solid #E2E8EE; border-radius: 14px; padding: .75rem .95rem;}
div[data-testid="stMetricLabel"] p {font-size: .8rem; color: #5B6B78; font-weight: 600;}
.stTabs [role="tablist"] {gap: .3rem; background: #E9EFF3; padding: .3rem; border-radius: 12px;
                          width: fit-content; max-width: 100%; overflow-x: auto; border: none;}
.stTabs [data-testid="stTab"] {height: auto; padding: .4rem .95rem; border-radius: 9px; color: #4D5D6A;
                               background: transparent; border: none;}
.stTabs [data-testid="stTab"] p {font-weight: 600; font-size: .9rem;}
.stTabs [data-testid="stTab"][aria-selected="true"] {background: #fff; box-shadow: 0 1px 3px rgba(16,24,40,.14);}
.stTabs [data-testid="stTab"][aria-selected="true"] p {color: #795B2C;}
.stTabs .react-aria-SelectionIndicator {display: none;}
[class*="st-key-tlpanel"] {background: #FFFFFF; box-shadow: 0 1px 2px rgba(16,24,40,.04);}
button[data-testid="stBaseButton-primary"] {font-weight: 700; }
[data-testid="stSidebar"] .tl-side {background: #F6F0E5; border: 1px solid #E7DCCA; border-radius: 14px;
                                    padding: .9rem 1rem; margin-top: .4rem;}
[data-testid="stSidebar"] .tl-side .t {font-size: .72rem; letter-spacing: .07em; text-transform: uppercase;
                                       color: #595959; font-weight: 700;}
[data-testid="stSidebar"] .tl-side .big {font-size: 1.4rem; font-weight: 800; color: #40281F;}
[data-testid="stSidebar"] .tl-bar {height: 8px; background: #E7DCCA; border-radius: 99px; overflow: hidden; margin: .45rem 0 .6rem;}
[data-testid="stSidebar"] .tl-bar div {height: 100%; background: #40281F;}
[data-testid="stSidebar"] .tl-side .row {display: flex; justify-content: space-between; font-size: .82rem;
                                         color: #555555; padding: .15rem 0;}
[data-testid="stSidebar"] .tl-side .row b {color: #40281F; font-weight: 600;}
</style>
"""


# ---------------------------------------------------------------------------
# Page setup and sidebar
# ---------------------------------------------------------------------------
_status_slot = None
_current = None
_panel_n = 0


def panel():
    """A white, bordered card container (use with `with panel():`)."""
    global _panel_n
    _panel_n += 1
    return st.container(border=True, key=f"tlpanel_{_panel_n}")


def setup_page(key: str | None = None) -> None:
    """Call at the top of every page. `key` is the page's step key (e.g. 'df')."""
    global _status_slot, _current, _panel_n
    _current = key
    _panel_n = 0
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))
    if "carbon" not in st.session_state:
        st.session_state.carbon = CarbonLog()
    _status_slot = st.sidebar.empty()
    refresh_status()
    # The reset button lives outside the refreshable slot so it is created once per run.
    if any(k in st.session_state for k, _ in STAGES):
        if st.sidebar.button("Start a new audit", icon=":material/restart_alt:", key="reset_all"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.session_state.carbon = CarbonLog()
            st.switch_page("views/home.py")


def refresh_status() -> None:
    """(Re)draw the sidebar progress panel - call again after a stage finishes."""
    if _status_slot is None or (_current is None and "df" not in st.session_state):
        return
    done = sum(k in st.session_state for k, _ in STAGES)
    src = st.session_state.get("data_source", "Not loaded")
    t = st.session_state.carbon.totals()
    model = st.session_state.get("model_name", "-")
    with _status_slot.container():
        st.markdown(f"""
        <div class='tl-side'>
          <div class='t'>Audit progress</div>
          <div class='big'>{done} / {len(STAGES)} stages</div>
          <div class='tl-bar'><div style='width:{done / len(STAGES) * 100:.0f}%'></div></div>
          <div class='row'><span>Data</span><b>{src}</b></div>
          <div class='row'><span>Model</span><b>{model}</b></div>
          <div class='row'><span>Compute</span><b>{t['seconds']:.1f}s</b></div>
          <div class='row'><span>CO2e</span><b>{t['g_co2']:.3f} g</b></div>
        </div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def icon(name: str, size: int | None = None) -> str:
    style = f" style='font-size:{size}px'" if size else ""
    return f"<span class='ms' aria-hidden='true'{style}>{name}</span>"


def hero(key: str, title: str, intro: str, advanced: bool = False) -> None:
    """Page header: step chip, icon, title, intro and the six-step progress track."""
    idx = [k for k, *_ in STEPS].index(key)
    ico = STEPS[idx][3]
    chip = f"Step {idx + 1} of {len(STEPS)}" + (" · Advanced feature" if advanced else "")
    track = []
    for i, (k, label, _, _) in enumerate(STEPS):
        cls = "current" if k == key else ("done" if k in st.session_state else "")
        track.append(f"<div class='{cls}'>{i + 1}. {label}</div>")
    st.markdown(f"""
    <div class='tl-hero tl-hero-{key}'>
      <div class='row'>
        <div class='icon'>{icon(ico)}</div>
        <div>
          <span class='tl-chip {'adv' if advanced else ''}'>{chip}</span>
          <h1>{title}</h1>
          <p>{intro}</p>
        </div>
      </div>
      <div class='tl-track'>{''.join(track)}</div>
    </div>""", unsafe_allow_html=True)


def kpi_row(items: list[dict]) -> None:
    """items: dicts with label, value, and optional hint, icon, tone."""
    cols = len(items)
    cards = []
    for it in items:
        cards.append(f"""
        <div class='tl-kpi tone-{it.get('tone', 'brand')}'>
          <div class='ki'>{icon(it.get('icon', 'insights'))}</div>
          <div><div class='lbl'>{it['label']}</div><div class='val'>{it['value']}</div>
          {f"<div class='hint'>{it['hint']}</div>" if it.get('hint') else ''}</div>
        </div>""")
    st.markdown(f"<div class='tl-kpis' style='grid-template-columns: repeat({cols}, minmax(0, 1fr));'>"
                + "".join(cards) + "</div>", unsafe_allow_html=True)


_INSIGHT_ICON = {"info": "lightbulb", "good": "check_circle", "warn": "warning", "bad": "error"}


def insight(text: str, tone: str = "info") -> None:
    """Plain-English interpretation of a result. tone: info | good | warn | bad."""
    st.markdown(f"<div class='tl-insight {tone}'>{icon(_INSIGHT_ICON[tone])}<div>{text}</div></div>",
                unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f"<div class='tl-section'><h3>{title}</h3>{sub}</div>", unsafe_allow_html=True)


def empty_state(title: str, body: str, ico: str = "play_circle") -> None:
    st.markdown(f"<div class='tl-empty'>{icon(ico)}<h4>{title}</h4><div>{body}</div></div>",
                unsafe_allow_html=True)


def next_step(current_key: str) -> None:
    """Dark call-to-action band pointing to the following step."""
    keys = [k for k, *_ in STEPS]
    i = keys.index(current_key)
    if i + 1 >= len(STEPS):
        return
    _, label, page, ico = STEPS[i + 1]
    with st.container(border=True, key="tlnext"):
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(f"<div class='tl-next'><small>NEXT STEP</small><br><b>{icon(ico)} {i + 2}. {label}</b></div>",
                    unsafe_allow_html=True)
        with c2:
            st.page_link(page, label="Continue", icon=":material/arrow_forward:")


def badge(colour: str, text: str) -> str:
    ico = {"green": "verified", "amber": "warning", "red": "gpp_bad"}.get(colour, "info")
    return f"<span class='tl-badge tl-{colour}'>{icon(ico)} {text}</span>"


def card(title: str, body: str, ico: str = "bolt", status: str | None = None) -> str:
    labels = {"done": "✓ Done", "ready": "Ready", "locked": "Locked"}
    st_html = f"<span class='tl-status {status}'>{labels[status]}</span>" if status else ""
    return (f"<div class='tl-card'><div class='top'><div class='ki'>{icon(ico)}</div>{st_html}</div>"
            f"<h4>{title}</h4><p>{body}</p></div>")


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def require(*keys: str) -> bool:
    """Show a friendly empty state and stop if an earlier stage has not been run."""
    for key, label, page, ico in STEPS:
        if key in keys and key not in st.session_state:
            empty_state(f"Complete “{label}” first",
                        "This step builds on the results of an earlier one.", ico)
            st.page_link(page, label=f"Open {label}", icon=":material/arrow_forward:")
            st.stop()
    return True


def reset_from(stage: str) -> None:
    """When an earlier stage is re-run, later results become stale - clear them."""
    order = [k for k, _ in STAGES]
    for key in order[order.index(stage):]:
        st.session_state.pop(key, None)
    if order.index(stage) <= order.index("shap"):
        for extra in ("perm", "proxy", "shap_model"):
            st.session_state.pop(extra, None)


def pct(x: float) -> str:
    return f"{x:.1%}"
