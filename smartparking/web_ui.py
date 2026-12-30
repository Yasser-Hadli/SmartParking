"""Visual components shared by the SmartParking pages."""
import streamlit as st

CSS = """
<style>
.stApp {background:#f5f7fa;color:#15243b}
[data-testid="stSidebar"] {background:#fff;border-right:1px solid #e8edf3}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding:2rem 1rem}
.block-container {padding-top:2.6rem; padding-bottom:4rem; max-width:1370px}
h1,h2,h3 {color:#14243b;letter-spacing:-.035em}
h1 {font-size:2.35rem!important;line-height:1.15!important}
h2 {font-size:1.35rem!important}
.brand {display:flex;align-items:center;gap:11px;font-size:1.18rem;font-weight:750;color:#14243b;letter-spacing:-.04em;margin:0 0 2.7rem .4rem}
.brand-icon {display:inline-flex;align-items:center;justify-content:center;width:36px;height:36px;border-radius:11px;background:#1768d4;color:white;font-size:21px;font-weight:800}
.section-kicker {font-size:.72rem;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:#2565ae;margin-bottom:.6rem}
.page-subtitle {color:#66768b;font-size:1rem;margin-top:-.3rem;margin-bottom:1.6rem;line-height:1.6}
.empty-state {background:white;border:1px solid #e5ebf2;border-radius:18px;padding:3rem 2.5rem;box-shadow:0 8px 26px rgba(27,46,74,.035)}
.empty-icon {width:52px;height:52px;display:grid;place-items:center;border-radius:16px;background:#edf5ff;color:#1768d4;font-size:24px;margin-bottom:1.3rem}
.empty-state h2 {margin:0 0 .45rem;font-size:1.35rem!important}
.empty-state p {color:#66768b;max-width:510px;margin:0;line-height:1.65}
.step {color:#1768d4;font-size:.74rem;letter-spacing:.12em;font-weight:750;text-transform:uppercase;margin-bottom:.4rem}
.help-box {background:#edf5ff;border:1px solid #d5e5fb;color:#315b87;border-radius:12px;padding:1rem 1.15rem;line-height:1.55}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e7edf4;border-radius:14px;padding:1.2rem 1.3rem;box-shadow:0 5px 20px rgba(30,53,82,.035)}
div[data-testid="stMetricLabel"] {color:#617188;font-size:.84rem}
div[data-testid="stMetricValue"] {color:#14243b;font-weight:700;letter-spacing:-.04em}
div.stButton > button, div.stDownloadButton > button {border-radius:9px;min-height:44px;font-weight:600;transition:box-shadow .16s, border-color .16s}
div.stButton > button[kind="primary"] {background:#1768d4;color:white;border:1px solid #1768d4}
div.stButton > button[kind="primary"]:hover {background:#1255b3;border-color:#1255b3;box-shadow:0 4px 12px rgba(23,104,212,.18)}
div[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:14px}
div[data-testid="stVerticalBlockBorderWrapper"] > div {border-color:#e6ecf3!important;border-radius:14px!important}
div[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] :is(.card-start,.card-marker)) {background:#fff;border-color:#e6ecf3!important;border-radius:14px!important;box-shadow:0 5px 20px rgba(30,53,82,.035)}
.card-marker {display:none}
[data-testid="stSidebar"] [role="radiogroup"] {gap:4px}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:10px 12px;border-radius:9px}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#f1f6fc}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#eaf3ff;color:#175db9;font-weight:700}
hr {border-color:#e7edf4}
</style>
"""


def card_marker():
    st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)


def header(title, description):
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{description}</p>', unsafe_allow_html=True)


def metrics(counts, elapsed=None):
    cols = st.columns(4)
    rate = counts.get('taux_occupation')
    values = [('Places surveillées', counts['total']), ('Places disponibles', counts['libre']),
              ('Places occupées', counts['occupee']), ('Taux d’occupation', f'{rate:.0%}' if rate is not None else '—')]
    for col, (label, value) in zip(cols, values):
        col.metric(label, value)
    if counts.get('incertaine', 0) or counts.get('non_fiable', 0):
        st.caption(f"Places incertaines : {counts.get('incertaine', 0)} · non analysées : {counts.get('non_fiable', 0)}")
    if elapsed is not None:
        st.caption(f"Temps d’analyse : {elapsed / 1000:.1f} s · taux calculé sur les places disponibles et occupées")
