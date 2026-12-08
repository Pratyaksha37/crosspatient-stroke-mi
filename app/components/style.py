"""Shared look: palette, readable names, CSS and small HTML building blocks."""

from html import escape

import streamlit as st

BLUE = "#257de0"  # healthy / primary
ORANGE = "#f47230"  # stroke
GREY = "#8c8c8c"
LIGHT_BLUE = "#84b9f3"
GOOD = "#0f7b3a"
BAD = "#c0392b"

METHOD_NAMES = {
    "csp_lda": "CSP + LDA",
    "csp_logistic": "CSP + logistic regression",
    "csp_linear_svm": "CSP + linear SVM",
    "csp_rbf_svm": "CSP + RBF SVM",
    "band_mu": "Mu band only (8–13 Hz)",
    "band_beta": "Beta band only (13–30 Hz)",
    "band_combined": "Mu + beta (8–30 Hz)",
    "features_csp": "CSP features",
    "features_fbcsp": "Filter-bank CSP features",
    "features_riemannian": "Riemannian features",
    "selection_none": "No feature selection",
    "selection_anova": "ANOVA feature selection",
    "selection_mi": "Mutual-information selection",
    "selection_l1": "L1 feature selection",
    "selection_model": "Tree-based feature selection",
    "tuning_default": "Default hyperparameters",
    "tuning_nested": "Nested hyperparameter tuning",
}
METHOD_GROUPS = {
    "csp": "Classifier", "band": "Frequency band", "features": "Feature type",
    "selection": "Feature selection", "tuning": "Tuning",
}
STRATEGY_NAMES = {
    "source_only": "Other patients only (no calibration)",
    "source_plus_target": "Other patients + calibration trials",
    "target_weighted": "Other patients + up-weighted calibration",
    "target_only": "Calibration trials only",
}

CSS = """
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero h1 {font-size: 2.1rem; margin: 0 0 .35rem 0; line-height: 1.15;}
.hero p {font-size: 1.05rem; color: #52606d; margin: 0; max-width: 820px;}
.eyebrow {text-transform: uppercase; font-size: .72rem; letter-spacing: .09em;
          color: #257de0; font-weight: 700; margin-bottom: .45rem;}
.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 14px; margin: 1.3rem 0 .6rem 0;}
.card {background: #f5f7fa; border: 1px solid #e4e8ee; border-radius: 14px;
       padding: 16px 18px; border-top: 4px solid #257de0;}
.card .label {font-size: .8rem; color: #52606d; font-weight: 600;}
.card .value {font-size: 1.9rem; font-weight: 750; color: #1f2933; line-height: 1.2;
              margin-top: 4px;}
.card .sub {font-size: .8rem; color: #7b8794; margin-top: 2px;}
.answer {background: #eef5fd; border-left: 4px solid #257de0; border-radius: 10px;
         padding: 14px 18px; margin: .4rem 0 1rem 0; color: #1f2933;}
.finding {display: flex; gap: 12px; padding: 10px 0; border-bottom: 1px solid #eef0f3;}
.finding .n {flex: 0 0 26px; height: 26px; border-radius: 50%; background: #257de0;
             color: white; font-weight: 700; font-size: .8rem; display: flex;
             align-items: center; justify-content: center; margin-top: 1px;}
.finding .t {color: #1f2933; font-size: .95rem; line-height: 1.45;}
.card.acc-orange {border-top-color: #f47230;}
.card.acc-blue {border-top-color: #257de0;}
.card.acc-grey {border-top-color: #8c8c8c;}
.pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem;
       font-weight: 650;}
.pill.good {background: #e7f3ec; color: #0f7b3a; border: 1px solid #9fcfb2;}
.pill.bad {background: #f9e9e7; color: #c0392b; border: 1px solid #e3a69e;}
.hand-left {color: #257de0;}
.hand-right {color: #f47230;}
.muted {color: #52606d;}
.small {color: #7b8794; font-size: .82rem; margin-top: 8px;}
.kicker {color: #52606d; font-size: .78rem; font-weight: 700; letter-spacing: .06em;}
.result {border-radius: 14px; padding: 18px 20px; border: 1px solid #e4e8ee;
         background: #ffffff;}
.result .big {font-size: 1.7rem; font-weight: 800; margin: 4px 0 2px 0;}
.footer {color: #7b8794; font-size: .78rem; margin-top: 2.5rem; padding-top: 1rem;
         border-top: 1px solid #eef0f3;}
div[data-testid="stTabs"] button p {font-size: .95rem; font-weight: 600;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def cards(items) -> None:
    """items: iterable of (label, value, sub, accent_hex)."""
    accents = {ORANGE: "acc-orange", BLUE: "acc-blue", GREY: "acc-grey"}
    html = "".join(
        f'<div class="card {accents.get(accent, "acc-blue")}">'
        f'<div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>'
        for label, value, sub, accent in items
    )
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def pill(text: str, good: bool) -> str:
    return f'<span class="pill {"good" if good else "bad"}">{escape(text)}</span>'


def method_name(key: str) -> str:
    return METHOD_NAMES.get(key, key.replace("_", " ").capitalize())


def patient_name(subject) -> str:
    return f"Patient {int(str(subject).replace('subject-', ''))}"
