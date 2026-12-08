"""Headline findings, read only from committed summary files and report figures."""

import json
from pathlib import Path

import streamlit as st


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def findings(root: Path) -> None:
    exp = root / "experiments"
    stroke = _load(exp / "signal_checks" / "summary.json")
    healthy = _load(exp / "healthy_control" / "summary.json")
    if not stroke or not healthy:
        st.info("Summary files are missing; run the signal checks and healthy control first.")
        return

    best = stroke["methods"]["loso_ts_lr_recentred"]
    h_best = healthy["methods"]["loso_csp_lda_recentred"]
    st.subheader("Can a model trained on other stroke patients decode a new patient?")
    st.write(
        "Only barely. Chance is 0.50. The same code works on healthy volunteers, so the weak "
        "stroke result reflects the recordings, not a bug."
    )
    a, b, c = st.columns(3)
    a.metric("Stroke, unseen patient", f"{best['mean']:.3f}",
             help=f"95% CI {best['ci95'][0]:.3f}-{best['ci95'][1]:.3f}, 47 patients")
    b.metric("Healthy, unseen person", f"{h_best['mean']:.3f}",
             help=f"95% CI {h_best['ci95'][0]:.3f}-{h_best['ci95'][1]:.3f}, 50 people")
    phys, h_phys = stroke["physiology_mu_lateralisation"], healthy["physiology_mu_lateralisation"]
    c.metric("Expected C3/C4 brain pattern",
             f"{phys['patients_with_expected_sign']}/{phys['n']} stroke",
             f"{h_phys['expected_sign']}/{h_phys['n']} healthy", delta_color="off")

    figures = exp / "report" / "figures"
    captions = {
        "01_healthy_vs_stroke.png": "Each dot is one person tested on a model that never saw them.",
        "02_brain_pattern.png": "Right-hand imagery should lower mu power over C3 relative to C4.",
        "06_within_patient.png": "Trained and tested on each person's own 40-45 trials.",
        "03_everything_tried.png": "Every method tried on stroke data stays within 0.05 of chance.",
        "04_overfitting.png": "Tree models memorise training patients and generalise worse.",
        "05_signal_origin.png": "The small stroke signal is strongest over the motor strip.",
    }
    for name, caption in captions.items():
        path = figures / name
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)
    st.caption("Full write-up: experiments/report/final_report.md in the repository.")
