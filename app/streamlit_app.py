import json
import os
import sys
from pathlib import Path

# Hosted runners start Python inside app/; make the repository root importable.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from app.components.adaptation_lab import adaptation_lab  # noqa: E402
from app.components.findings import overview, results  # noqa: E402
from app.components.performance_dashboard import performance_dashboard  # noqa: E402
from app.components.prediction_panel import prediction_panel  # noqa: E402
from app.components.signal_viewer import signal_viewer  # noqa: E402
from app.components.style import inject_css, method_name, patient_name  # noqa: E402
from app.components.virtual_hand import virtual_hand  # noqa: E402
from src.evaluation.predictions import load_model, predict_trials  # noqa: E402

st.set_page_config(page_title="Cross-patient stroke MI", layout="wide",
                   initial_sidebar_state="collapsed")
inject_css()


@st.cache_resource
def cached_model(path, modified):
    return load_model(Path(path))


@st.cache_data
def cached_trials(path, modified):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _is_run(p: Path) -> bool:
    return p.is_dir() and (p / "replay.npz").exists() and bool(list((p / "models").glob("*/*.joblib")))


# BCI_RESULTS_DIR may point at one run directory or at a folder of runs.
results_dir = Path(os.environ.get("BCI_RESULTS_DIR", ROOT / "experiments/method_comparison"))
runs = [results_dir] if _is_run(results_dir) else sorted(p for p in results_dir.glob("*") if _is_run(p))

st.markdown(
    '<div class="hero"><div class="eyebrow">EEG · acute stroke · motor imagery</div>'
    "<h1>Can a brain-computer interface read a new stroke patient's intended hand?</h1>"
    "<p>Models trained on other patients' EEG try to tell whether an unseen patient is imagining "
    "moving the left or the right hand. This is an honest, leakage-safe evaluation, so a low "
    "score is the real answer, not a failure.</p></div>",
    unsafe_allow_html=True,
)

tab_names = ["Overview", "Results", "Method comparison", "Patient calibration"]
if runs:
    tab_names.insert(2, "Live replay")
tabs = dict(zip(tab_names, st.tabs(tab_names)))

with tabs["Overview"]:
    overview(ROOT)
with tabs["Results"]:
    results(ROOT)
with tabs["Method comparison"]:
    performance_dashboard(runs[0] if runs else results_dir)
with tabs["Patient calibration"]:
    adaptation_lab(ROOT)

if runs:
    with tabs["Live replay"]:
        run = runs[0]
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest["source"] == "SYNTHETIC" or manifest["mode"] == "quick":
            st.info("Development run only: not final patient research.")
        models = sorted((run / "models").glob("*/*.joblib"))
        methods = sorted({p.parent.name for p in models}, key=method_name)
        c1, c2, c3 = st.columns([2, 1, 1])
        default = methods.index("features_riemannian") if "features_riemannian" in methods else 0
        method = c1.selectbox("Model", methods, index=default, format_func=method_name)
        paths = sorted((p for p in models if p.parent.name == method),
                       key=lambda p: int(p.stem.split("-")[-1]))
        path = c2.selectbox("Held-out patient", paths, format_func=lambda p: patient_name(p.stem))
        try:
            model, metadata = cached_model(str(path), path.stat().st_mtime_ns)
            trials = cached_trials(str(run / "replay.npz"),
                                   (run / "replay.npz").stat().st_mtime_ns)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            st.stop()
        subject = metadata["held_out_subject"]
        if subject in metadata["training_subjects"]:
            st.error("Invalid artifact: this patient was used for training.")
            st.stop()
        available = np.flatnonzero(trials["groups"] == subject)
        index = c3.selectbox(
            "Trial", available.tolist(),
            format_func=lambda i: f"Trial {int(np.where(available == i)[0][0]) + 1}")
        st.caption(f"This model was trained on {len(metadata['training_subjects'])} other "
                   "patients and has never seen this patient's EEG.")
        left, right = st.columns([3, 2], gap="large")
        with left:
            signal_viewer(trials["X"][index], float(trials["sfreq"]),
                          trials["channels"].tolist(), model)
        with right:
            st.markdown("##### Decode this trial")
            if st.button("Predict intended hand", type="primary", use_container_width=True):
                result = predict_trials(
                    model, trials["X"][index], sfreq=float(trials["sfreq"]),
                    channels=trials["channels"].tolist(), metadata=metadata)[0]
                # The truth is read only after inference, for retrospective feedback.
                prediction_panel(result, int(trials["y"][index]))
                st.session_state["replay"] = st.session_state.get("replay", 0) + 1
                virtual_hand(result["label"], st.session_state["replay"])
            else:
                st.info("Press **Predict intended hand** to run the model on this recorded trial "
                        "and animate the simulated hand.")
else:
    st.caption("Live trial replay is available when the app runs locally with the patient data "
               "and trained models (see the README). They are not published.")

st.markdown(
    '<div class="footer">Offline research prototype. It replays recorded data and shows simulated '
    "feedback only; it does not acquire EEG, diagnose, stimulate or deliver therapy. "
    'Data: Liu et al. (2024) acute-stroke MI dataset; PhysioNet EEGMMIDB (healthy control).</div>',
    unsafe_allow_html=True,
)
