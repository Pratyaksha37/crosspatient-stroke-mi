import json
import os
from pathlib import Path

import numpy as np
import streamlit as st

from app.components.adaptation_lab import adaptation_lab
from app.components.performance_dashboard import performance_dashboard
from app.components.prediction_panel import prediction_panel
from app.components.signal_viewer import signal_viewer
from app.components.virtual_hand import virtual_hand
from src.evaluation.predictions import load_model, predict_trials

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Motor imagery research", page_icon="🧠", layout="wide")
st.title("Motor imagery · Research replay")
st.caption("Cross-patient stroke EEG decoding | Offline research prototype")
st.warning(
    "Simulated feedback only. This interface does not provide therapy, diagnosis or electrical stimulation."
)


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
if not runs:
    st.info("No trained models available. Run the command below once, then refresh.")
    st.code("python -m src.experiments.run_all --mode quick --synthetic")
    st.stop()
run = st.sidebar.selectbox("Saved experiment", runs, format_func=lambda p: p.name)
manifest = json.loads((run / "manifest.json").read_text())
st.sidebar.write(f"Source: {manifest['source']} · {manifest['mode'].upper()}")
if manifest["source"] == "SYNTHETIC" or manifest["mode"] == "quick":
    st.info("Development results only — this run is not final patient research.")
models = sorted((run / "models").glob("*/*.joblib"))
method = st.sidebar.selectbox("Model", sorted({p.parent.name for p in models}))
paths = [p for p in models if p.parent.name == method]
path = st.sidebar.selectbox("Held-out patient", paths, format_func=lambda p: p.stem)
try:
    model, metadata = cached_model(str(path), path.stat().st_mtime_ns)
    trials = cached_trials(str(run / "replay.npz"), (run / "replay.npz").stat().st_mtime_ns)
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()
subject = metadata["held_out_subject"]
if subject in metadata["training_subjects"]:
    st.error("Invalid artifact: this patient was used for training.")
    st.stop()
available = np.flatnonzero(trials["groups"] == subject)
index = st.sidebar.selectbox(
    "Recorded trial",
    available.tolist(),
    format_func=lambda i: f"Trial {int(np.where(available == i)[0][0])+1}",
)
st.sidebar.caption("Only the model's held-out patient can be replayed.")
dashboard, explorer, feedback, adaptation = st.tabs(
    ["Study overview", "EEG explorer", "Prediction & feedback", "Patient Adaptation Laboratory"]
)
with dashboard:
    st.write(
        "Research question: can EEG models trained on other patients decode left/right motor imagery for an unseen patient?"
    )
    st.json(
        {
            "patients_in_run": len(np.unique(trials["groups"])),
            "trials": len(trials["y"]),
            "channels": len(trials["channels"]),
            "sampling_rate": float(trials["sfreq"]),
        }
    )
    performance_dashboard(run)
with explorer:
    signal_viewer(trials["X"][index], float(trials["sfreq"]), trials["channels"].tolist(), model)
with feedback:
    st.write(f"Model: {method} · held-out patient {subject}")
    if st.button("Predict / replay", type="primary"):
        result = predict_trials(
            model,
            trials["X"][index],
            sfreq=float(trials["sfreq"]),
            channels=trials["channels"].tolist(),
            metadata=metadata,
        )[0]
        # The truth is read only after inference, for retrospective feedback.
        prediction_panel(result, int(trials["y"][index]))
        st.session_state["replay"] = st.session_state.get("replay", 0) + 1
        virtual_hand(result["label"], st.session_state["replay"])
with adaptation:
    adaptation_lab(ROOT)
