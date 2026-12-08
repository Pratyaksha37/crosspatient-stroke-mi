import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.components.virtual_hand import virtual_hand


@st.cache_data
def _cached_table(path: str, modified: int) -> pd.DataFrame:
    return pd.read_csv(path)


def adaptation_lab(root: Path) -> None:
    predictions_path = root / "experiments/patient_calibration/calibration_predictions.csv.gz"
    gains_path = root / "experiments/patient_calibration/patient_adaptation_gain.csv"
    uncertainty_path = root / "experiments/confidence/uncertainty_predictions.csv"
    if not predictions_path.exists() or not gains_path.exists():
        st.info("Phase 2 results are unavailable. Run the Phase 2 experiment first.")
        return
    predictions = _cached_table(str(predictions_path), predictions_path.stat().st_mtime_ns)
    gains = _cached_table(str(gains_path), gains_path.stat().st_mtime_ns)
    st.warning(
        "Retrospective research replay only. Calibration labels are separated from untouched test trials; simulated feedback is not treatment."
    )
    subject = st.selectbox("Adaptation patient", sorted(predictions.subject.unique()))
    size = st.selectbox("Calibration size", sorted(predictions.calibration_trials.unique()))
    strategy = st.selectbox("Trained adaptation model", sorted(predictions.strategy.unique()))
    available = predictions.loc[
        (predictions.subject == subject)
        & (predictions.calibration_trials == size)
        & (predictions.strategy == strategy)
    ]
    repetition = st.selectbox("Calibration repetition", sorted(available.repetition.unique()))
    available = available.loc[available.repetition == repetition]
    calibration_ids = json.loads(available.calibration_trial_ids.iloc[0])
    st.write("Calibration trials (used for adaptation)")
    st.code(", ".join(calibration_ids))
    st.write("Untouched test trials")
    trial_id = st.selectbox("Test trial", available.trial_id.tolist())
    row = available.loc[available.trial_id == trial_id].iloc[0]
    st.caption("The selected test trial is absent from the calibration list and all model fitting.")
    performance = gains.loc[
        (gains.subject == subject)
        & (gains.calibration_trials == size)
        & (gains.strategy == strategy)
    ]
    if len(performance):
        item = performance.iloc[0]
        left, right = st.columns(2)
        left.metric("Matched zero-shot BA", f"{item.matched_zero_shot:.3f}")
        right.metric("Adapted BA", f"{item.balanced_accuracy:.3f}", f"{item.adaptation_gain:+.3f}")
    probability = float(row.uncalibrated_probability)
    confidence = max(probability, 1 - probability)
    if uncertainty_path.exists() and strategy == "source_only":
        uncertainty = _cached_table(str(uncertainty_path), uncertainty_path.stat().st_mtime_ns)
        matched = uncertainty.loc[
            (uncertainty.subject == subject)
            & (uncertainty.trial_index == row.trial_index)
            & (uncertainty.method == "sigmoid")
        ]
        if len(matched):
            probability = float(matched.probability_right.iloc[0])
            confidence = float(matched.confidence.iloc[0])
            st.caption("Probability: source-grouped sigmoid calibration")
    if st.button("Replay adapted prediction"):
        label = int(row.predicted_label)
        intention = "LEFT HAND" if label == 0 else "RIGHT HAND"
        st.subheader(intention)
        st.write(f"Probability of RIGHT: {probability:.3f} · confidence: {confidence:.3f}")
        st.caption("Confidence is retrospective and not a clinically safe reliability estimate.")
        truth = "LEFT HAND" if int(row.true_label) == 0 else "RIGHT HAND"
        st.write(f"True recorded instruction (revealed after inference): {truth}")
        virtual_hand(label, int(repetition) + 1)
