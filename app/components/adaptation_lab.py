import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.components.prediction_panel import prediction_panel
from app.components.style import GREY, ORANGE, STRATEGY_NAMES, cards, patient_name
from app.components.virtual_hand import virtual_hand


@st.cache_data
def _cached_table(path: str, modified: int) -> pd.DataFrame:
    return pd.read_csv(path)


def _table(path: Path) -> pd.DataFrame:
    return _cached_table(str(path), path.stat().st_mtime_ns)


def _gain_chart(gains: pd.DataFrame) -> alt.Chart:
    summary = (gains.groupby(["strategy", "calibration_trials"]).adaptation_gain
               .agg(["mean", lambda g: (g < 0).sum()]).reset_index())
    summary.columns = ["strategy", "Calibration trials", "Mean gain", "Patients made worse"]
    summary["Strategy"] = summary.strategy.map(STRATEGY_NAMES)
    summary["Mean gain (points)"] = summary["Mean gain"] * 100
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#1f2933").encode(y="y:Q")
    bars = alt.Chart(summary).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Calibration trials:O", title="Calibration trials from the new patient",
                axis=alt.Axis(labelAngle=0)),
        xOffset="Strategy:N",
        y=alt.Y("Mean gain (points):Q", title="Change vs no calibration (percentage points)"),
        color=alt.Color("Strategy:N", legend=alt.Legend(orient="bottom", columns=2, title=None),
                        scale=alt.Scale(range=["#257de0", ORANGE, "#00b894", GREY])),
        tooltip=["Strategy", "Calibration trials",
                 alt.Tooltip("Mean gain (points):Q", format="+.2f"), "Patients made worse"],
    )
    return (bars + zero).properties(height=300)


def adaptation_lab(root: Path) -> None:
    predictions_path = root / "experiments/patient_calibration/calibration_predictions.csv.gz"
    gains_path = root / "experiments/patient_calibration/patient_adaptation_gain.csv"
    uncertainty_path = root / "experiments/confidence/uncertainty_predictions.csv"
    if not predictions_path.exists() or not gains_path.exists():
        st.info("Patient-calibration results are unavailable. Run `python -m src.analyses.run_all`.")
        return
    gains = _table(gains_path)

    st.markdown("#### Does a little data from the new patient help?")
    st.caption("Each patient gives 4, 8 or 12 labelled calibration trials (20 random draws each); "
               "the model is tested on that patient's remaining, untouched trials.")
    st.altair_chart(_gain_chart(gains), use_container_width=True)
    st.markdown("At best about **+1 percentage point**, and roughly half the patients get "
                "worse. No comparison survived multiple-comparison correction.")

    st.divider()
    st.markdown("#### Replay one calibrated prediction")
    predictions = _table(predictions_path)
    c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
    subject = c1.selectbox("Patient", sorted(predictions.subject.unique()),
                           format_func=patient_name)
    size = c2.selectbox("Calibration trials", sorted(predictions.calibration_trials.unique()))
    strategy = c3.selectbox("Strategy", sorted(predictions.strategy.unique()),
                            format_func=lambda s: STRATEGY_NAMES.get(s, s))
    available = predictions.loc[(predictions.subject == subject)
                                & (predictions.calibration_trials == size)
                                & (predictions.strategy == strategy)]
    repetition = c4.selectbox("Random draw", sorted(available.repetition.unique()),
                              format_func=lambda r: f"#{int(r) + 1}")
    available = available.loc[available.repetition == repetition]
    calibration_ids = json.loads(available.calibration_trial_ids.iloc[0])
    short = [i.rsplit("-", 1)[-1] for i in calibration_ids]

    performance = gains.loc[(gains.subject == subject) & (gains.calibration_trials == size)
                            & (gains.strategy == strategy)]
    if len(performance):
        item = performance.iloc[0]
        cards([
            ("No calibration", f"{item.matched_zero_shot:.3f}", "balanced accuracy", GREY),
            ("With calibration", f"{item.balanced_accuracy:.3f}",
             f"{item.adaptation_gain:+.3f} change · mean of 20 draws", ORANGE),
        ])

    left, right = st.columns([1, 1])
    with left:
        trial_id = st.selectbox(
            "Untouched test trial", available.trial_id.tolist(),
            format_func=lambda t: f"Trial {int(t.rsplit('-', 1)[-1]) + 1}")
        st.caption("Calibration trials used for this draw: "
                   + ", ".join(str(int(s) + 1) for s in short)
                   + ". The test trial is never among them.")
        go = st.button("Replay prediction", type="primary", use_container_width=True)
    row = available.loc[available.trial_id == trial_id].iloc[0]
    probability = float(row.uncalibrated_probability)
    note = ""
    if uncertainty_path.exists() and strategy == "source_only":
        uncertainty = _table(uncertainty_path)
        matched = uncertainty.loc[(uncertainty.subject == subject)
                                  & (uncertainty.trial_index == row.trial_index)
                                  & (uncertainty.method == "sigmoid")]
        if len(matched):
            probability = float(matched.probability_right.iloc[0])
            note = " (sigmoid-calibrated)"
    with right:
        if go:
            result = {"label": int(row.predicted_label), "decision_score": None}
            prediction_panel(
                result, int(row.true_label),
                extra=f"P(right hand) = {probability:.2f}{note}. Retrospective only; not a "
                      "clinically safe confidence.")
            virtual_hand(int(row.predicted_label), int(repetition) + 1)
        else:
            st.info("Pick a trial and press **Replay prediction**.")
