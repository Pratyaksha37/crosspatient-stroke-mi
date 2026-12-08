import streamlit as st


def prediction_panel(result, truth):
    st.subheader(result["intention"])
    st.caption("Model prediction")
    st.write(f"Decision score: {result['decision_score']:.3f}")
    st.info("This score is not a calibrated probability or a measure of clinical certainty.")
    st.write("Retrospective true label: " + ("LEFT HAND" if truth == 0 else "RIGHT HAND"))
    st.write("Correct prediction" if result["label"] == truth else "Incorrect prediction")
