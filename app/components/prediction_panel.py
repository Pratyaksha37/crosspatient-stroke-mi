import streamlit as st

from app.components.style import pill


def hand_label(label: int) -> str:
    return "Left hand" if int(label) == 0 else "Right hand"


def prediction_panel(result, truth, extra: str = "") -> None:
    correct = int(result["label"]) == int(truth)
    side = "hand-left" if int(result["label"]) == 0 else "hand-right"
    score = result.get("decision_score")
    score_line = (f"Decision score {score:+.3f} (the sign shows the side; not a probability). "
                  if score is not None else "")
    st.markdown(
        f'<div class="result"><div class="kicker">MODEL PREDICTS</div>'
        f'<div class="big {side}">{hand_label(result["label"])}</div>'
        f'<div>{pill("Correct" if correct else "Incorrect", correct)} &nbsp;'
        f'<span class="muted">Recorded instruction: <b>{hand_label(truth)}</b></span></div>'
        f'<div class="small">{score_line}{extra}</div></div>',
        unsafe_allow_html=True)
