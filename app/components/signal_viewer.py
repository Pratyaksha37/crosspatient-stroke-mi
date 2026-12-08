import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import welch


def signal_viewer(trial, sfreq, channels, model):
    c = st.selectbox("EEG channel", range(len(channels)), format_func=lambda i: channels[i])
    t = np.arange(trial.shape[-1]) / sfreq
    st.line_chart(
        pd.DataFrame({"Distributed EEG (µV)": trial[c] * 1e6}, index=t), x_label="Time (s)"
    )
    if hasattr(model, "preprocess_for_display"):
        filtered = model.preprocess_for_display(trial[None])[0]
        target = model.target_sfreq
        is_filter_bank = model.spec["features"] == "fbcsp"
    else:
        filtered = model.named_steps["preprocess"].transform(trial[None])[0]
        target = model.named_steps["preprocess"].target_sfreq
        is_filter_bank = model.named_steps["preprocess"].band is None
    st.line_chart(
        pd.DataFrame(
            {"Model input after preprocessing (µV)": filtered[c] * 1e6},
            index=np.arange(filtered.shape[-1]) / target,
        ),
        x_label="Time (s)",
    )
    f, p = welch(filtered[c] * 1e6, fs=target, nperseg=min(512, filtered.shape[-1]))
    st.line_chart(
        pd.DataFrame({"Power (µV²/Hz)": p[f <= 50]}, index=f[f <= 50]), x_label="Frequency (Hz)"
    )
    if is_filter_bank:
        st.caption("FBCSP applies its subband filters in the following feature-extraction step.")
