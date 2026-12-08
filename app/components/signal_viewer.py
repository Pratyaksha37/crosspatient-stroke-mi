import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import welch

from app.components.style import BLUE, ORANGE


def _line(df, x, y, color, x_title, y_title, height=230):
    return alt.Chart(df).mark_line(color=color, strokeWidth=1.2).encode(
        x=alt.X(f"{x}:Q", title=x_title),
        y=alt.Y(f"{y}:Q", title=y_title),
        tooltip=[alt.Tooltip(f"{x}:Q", format=".3f"), alt.Tooltip(f"{y}:Q", format=".2f")],
    ).properties(height=height).interactive(bind_y=False)


def signal_viewer(trial, sfreq, channels, model):
    default = channels.index("C3") if "C3" in channels else 0
    c = st.selectbox("EEG channel", range(len(channels)), index=default,
                     format_func=lambda i: channels[i],
                     help="C3 and C4 sit over the left and right motor cortex.")
    if hasattr(model, "preprocess_for_display"):
        filtered = model.preprocess_for_display(trial[None])[0]
        target = model.target_sfreq
        is_filter_bank = model.spec["features"] == "fbcsp"
    else:
        filtered = model.named_steps["preprocess"].transform(trial[None])[0]
        target = model.named_steps["preprocess"].target_sfreq
        is_filter_bank = model.named_steps["preprocess"].band is None

    raw_tab, filt_tab, psd_tab = st.tabs(["Recorded signal", "Model input", "Frequency content"])
    with raw_tab:
        df = pd.DataFrame({"Time (s)": np.arange(trial.shape[-1]) / sfreq,
                           "µV": trial[c] * 1e6})
        st.altair_chart(_line(df, "Time (s)", "µV", "#52606d", "Time (s)", "Amplitude (µV)"),
                        use_container_width=True)
        st.caption("As distributed: already baseline-corrected and 0.5–40 Hz filtered. "
                   "Scroll to zoom in time.")
    with filt_tab:
        df = pd.DataFrame({"Time (s)": np.arange(filtered.shape[-1]) / target,
                           "µV": filtered[c] * 1e6})
        st.altair_chart(_line(df, "Time (s)", "µV", BLUE, "Time (s)", "Amplitude (µV)"),
                        use_container_width=True)
        st.caption("After the model's own band-pass filter and resampling."
                   + (" FBCSP applies its sub-band filters in the next step."
                      if is_filter_bank else ""))
    with psd_tab:
        f, p = welch(filtered[c] * 1e6, fs=target, nperseg=min(512, filtered.shape[-1]))
        keep = f <= 45
        df = pd.DataFrame({"Hz": f[keep], "Power": p[keep]})
        band = alt.Chart(pd.DataFrame({"a": [8], "b": [30]})).mark_rect(
            color=ORANGE, opacity=0.08).encode(x="a:Q", x2="b:Q")
        st.altair_chart(band + _line(df, "Hz", "Power", BLUE, "Frequency (Hz)",
                                     "Power (µV²/Hz)"), use_container_width=True)
        st.caption("Shaded: 8–30 Hz, the mu and beta rhythms that motor imagery should change.")
