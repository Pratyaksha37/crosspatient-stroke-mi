import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch

from src.preprocessing.filtering import bandpass
from src.visualization.common import save_figure


def exploratory_figures(data, directory, config):
    label = data.provenance["source"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "context.txt").write_text(
        f"{label} · {data.provenance.get('mode', 'synthetic development').upper()}"
    )
    t = np.arange(data.X.shape[-1]) / data.sfreq
    signal = data.X[0]
    filtered = bandpass(
        signal,
        data.sfreq,
        config["preprocessing"]["bands"]["combined"],
        config["preprocessing"]["filter_order"],
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for axis, values, title in zip(
        axes, [signal, filtered], ["Distributed EEG", "8–30 Hz filtered"]
    ):
        for c in range(min(4, len(data.channels))):
            axis.plot(t, values[c] * 1e6 + c * 60, lw=0.7, label=data.channels[c])
        axis.set(ylabel="Amplitude + offset (µV)", title=f"{label}: {title}")
        axis.legend(ncol=4)
    axes[-1].set_xlabel("Time from window start (s)")
    save_figure(
        fig,
        directory,
        "raw_vs_filtered",
        "First usable trial. Distributed Liu2024 EDF is already preprocessed; traces offset by 60 µV.",
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    for y, name in [(0, "Left"), (1, "Right")]:
        i = np.flatnonzero(data.y == y)[0]
        ax.plot(t, data.X[i, 0] * 1e6, label=f"{name} trial · {data.channels[0]}", alpha=0.7)
    ax.set(xlabel="Time (s)", ylabel="Amplitude (µV)", title=f"{label}: imagery trial examples")
    ax.legend()
    save_figure(
        fig, directory, "trial_examples", "First usable trial of each class; descriptive only."
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    for values, name in [(signal, "Distributed"), (filtered, "Filtered")]:
        f, power = welch(values[0] * 1e6, fs=data.sfreq, nperseg=min(512, len(t)))
        ax.semilogy(f, power, label=name)
    ax.set(
        xlim=(0, 50),
        xlabel="Frequency (Hz)",
        ylabel="PSD (µV²/Hz)",
        title=f"{label}: Welch spectrum",
    )
    ax.legend()
    save_figure(
        fig, directory, "frequency_spectrum", "Welch density for the first channel and trial."
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(["Left", "Right"], np.bincount(data.y))
    patients, counts = np.unique(data.groups, return_counts=True)
    axes[1].bar(patients.astype(str), counts)
    axes[0].set(title=f"{label}: class distribution", ylabel="Trials")
    axes[1].set(title="Usable trials per patient", xlabel="Patient", ylabel="Trials")
    axes[1].tick_params(axis="x", rotation=90)
    save_figure(
        fig,
        directory,
        "trial_distribution",
        "Counts after explicit validity checks; no labels inferred from class balance.",
    )
    montage = mne.channels.make_standard_montage("standard_1005")
    if set(data.channels).issubset(montage.ch_names):
        info = mne.create_info(data.channels, data.sfreq, "eeg").set_montage(montage)
        fig = mne.viz.plot_sensors(info, show=False)
        fig.suptitle(f"{label}: standard channel locations")
        save_figure(
            fig,
            directory,
            "channel_locations",
            "Standard montage illustration, not individually digitized coordinates.",
        )
