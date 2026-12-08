import matplotlib.pyplot as plt
import mne

from src.visualization.common import save_figure


def fitted_feature_figures(model, data, subject, directory):
    """Inspect a saved outer-fold model without fitting anything on held-out EEG."""
    mask = data.groups == subject
    if hasattr(model, "feature_transform"):
        features = model.feature_transform(data.X[mask])
        csp = model.feature_extractor
    else:
        features = model[:2].transform(data.X[mask])
        csp = model.named_steps["features"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, name in [(0, "Left"), (1, "Right")]:
        ax.hist(features[data.y[mask] == label, 0], alpha=0.5, label=name, bins=8)
    ax.set(
        xlabel="First extracted feature",
        ylabel="Held-out trials",
        title=f"Patient {subject}: feature distribution",
    )
    ax.legend()
    save_figure(
        fig,
        directory,
        "feature_distribution",
        "Feature transform trained on other patients; descriptive inspection only, not used to tune models.",
    )
    montage = mne.channels.make_standard_montage("standard_1005")
    if hasattr(csp, "patterns_") and set(data.channels).issubset(montage.ch_names):
        info = mne.create_info(data.channels, data.sfreq, "eeg").set_montage(montage)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for i, ax in enumerate(axes):
            mne.viz.plot_topomap(csp.patterns_[i], info, axes=ax, show=False)
            ax.set_title(f"CSP pattern {i+1}")
        save_figure(
            fig,
            directory,
            "csp_patterns",
            "Spatial patterns learned from outer training patients; arbitrary sign and scale, not causal electrode importance.",
        )
