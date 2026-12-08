import numpy as np
import pandas as pd

from src.data.validation import EEGData


def synthetic_eeg(
    n_subjects=4, trials_per_subject=12, channels=8, sfreq=128.0, seconds=4.0, seed=42
) -> EEGData:
    """Deterministic engineering fixture; never evidence about patients."""
    if trials_per_subject % 2 or n_subjects < 3 or channels < 2:
        raise ValueError("Use >=3 groups, >=2 channels and an even trial count")
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(trials_per_subject) % 2, n_subjects)
    groups = np.repeat(np.arange(1, n_subjects + 1), trials_per_subject)
    t = np.arange(round(sfreq * seconds)) / sfreq
    X = rng.normal(size=(len(y), channels, len(t))) * 4e-6
    for i, label in enumerate(y):
        X[i, label] += (5e-6 + rng.uniform(0, 3e-6)) * np.sin(
            2 * np.pi * 10 * t + rng.uniform(0, 6)
        )
        X[i, 1 - label] += 2e-6 * np.sin(2 * np.pi * 21 * t)
        X[i] *= 1 + 0.04 * groups[i]
    names = ["C3", "C4", "Cz", "F3", "F4", "P3", "P4", "Pz"]
    names += [f"EEG{i}" for i in range(8, channels)]
    meta = pd.DataFrame({"subject": groups, "trial_id": [f"synthetic-{i}" for i in range(len(y))]})
    return EEGData(
        X, y, groups, sfreq, names[:channels], meta, {"source": "SYNTHETIC", "seed": seed}
    ).validate()
