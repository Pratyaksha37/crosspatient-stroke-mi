from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class EEGData:
    """Trial signals in volts; labels 0=left, 1=right; no metadata enters X."""

    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    sfreq: float
    channels: list[str]
    metadata: pd.DataFrame
    provenance: dict = field(default_factory=dict)

    def validate(self) -> "EEGData":
        if self.X.ndim != 3 or min(self.X.shape) < 1:
            raise ValueError("Expected nonempty trials × channels × samples")
        n, c, t = self.X.shape
        if self.y.shape != (n,) or self.groups.shape != (n,) or len(self.metadata) != n:
            raise ValueError("Signals, labels, groups and metadata must align")
        if not np.isfinite(self.X).all() or not np.isfinite(self.sfreq) or self.sfreq <= 0:
            raise ValueError("Nonfinite signals or invalid sampling frequency")
        if c != len(self.channels) or len(set(self.channels)) != c:
            raise ValueError("Channel names must be unique and match signal dimensions")
        if any(not isinstance(ch, str) or not ch.strip() for ch in self.channels):
            raise ValueError("Empty or invalid channel names")
        if set(np.unique(self.y)) != {0, 1}:
            raise ValueError("Dataset must contain both labels: 0=left, 1=right")
        if pd.isna(self.groups).any() or "subject" not in self.metadata:
            raise ValueError("Missing patient identity")
        if not np.array_equal(self.groups, self.metadata.subject.to_numpy()):
            raise ValueError("Patient metadata is misaligned")
        if "trial_id" not in self.metadata or self.metadata.trial_id.duplicated().any():
            raise ValueError("Unique trial IDs required")
        if t < 16 or np.any(np.var(self.X, axis=-1) <= 0):
            raise ValueError("Too few samples or flat EEG channels")
        return self


def encode_labels(labels) -> np.ndarray:
    mapping = {"left_hand": 0, "right_hand": 1}
    try:
        return np.array([mapping[v] for v in labels], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unknown motor imagery label: {exc}") from exc


def valid_trials(X: np.ndarray) -> np.ndarray:
    return np.isfinite(X).all(axis=(1, 2)) & (np.var(X, axis=-1) > 0).all(axis=1)
