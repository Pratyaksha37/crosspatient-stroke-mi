import numpy as np


def extract_epochs(
    signal: np.ndarray, onsets, sfreq: float, tmin: float = 0, tmax: float = 4
) -> np.ndarray:
    """Half-open [onset+tmin, onset+tmax) windows, with no endpoint duplication."""
    if not 0 <= tmin < tmax or signal.ndim != 2 or sfreq <= 0:
        raise ValueError("Invalid epoch configuration")
    start, stop = round(tmin * sfreq), round(tmax * sfreq)
    windows = []
    for onset in onsets:
        a, b = int(onset) + start, int(onset) + stop
        if a < 0 or b > signal.shape[-1]:
            raise ValueError("Epoch exceeds recording boundary")
        windows.append(signal[:, a:b])
    if not windows:
        raise ValueError("No motor imagery events")
    return np.stack(windows)
