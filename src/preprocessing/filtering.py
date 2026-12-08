from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def validate_bands(bands, sfreq: float, allow_overlap: bool = False) -> None:
    if not bands or not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Empty bands or invalid sampling rate")
    previous = 0.0
    for low, high in bands:
        if not 0 < low < high < sfreq / 2:
            raise ValueError(f"Invalid band {low, high} for {sfreq} Hz")
        if not allow_overlap and low < previous:
            raise ValueError("Filter-bank bands overlap or are unordered")
        previous = high


def bandpass(X: np.ndarray, sfreq: float, band, order: int = 4) -> np.ndarray:
    """SOS Butterworth, forward/backward zero phase, odd-reflection padding.

    Order is the lowpass prototype order; bandpass doubles it, and forward/backward
    application squares the magnitude response. Offline use only.
    """
    validate_bands([band], sfreq)
    if not isinstance(order, int) or order < 1:
        raise ValueError("Filter order must be a positive integer")
    sos = butter(order, band, btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1, padtype="odd")


def resample(X: np.ndarray, sfreq: float, target: float) -> np.ndarray:
    if not np.isfinite(target) or target <= 0 or sfreq <= 0:
        raise ValueError("Invalid sampling frequency")
    if target == sfreq:
        return X.copy()
    ratio = Fraction(target / sfreq).limit_denominator(10000)
    return resample_poly(X, ratio.numerator, ratio.denominator, axis=-1, padtype="line")
