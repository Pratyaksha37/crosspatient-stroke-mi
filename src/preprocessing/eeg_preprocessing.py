import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.filtering import bandpass, resample, validate_bands


class EEGPreprocessor(TransformerMixin, BaseEstimator):
    """Deterministic per-trial preprocessing, serialized inside every pipeline."""

    def __init__(self, sfreq=500.0, target_sfreq=250.0, band=(8.0, 30.0), order=4):
        self.sfreq = sfreq
        self.target_sfreq = target_sfreq
        self.band = band
        self.order = order

    def fit(self, X, y=None):
        self._validate(X)
        if self.band is not None:
            validate_bands([self.band], min(self.sfreq, self.target_sfreq))
        self.input_shape_ = X.shape[1:]
        return self

    def _validate(self, X):
        if X.ndim != 3 or not np.isfinite(X).all():
            raise ValueError("Expected finite trial tensor")

    def transform(self, X):
        check_is_fitted(self, "input_shape_")
        self._validate(X)
        if X.shape[1:] != self.input_shape_:
            raise ValueError("EEG channels or epoch duration differ from training")
        result = X if self.band is None else bandpass(X, self.sfreq, self.band, self.order)
        return resample(result, self.sfreq, self.target_sfreq)
