import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.features.csp import make_csp
from src.preprocessing.filtering import bandpass, validate_bands


class FilterBankCSP(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        sfreq=250.0,
        bands=((8, 12), (12, 16), (16, 20), (20, 24), (24, 30)),
        n_components=6,
        reg="oas",
        order=4,
        prefiltered=False,
    ):
        self.sfreq = sfreq
        self.bands = bands
        self.n_components = n_components
        self.reg = reg
        self.order = order
        self.prefiltered = prefiltered

    def _bands(self, X):
        if self.prefiltered:
            if X.ndim != 4 or X.shape[1] != len(self.bands):
                raise ValueError("Expected trials × bands × channels × samples")
            return [X[:, index] for index in range(len(self.bands))]
        return [bandpass(X, self.sfreq, band, self.order) for band in self.bands]

    def fit(self, X, y):
        validate_bands(self.bands, self.sfreq)
        n_channels = X.shape[2] if self.prefiltered else X.shape[1]
        if self.n_components > n_channels or len(np.unique(y)) != 2:
            raise ValueError("Invalid CSP component count or binary labels")
        self.csps_ = [
            make_csp(self.n_components, self.reg).fit(values.astype(np.float64), y)
            for values in self._bands(X)
        ]
        return self

    def transform(self, X):
        check_is_fitted(self, "csps_")
        return np.concatenate(
            [
                csp.transform(values.astype(np.float64))
                for csp, values in zip(self.csps_, self._bands(X))
            ],
            axis=1,
        )
