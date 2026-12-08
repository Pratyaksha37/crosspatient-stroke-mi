import numpy as np
import pytest
from sklearn.base import clone

from src.features.csp import make_csp
from src.features.fbcsp import FilterBankCSP
from src.features.riemannian import make_riemannian


@pytest.mark.parametrize("family", ["csp", "fbcsp", "riemannian"])
def test_features_are_finite_and_cloneable(eeg, family):
    estimator = {
        "csp": make_csp(4),
        "fbcsp": FilterBankCSP(sfreq=128, n_components=4),
        "riemannian": make_riemannian(),
    }[family]
    fitted = clone(estimator).fit(eeg.X[:24], eeg.y[:24])
    out = fitted.transform(eeg.X[24:])
    assert out.shape == (8, {"csp": 4, "fbcsp": 20, "riemannian": 21}[family])
    assert np.isfinite(out).all()
    if family == "riemannian":
        cov = fitted.named_steps["covariance"].transform(eeg.X[24:])
        assert (np.linalg.eigvalsh(cov) > 0).all()
        before = fitted.named_steps["tangent"].reference_.copy()
        fitted.transform(eeg.X[24:] * 10)
        np.testing.assert_array_equal(before, fitted.named_steps["tangent"].reference_)
