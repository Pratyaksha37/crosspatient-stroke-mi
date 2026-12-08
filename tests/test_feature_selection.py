import numpy as np
import pytest

from src.features.feature_selection import FeatureSelector


@pytest.mark.parametrize("method", ["none", "anova", "mi", "l1", "model"])
def test_selection(method):
    rng = np.random.default_rng(42)
    y = np.arange(80) % 2
    X = rng.normal(size=(80, 8))
    X[:, 3] += y * 10
    selector = FeatureSelector(method, 2).fit(X[:60], y[:60])
    out = selector.transform(X[60:])
    assert out.shape == (20, 8 if method == "none" else 2)
    assert 3 in selector.get_support(indices=True)
    assert np.isfinite(out).all()
    assert FeatureSelector(method, 100).fit_transform(X, y).shape[1] == 8
