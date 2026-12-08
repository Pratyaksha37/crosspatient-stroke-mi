import numpy as np
from pyriemann.utils.mean import mean_riemann

from src.experiments.lesion_mirroring import PAIRS, mirror, mirror_index
from src.experiments.signal_checks import CHANNELS, recenter, zscore_by_patient


def _spd(n_trials, n_ch, rng):
    a = rng.standard_normal((n_trials, n_ch, 3 * n_ch))
    return a @ a.transpose(0, 2, 1) / a.shape[-1] + 0.1 * np.eye(n_ch)


def test_mirror_index_swaps_homologous_pairs_and_keeps_midline():
    perm = mirror_index(CHANNELS)
    assert CHANNELS[perm[CHANNELS.index("C3")]] == "C4"
    assert CHANNELS[perm[CHANNELS.index("FP1")]] == "FP2"
    for midline in ["Fz", "FCz", "Cz", "Pz", "Oz"]:
        assert CHANNELS[perm[CHANNELS.index(midline)]] == midline
    np.testing.assert_array_equal(perm[perm], np.arange(len(CHANNELS)))  # involution
    assert len(PAIRS) * 2 + 5 == len(CHANNELS)


def test_mirror_changes_only_listed_subjects():
    rng = np.random.default_rng(0)
    covs = _spd(8, len(CHANNELS), rng)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    groups = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    c, yy = mirror(covs, y, groups, {2}, CHANNELS)
    np.testing.assert_array_equal(c[:4], covs[:4])
    np.testing.assert_array_equal(yy[:4], y[:4])
    np.testing.assert_array_equal(yy[4:], 1 - y[4:])
    i3, i4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    np.testing.assert_allclose(c[4:, i3, i3], covs[4:, i4, i4])


def test_recenter_whitens_each_patient_without_labels():
    rng = np.random.default_rng(1)
    covs = np.concatenate([_spd(10, 4, rng) * 3.0, _spd(10, 4, rng)])
    groups = np.repeat([1, 2], 10)
    out = recenter(covs, groups)
    for g in (1, 2):
        np.testing.assert_allclose(mean_riemann(out[groups == g]), np.eye(4), atol=1e-5)
    np.testing.assert_allclose(out[:10], recenter(covs[:10], groups[:10]))  # patients independent


def test_zscore_by_patient():
    rng = np.random.default_rng(2)
    F = rng.standard_normal((20, 3)) + np.repeat([[0.0], [5.0]], 10, axis=0)
    out = zscore_by_patient(F, np.repeat([1, 2], 10))
    np.testing.assert_allclose(out[:10].mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(out[10:].std(0), 1, atol=1e-9)
