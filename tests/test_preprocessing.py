import numpy as np
import pytest

from src.preprocessing.eeg_preprocessing import EEGPreprocessor
from src.preprocessing.epoching import extract_epochs
from src.preprocessing.filtering import bandpass, resample, validate_bands


def test_epoch_half_open_and_bounds():
    x = np.arange(1000)[None, :]
    out = extract_epochs(x, [0, 500], 100, 0, 4)
    assert out.shape == (2, 1, 400)
    assert out[1, 0, 0] == 500 and out[1, 0, -1] == 899
    with pytest.raises(ValueError, match="boundary"):
        extract_epochs(x, [900], 100)


def test_filter_frequency_response():
    sfreq = 250
    t = np.arange(2500) / sfreq
    low, high = np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 60 * t)
    filtered = bandpass(low + high, sfreq, (8, 30))
    core = slice(250, -250)
    assert np.std(filtered[core] - low[core]) < 0.1
    assert np.isfinite(filtered).all()


def test_resample_and_metadata(eeg):
    groups = eeg.groups.copy()
    model = EEGPreprocessor(eeg.sfreq, 250, (8, 30))
    out = model.fit_transform(eeg.X, eeg.y)
    assert out.shape == (len(eeg.y), len(eeg.channels), 1000)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(groups, eeg.groups)
    assert resample(eeg.X, eeg.sfreq, eeg.sfreq).shape == eeg.X.shape
    with pytest.raises(ValueError):
        model.transform(eeg.X[:, :-1])


@pytest.mark.parametrize("bands", [[(30, 8)], [(0, 10)], [(8, 130)], [(8, 16), (12, 20)]])
def test_invalid_bands(bands):
    with pytest.raises(ValueError):
        validate_bands(bands, 250)
