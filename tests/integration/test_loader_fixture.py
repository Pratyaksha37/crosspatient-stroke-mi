"""Exercise the real MNE EDF parser and source-TSV adapter without downloading."""

import mne
import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_liu2024


def test_loader_real_edf_fixture(tmp_path, monkeypatch, config):
    from moabb.datasets import Liu2024

    rate = 100
    event_file = tmp_path / "events.tsv"
    pd.DataFrame({"value": [1, 2, 3, 1, 2, 3], "trial_type": [1, 1, 1, 2, 2, 2]}).to_csv(
        event_file, sep="\t", index=False
    )
    paths = {}
    for subject in range(1, 5):
        rng = np.random.default_rng(subject)
        signal = rng.normal(0, 5e-6, (5, 1200))
        signal[2:4] = 0
        signal[4] = 0
        signal[4, [0, 600]] = 1
        signal[4, [100, 700]] = 2
        signal[4, [500, 1100]] = 3
        raw = mne.io.RawArray(
            signal,
            mne.create_info(
                ["C3", "C4", "CPz", "HEOL", "STI"], rate, ["eeg", "eeg", "eeg", "eog", "stim"]
            ),
            verbose=False,
        )
        path = tmp_path / f"subject-{subject}.edf"
        raw.export(path, fmt="edf", overwrite=True, verbose=False, physical_range=(-100, 100))
        paths[subject] = str(path)
    monkeypatch.setattr(Liu2024, "data_infos", lambda self: (str(event_file), str(event_file)))
    monkeypatch.setattr(Liu2024, "data_path", lambda self, subject: [paths[subject]])
    data = load_liu2024("quick", config, tmp_path / "cache")
    assert data.X.shape == (8, 2, 400)
    assert data.y.tolist() == [0, 1] * 4
    assert data.groups.tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    assert data.channels == ["C3", "C4"]
    cached = load_liu2024("quick", config, tmp_path / "cache")
    np.testing.assert_array_equal(data.X, cached.X)
    # A duplicate under a different subject ID is rejected before cross-patient splitting.
    paths[2] = paths[1]
    with pytest.raises(ValueError, match="Duplicate EDF"):
        load_liu2024("quick", config, tmp_path / "another-cache")
