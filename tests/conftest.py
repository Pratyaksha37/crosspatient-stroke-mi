import os

os.environ.setdefault("MPLCONFIGDIR", ".cache/matplotlib")

import mne
import pytest
from threadpoolctl import threadpool_limits

from src.data.synthetic import synthetic_eeg
from src.utils.config import load_config


@pytest.fixture(autouse=True)
def quiet_numerics():
    mne.set_log_level("ERROR")
    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def eeg():
    return synthetic_eeg(n_subjects=4, trials_per_subject=8, channels=6)


@pytest.fixture
def config():
    c = load_config()
    c["preprocessing"]["target_sfreq"] = 128.0
    c["experiments"]["components"] = 4
    return c
