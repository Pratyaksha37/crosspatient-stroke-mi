from dataclasses import replace

import numpy as np
import pytest

from src.data.loader import dataset_metadata, marker_onsets
from src.data.validation import encode_labels, valid_trials


def test_labels():
    assert encode_labels(["left_hand", "right_hand"]).tolist() == [0, 1]
    with pytest.raises(ValueError):
        encode_labels(["foot"])


def test_invalid_data(eeg):
    X = eeg.X.copy()
    X[0, 0, 0] = np.nan
    assert not valid_trials(X)[0]
    with pytest.raises(ValueError, match="Nonfinite"):
        replace(eeg, X=X).validate()
    with pytest.raises(ValueError, match="align"):
        replace(eeg, groups=eeg.groups[:-1]).validate()
    meta = eeg.metadata.copy()
    meta["subject"] = meta.subject + 1
    with pytest.raises(ValueError, match="misaligned"):
        replace(eeg, metadata=meta).validate()
    with pytest.raises(ValueError, match="Channel"):
        replace(eeg, channels=["C3"] * 6).validate()
    with pytest.raises(ValueError, match="trial IDs"):
        replace(eeg, metadata=eeg.metadata.assign(trial_id="duplicate")).validate()


def test_metadata_excludes_derived_recordings():
    meta = dataset_metadata()
    assert not {5, 15, 49} & set(meta["eligible_subjects"])
    assert set(meta["eligible_subjects"]).issubset(meta["available_subjects"])


def test_marker_onsets_do_not_include_instruction_or_break():
    assert marker_onsets(np.array([0, 1, 0, 2, 2, 0, 3, 0, 2, 0])).tolist() == [3, 8]


def test_imagery_alignment_uses_break_anchored_protocol_and_audits_extras():
    from src.data.loader import imagery_onsets

    stim = np.zeros(160)
    stim[[0, 80, 81]] = 1
    stim[[20, 62, 100, 150]] = 2
    stim[[60, 140]] = 3
    onsets, ignored = imagery_onsets(stim, 2, sfreq=10)
    assert onsets.tolist() == [20, 100]
    assert ignored["discarded_imagery_onsets"] == [62, 150]
    assert ignored["observed_instruction_onsets"] == [0, 80]
    stim[100] = 0
    with pytest.raises(ValueError, match="protocol-defined"):
        imagery_onsets(stim, 2, sfreq=10)
