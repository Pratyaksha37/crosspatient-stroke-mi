import numpy as np
import pytest

from src.evaluation.nested_validation import check_split, inner_splits, outer_splits
from src.experiments.specifications import specifications
from src.models.pipelines import build_pipeline
from src.models.tuning import tune
from src.preprocessing.eeg_preprocessing import EEGPreprocessor


def test_nested_splits(eeg):
    seen = []
    for train, test in outer_splits(eeg.y, eeg.groups):
        assert not set(eeg.groups[train]) & set(eeg.groups[test])
        seen.extend(test)
        for a, b in inner_splits(eeg.y[train], eeg.groups[train]):
            assert not set(eeg.groups[train[a]]) & set(eeg.groups[train[b]])
            assert not set(eeg.groups[test]) & set(eeg.groups[train[a]])
    assert sorted(seen) == list(range(len(eeg.y)))
    with pytest.raises(ValueError, match="leakage"):
        check_split(eeg.y, eeg.groups, np.array([0, 1]), np.array([2, 3]))


def test_actual_search_never_fits_outer_patient(eeg, config, monkeypatch):
    train, test = outer_splits(eeg.y, eeg.groups)[0]
    observed = []
    original = EEGPreprocessor.fit

    def record(self, X, y=None):
        trial_indices = [
            next(i for i, trial in enumerate(eeg.X) if np.array_equal(trial, x)) for x in X
        ]
        observed.append(set(trial_indices))
        return original(self, X, y)

    monkeypatch.setattr(EEGPreprocessor, "fit", record)
    spec = specifications("baseline")[1] | {"tuned": True}
    pipe = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config)
    search = tune(pipe, eeg.X[train], eeg.y[train], eeg.groups[train], spec, config, "quick")
    allowed = [set(train[a]) for a, _ in inner_splits(eeg.y[train], eeg.groups[train])]
    allowed.append(set(train))  # Final outer-training refit.
    assert len(observed) > 1
    assert all(scope in allowed and not scope & set(test) for scope in observed)
    assert np.isfinite(search.best_score_)


def test_full_randomized_search_has_bounded_candidates(eeg, config):
    spec = specifications("baseline")[1] | {"tuned": True}
    config["experiments"]["full_candidates"] = 2
    train, _ = outer_splits(eeg.y, eeg.groups)[0]
    pipeline = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config)
    search = tune(pipeline, eeg.X[train], eeg.y[train], eeg.groups[train], spec, config, "full")
    assert len(search.cv_results_["params"]) == 2
    assert np.isfinite(search.best_score_)
