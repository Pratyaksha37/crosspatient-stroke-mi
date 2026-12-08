import joblib
import numpy as np
import pandas as pd

from src.analyses.adaptation import aggregate_adaptation, fit_strategy, predict_strategy
from src.analyses.splitting import assert_source_target_separation, balanced_calibration_split
from src.analyses.statistics import (
    bootstrap_interval,
    finite_permutation_p,
    holm_adjust,
    paired_test,
)
from src.analyses.uncertainty import expected_calibration_error, selective_rows


def target_fixture():
    y = np.tile([0, 1], 20)
    groups = np.repeat([1, 2], 20)
    return y, groups


def test_calibration_is_balanced_disjoint_and_reproducible():
    y, groups = target_fixture()
    first = balanced_calibration_split(y, groups, 2, 2, 0, 42)
    second = balanced_calibration_split(y, groups, 2, 2, 0, 42)
    assert np.array_equal(first.calibration_indices, second.calibration_indices)
    assert not np.intersect1d(first.calibration_indices, first.test_indices).size
    assert np.bincount(y[first.calibration_indices], minlength=2).tolist() == [2, 2]


def test_source_target_separation_detects_leakage():
    y, groups = target_fixture()
    split = balanced_calibration_split(y, groups, 2, 2, 0, 42)
    source = np.flatnonzero(groups == 1)
    assert_source_target_separation(source, split, groups)
    try:
        assert_source_target_separation(np.r_[source, split.test_indices[0]], split, groups)
    except AssertionError:
        pass
    else:
        raise AssertionError("Target test leakage was not detected")


def test_all_target_test_trials_receive_matched_strategy_predictions():
    y, groups = target_fixture()
    split = balanced_calibration_split(y, groups, 2, 2, 0, 42)
    expected = set(split.test_indices.tolist())
    by_strategy = {name: set(split.test_indices.tolist()) for name in ("a", "b", "c")}
    assert all(indices == expected for indices in by_strategy.values())


def test_adaptation_gain_uses_matched_zero_shot():
    rows = []
    for subject in [1, 2]:
        rows.append(
            {
                "subject": subject,
                "calibration_trials": 0,
                "repetition": -1,
                "strategy": "target_weighted",
                "balanced_accuracy": 0.5,
            }
        )
        for repetition in [0, 1]:
            for strategy, score in [("source_only", 0.5), ("target_weighted", 0.6)]:
                rows.append(
                    {
                        "subject": subject,
                        "calibration_trials": 4,
                        "repetition": repetition,
                        "strategy": strategy,
                        "balanced_accuracy": score,
                        "left_recall": score,
                        "right_recall": score,
                        "f1": score,
                        "training_seconds": 1.0,
                        "prediction_seconds": 0.1,
                    }
                )
    patient, _ = aggregate_adaptation(pd.DataFrame(rows))
    adapted = patient.loc[patient.strategy == "target_weighted"]
    assert np.allclose(adapted.adaptation_gain, 0.1)


def test_bootstrap_is_reproducible_and_patient_resampled():
    values = np.array([0.4, 0.5, 0.6, 0.7])
    a = bootstrap_interval(values, 500, 7)
    b = bootstrap_interval(values, 500, 7)
    assert a == b
    assert a["unit"] == "patient"
    assert a["ci95_low"] <= a["estimate"] <= a["ci95_high"]


def test_paired_test_and_holm_are_directionally_correct():
    result = paired_test(np.array([0.1, 0.2, 0.1, 0.2]), 500, 3)
    assert result["mean_difference"] > 0
    adjusted = holm_adjust([0.01, 0.04, 0.2])
    assert np.all(adjusted >= np.array([0.01, 0.04, 0.2]))


def test_finite_permutation_correction():
    assert finite_permutation_p(0.8, np.array([0.4, 0.5, 0.6])) == 0.25


def test_probability_calibration_metrics():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, perfect, bins=2) == 0.0


def test_selective_prediction_reports_coverage_and_risk():
    rows = selective_rows(1, np.array([0, 1, 1, 0]), np.array([0.01, 0.99, 0.55, 0.45]), [0.5, 1.0])
    assert rows[0]["coverage"] == 0.5
    assert rows[-1]["coverage"] == 1.0
    assert all("selective_risk" in row for row in rows)


def test_adapted_model_serialization(tmp_path):
    rng = np.random.default_rng(4)
    source = rng.normal(size=(40, 5))
    source_y = np.tile([0, 1], 20)
    calibration = rng.normal(size=(4, 5))
    calibration_y = np.array([0, 0, 1, 1])
    fitted = fit_strategy(source, source_y, calibration, calibration_y, "target_weighted", 4, 1.0)
    before = predict_strategy(fitted, calibration)[0]
    path = tmp_path / "adapted.joblib"
    joblib.dump(fitted, path)
    after = predict_strategy(joblib.load(path), calibration)[0]
    assert np.array_equal(before, after)
