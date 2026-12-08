from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationSplit:
    subject: int
    per_class: int
    repetition: int
    calibration_indices: np.ndarray
    test_indices: np.ndarray


def balanced_calibration_split(
    y: np.ndarray,
    groups: np.ndarray,
    subject: int,
    per_class: int,
    repetition: int,
    seed: int,
) -> CalibrationSplit:
    """Select balanced target calibration trials and leave all others untouched."""
    target = np.flatnonzero(groups == subject)
    if not len(target):
        raise ValueError(f"Unknown target subject {subject}")
    chosen = []
    rng = np.random.default_rng(np.random.SeedSequence([seed, subject, per_class, repetition]))
    for label in (0, 1):
        candidates = target[y[target] == label]
        if len(candidates) <= per_class:
            raise ValueError("Calibration must leave at least one test trial per class")
        chosen.extend(rng.choice(candidates, per_class, replace=False).tolist())
    calibration = np.array(sorted(chosen), dtype=int)
    test = np.setdiff1d(target, calibration, assume_unique=True)
    if np.intersect1d(calibration, test).size or set(y[calibration]) != {0, 1}:
        raise RuntimeError("Invalid calibration/test partition")
    return CalibrationSplit(subject, per_class, repetition, calibration, test)


def assert_source_target_separation(
    source_indices: np.ndarray,
    split: CalibrationSplit,
    groups: np.ndarray,
) -> None:
    if np.any(groups[source_indices] == split.subject):
        raise AssertionError("Target patient leaked into source training")
    if np.intersect1d(source_indices, split.test_indices).size:
        raise AssertionError("Target test trial leaked into source training")
    if np.intersect1d(split.calibration_indices, split.test_indices).size:
        raise AssertionError("Calibration and test trials overlap")
