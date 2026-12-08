import numpy as np
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


def check_split(y, groups, train, test):
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Patient leakage detected")
    if set(y[train]) != {0, 1} or set(y[test]) != {0, 1}:
        raise ValueError("Each training/validation fold requires both classes")


def outer_splits(y, groups):
    if len(np.unique(groups)) < 3:
        raise ValueError("Nested group evaluation needs at least 3 patients")
    splits = list(LeaveOneGroupOut().split(np.zeros(len(y)), y, groups))
    for train, test in splits:
        check_split(y, groups, train, test)
    return splits


def inner_splits(y, groups, n_splits=3):
    n = min(n_splits, len(np.unique(groups)))
    if n < 2:
        raise ValueError("Inner validation needs >=2 training patients")
    splits = list(GroupKFold(n).split(np.zeros(len(y)), y, groups))
    for train, test in splits:
        check_split(y, groups, train, test)
    return splits
