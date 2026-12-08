from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def bootstrap_interval(values, replicates=10000, seed=20261121, statistic="mean") -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires a finite one-dimensional sample")
    fn = np.mean if statistic == "mean" else np.median if statistic == "median" else None
    if fn is None:
        raise ValueError("statistic must be mean or median")
    rng = np.random.default_rng(seed)
    draws = fn(rng.choice(values, (replicates, len(values)), replace=True), axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "statistic": statistic,
        "estimate": float(fn(values)),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "replicates": int(replicates),
        "seed": int(seed),
        "unit": "patient",
        "method": "percentile bootstrap",
    }


def paired_test(delta: np.ndarray, bootstrap_replicates=10000, seed=20261121) -> dict:
    delta = np.asarray(delta, dtype=float)
    nonzero = delta[delta != 0]
    p = (
        float(wilcoxon(delta, zero_method="wilcox", method="approx").pvalue)
        if len(nonzero)
        else 1.0
    )
    ranks = rankdata(np.abs(nonzero))
    effect = float(np.sum(ranks * np.sign(nonzero)) / ranks.sum()) if len(ranks) else 0.0
    ci = bootstrap_interval(delta, bootstrap_replicates, seed, "mean")
    return {
        "patients": int(len(delta)),
        "mean_difference": float(delta.mean()),
        "median_difference": float(np.median(delta)),
        "rank_biserial": effect,
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "p_value": p,
    }


def holm_adjust(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    output = np.empty_like(adjusted)
    output[order] = adjusted
    return output


def calibration_comparisons(patient_results: pd.DataFrame, seed=20261121) -> pd.DataFrame:
    """Paired tests on repetition-averaged patient scores for the weighted strategy."""
    records = []
    for size in (4, 8, 12):
        matched = patient_results.loc[
            (patient_results.calibration_trials == size)
            & patient_results.strategy.isin(["source_only", "target_weighted"])
        ].pivot(index="subject", columns="strategy", values="balanced_accuracy")
        delta = matched.target_weighted - matched.source_only
        result = paired_test(delta.dropna().to_numpy(), seed=seed + size)
        records.append({"a_trials": 0, "b_trials": size, **result})
    adapted = patient_results.loc[patient_results.strategy == "target_weighted"].pivot(
        index="subject", columns="calibration_trials", values="balanced_accuracy"
    )
    for a, b in [(4, 8), (8, 12)]:
        paired = adapted[[a, b]].dropna()
        result = paired_test((paired[b] - paired[a]).to_numpy(), seed=seed + a + b)
        records.append({"a_trials": a, "b_trials": b, **result})
    output = pd.DataFrame(records)
    output["p_holm"] = holm_adjust(output.p_value)
    return output


def all_strategy_comparisons(patient_results: pd.DataFrame, seed=20261121) -> pd.DataFrame:
    records = []
    for size, group in patient_results.groupby("calibration_trials"):
        table = group.pivot(index="subject", columns="strategy", values="balanced_accuracy")
        for a, b in combinations(sorted(table.columns), 2):
            paired = table[[a, b]].dropna()
            result = paired_test((paired[b] - paired[a]).to_numpy(), seed=seed + int(size))
            records.append({"calibration_trials": size, "a": a, "b": b, **result})
    output = pd.DataFrame(records)
    if len(output):
        output["p_holm"] = holm_adjust(output.p_value)
    return output


def finite_permutation_p(observed: float, null_values: np.ndarray) -> float:
    null_values = np.asarray(null_values, dtype=float)
    return float((1 + np.count_nonzero(null_values >= observed)) / (len(null_values) + 1))
