from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def paired_comparisons(results: pd.DataFrame, seed=42, bootstrap_samples=2000) -> pd.DataFrame:
    """Exploratory paired patient inference with Holm family-wise adjustment.

    Training sets overlap across LOSO folds. The patient bootstrap is descriptive,
    not a guarantee of independent-fold or prospective clinical uncertainty.
    """
    rng = np.random.default_rng(seed)
    records = []
    for experiment, group in results.groupby("experiment"):
        table = group.pivot(index="subject", columns="name", values="balanced_accuracy")
        for a, b in combinations(table.columns, 2):
            paired = table[[a, b]].dropna()
            if len(paired) != len(table) or len(paired) < 3:
                continue
            delta = (paired[a] - paired[b]).to_numpy()
            nonzero = delta[delta != 0]
            p = (
                float(wilcoxon(delta, zero_method="wilcox", method="approx").pvalue)
                if len(nonzero)
                else 1.0
            )
            ranks = rankdata(np.abs(nonzero))
            effect = float(np.sum(ranks * np.sign(nonzero)) / ranks.sum()) if len(ranks) else 0.0
            draws = rng.choice(delta, (bootstrap_samples, len(delta)), replace=True).mean(axis=1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            records.append(
                {
                    "experiment": experiment,
                    "a": a,
                    "b": b,
                    "patients": len(delta),
                    "mean_difference": float(delta.mean()),
                    "rank_biserial": effect,
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "p_value": p,
                }
            )
    result = pd.DataFrame(records)
    if len(result):
        order = np.argsort(result.p_value.to_numpy())
        adjusted = np.minimum(
            1,
            np.maximum.accumulate(
                result.p_value.to_numpy()[order] * (len(result) - np.arange(len(result)))
            ),
        )
        result.loc[result.index[order], "p_holm"] = adjusted
    return result


def selection_stability(results: pd.DataFrame) -> dict:
    output = {}
    for name, group in results.groupby("name"):
        sets = [set(v) for v in group.selected_indices]
        similarities = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b]
        output[name] = {
            "mean_index_jaccard": float(np.mean(similarities)) if similarities else None,
            "interpretation": "Index overlap only; CSP bases change between folds, not electrode importance",
        }
    return output
