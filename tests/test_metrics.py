import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics, summarize
from src.evaluation.statistical_analysis import paired_comparisons


def test_known_metrics_and_missing_auc():
    result = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.7, 0.8, 0.9])
    assert result["balanced_accuracy"] == 0.75
    assert result["left_recall"] == 0.5
    assert result["right_recall"] == 1
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert compute_metrics([0, 0], [0, 0])["roc_auc"] is None
    assert summarize([0.5, 0.8])["mean"] == 0.65


def test_identical_models_have_no_difference():
    rows = pd.DataFrame(
        [
            {"experiment": "test", "subject": s, "name": name, "balanced_accuracy": 0.6}
            for s in range(4)
            for name in ["a", "b", "c"]
        ]
    )
    stats = paired_comparisons(rows)
    assert np.all(stats.p_holm == 1)
    assert np.all(stats.rank_biserial == 0)
