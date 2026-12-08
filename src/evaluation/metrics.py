import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y, predicted, scores=None) -> dict:
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    recalls = [float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None for i in range(2)]
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "left_recall": recalls[0],
        "right_recall": recalls[1],
        "roc_auc": float(roc_auc_score(y, scores))
        if scores is not None and len(np.unique(y)) == 2
        else None,
        "confusion_matrix": matrix.tolist(),
    }


def summarize(values) -> dict:
    x = np.asarray(values, dtype=float)
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else None,
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
        "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
        "n": len(x),
    }
