import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.analyses.adaptation import _classifier
from src.analyses.features import source_selector


def expected_calibration_error(y, probability, bins=10) -> float:
    y = np.asarray(y)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (probability >= lower) & (probability < upper if upper < 1 else probability <= upper)
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - probability[mask].mean())
    return float(total)


def reliability_rows(subject, method, y, probability, bins=10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (probability >= lower) & (probability < upper if upper < 1 else probability <= upper)
        rows.append(
            {
                "subject": subject,
                "method": method,
                "bin": index,
                "lower": lower,
                "upper": upper,
                "count": int(mask.sum()),
                "mean_probability": float(probability[mask].mean()) if mask.any() else np.nan,
                "observed_frequency": float(y[mask].mean()) if mask.any() else np.nan,
            }
        )
    return rows


def selective_rows(subject, y, probability, coverages) -> list[dict]:
    confidence = np.maximum(probability, 1 - probability)
    predicted = (probability >= 0.5).astype(int)
    order = np.argsort(-confidence)
    rows = []
    for requested in coverages:
        count = max(1, int(np.ceil(requested * len(y))))
        keep = order[:count]
        accuracy = float((predicted[keep] == y[keep]).mean())
        rows.append(
            {
                "subject": subject,
                "requested_coverage": requested,
                "coverage": count / len(y),
                "selective_accuracy": accuracy,
                "selective_risk": 1 - accuracy,
                "retained_trials": count,
                "total_trials": len(y),
                "method": "sigmoid_source_group_oof",
            }
        )
    return rows


def run_uncertainty(
    feature_by_subject,
    y,
    groups,
    selected_features=20,
    seed=20261121,
    c=1.0,
    inner_splits=3,
    coverages=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
):
    metrics, reliability, selective, predictions = [], [], [], []
    for subject in sorted(feature_by_subject):
        features = feature_by_subject[subject]
        selector, source_mask = source_selector(features, y, groups, subject, selected_features)
        X = selector.transform(features)
        source = np.flatnonzero(source_mask)
        target = np.flatnonzero(groups == subject)
        source_X, source_y, source_groups = X[source], y[source], groups[source]
        oof_scores = np.empty(len(source), dtype=float)
        splitter = GroupKFold(n_splits=inner_splits)
        for train, validation in splitter.split(source_X, source_y, source_groups):
            scaler = StandardScaler().fit(source_X[train])
            model = _classifier(seed, c).fit(scaler.transform(source_X[train]), source_y[train])
            oof_scores[validation] = model.decision_function(scaler.transform(source_X[validation]))
        final_scaler = StandardScaler().fit(source_X)
        final_model = _classifier(seed, c).fit(final_scaler.transform(source_X), source_y)
        target_scores = final_model.decision_function(final_scaler.transform(X[target]))
        calibrators = {
            "uncalibrated": lambda values: expit(values),
            "sigmoid": LogisticRegression(solver="lbfgs", random_state=seed).fit(
                oof_scores[:, None], source_y
            ),
            "isotonic": IsotonicRegression(out_of_bounds="clip").fit(oof_scores, source_y),
        }
        for method, calibrator in calibrators.items():
            if method == "uncalibrated":
                probability = calibrator(target_scores)
            elif method == "sigmoid":
                probability = calibrator.predict_proba(target_scores[:, None])[:, 1]
            else:
                probability = calibrator.predict(target_scores)
            probability = np.clip(probability, 1e-6, 1 - 1e-6)
            metrics.append(
                {
                    "subject": subject,
                    "method": method,
                    "brier_score": float(brier_score_loss(y[target], probability)),
                    "log_loss": float(log_loss(y[target], probability, labels=[0, 1])),
                    "ece": expected_calibration_error(y[target], probability),
                    "test_trials": len(target),
                    "calibration_source": "source-patient grouped out-of-fold scores",
                }
            )
            reliability.extend(reliability_rows(subject, method, y[target], probability))
            for index, prob in zip(target, probability):
                predictions.append(
                    {
                        "subject": subject,
                        "trial_index": int(index),
                        "true_label": int(y[index]),
                        "method": method,
                        "probability_right": float(prob),
                        "confidence": float(max(prob, 1 - prob)),
                        "predicted_label": int(prob >= 0.5),
                    }
                )
            if method == "sigmoid":
                selective.extend(selective_rows(subject, y[target], probability, coverages))
    return tuple(map(pd.DataFrame, (metrics, reliability, selective, predictions)))
