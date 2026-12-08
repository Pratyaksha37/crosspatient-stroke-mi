import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.analyses.features import source_selector, trial_ids
from src.analyses.splitting import assert_source_target_separation, balanced_calibration_split
from src.evaluation.metrics import compute_metrics

STRATEGIES = ("source_only", "source_plus_target", "target_only", "target_weighted")


def _classifier(seed: int, c: float) -> LogisticRegression:
    return LogisticRegression(C=c, solver="liblinear", max_iter=3000, random_state=seed)


def fit_strategy(
    source_features: np.ndarray,
    source_y: np.ndarray,
    calibration_features: np.ndarray,
    calibration_y: np.ndarray,
    strategy: str,
    seed: int,
    c: float,
):
    if strategy == "source_only":
        X, y = source_features, source_y
        weights = None
    elif strategy == "source_plus_target":
        X = np.vstack([source_features, calibration_features])
        y = np.r_[source_y, calibration_y]
        weights = None
    elif strategy == "target_only":
        X, y = calibration_features, calibration_y
        weights = None
    elif strategy == "target_weighted":
        X = np.vstack([source_features, calibration_features])
        y = np.r_[source_y, calibration_y]
        target_weight = len(source_y) / len(calibration_y)
        weights = np.r_[np.ones(len(source_y)), np.full(len(calibration_y), target_weight)]
    else:
        raise ValueError(strategy)
    scaler = StandardScaler().fit(X, sample_weight=weights)
    model = _classifier(seed, c).fit(scaler.transform(X), y, sample_weight=weights)
    return scaler, model


def predict_strategy(bundle, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler, model = bundle
    scaled = scaler.transform(features)
    predicted = model.predict(scaled)
    score = model.decision_function(scaled)
    probability = model.predict_proba(scaled)[:, 1]
    return predicted, score, probability


def run_adaptation(
    feature_by_subject: dict[int, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    output: Path,
    calibration_per_class=(2, 4, 6),
    repetitions=20,
    selected_features=20,
    seed=20261121,
    c=1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    ids = trial_ids(groups)
    predictions, results = [], []
    model_dir = output / "models"
    for subject in sorted(feature_by_subject):
        features = feature_by_subject[subject]
        selector, source_mask = source_selector(features, y, groups, subject, selected_features)
        selected = selector.transform(features)
        source_indices = np.flatnonzero(source_mask)
        source_X, source_y = selected[source_indices], y[source_indices]
        full_target = np.flatnonzero(groups == subject)
        zero_bundle = fit_strategy(
            source_X,
            source_y,
            selected[full_target][:0],
            y[full_target][:0],
            "source_only",
            seed,
            c,
        )
        zero_pred, zero_score, _ = predict_strategy(zero_bundle, selected[full_target])
        zero_metrics = compute_metrics(y[full_target], zero_pred, zero_score)
        results.append(
            {
                "subject": subject,
                "calibration_trials": 0,
                "repetition": -1,
                "strategy": "target_weighted",
                "test_trials": len(full_target),
                "calibration_trial_ids": "[]",
                "test_trial_ids": json.dumps(ids[full_target].tolist()),
                "training_seconds": 0.0,
                "prediction_seconds": 0.0,
                **zero_metrics,
            }
        )
        for per_class in calibration_per_class:
            for repetition in range(repetitions):
                split = balanced_calibration_split(y, groups, subject, per_class, repetition, seed)
                assert_source_target_separation(source_indices, split, groups)
                calibration_X = selected[split.calibration_indices]
                calibration_y = y[split.calibration_indices]
                test_X = selected[split.test_indices]
                for strategy in STRATEGIES:
                    started = time.perf_counter()
                    bundle = fit_strategy(
                        source_X,
                        source_y,
                        calibration_X,
                        calibration_y,
                        strategy,
                        seed + repetition,
                        c,
                    )
                    training_seconds = time.perf_counter() - started
                    started = time.perf_counter()
                    predicted, scores, probabilities = predict_strategy(bundle, test_X)
                    prediction_seconds = time.perf_counter() - started
                    metrics = compute_metrics(y[split.test_indices], predicted, scores)
                    record = {
                        "subject": subject,
                        "calibration_trials": 2 * per_class,
                        "repetition": repetition,
                        "strategy": strategy,
                        "test_trials": len(split.test_indices),
                        "calibration_trial_ids": json.dumps(
                            ids[split.calibration_indices].tolist()
                        ),
                        "test_trial_ids": json.dumps(ids[split.test_indices].tolist()),
                        "training_seconds": training_seconds,
                        "prediction_seconds": prediction_seconds,
                        **metrics,
                    }
                    results.append(record)
                    for index, prediction, score, probability in zip(
                        split.test_indices, predicted, scores, probabilities
                    ):
                        predictions.append(
                            {
                                "subject": subject,
                                "trial_id": ids[index],
                                "trial_index": int(index),
                                "true_label": int(y[index]),
                                "predicted_label": int(prediction),
                                "decision_score": float(score),
                                "uncalibrated_probability": float(probability),
                                "calibration_trials": 2 * per_class,
                                "repetition": repetition,
                                "strategy": strategy,
                                "calibration_trial_ids": record["calibration_trial_ids"],
                            }
                        )
                    if repetition == 0:
                        destination = (
                            model_dir / strategy / f"subject-{subject}-n{2*per_class}.joblib"
                        )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        joblib.dump(
                            {
                                "selector": selector,
                                "scaler": bundle[0],
                                "classifier": bundle[1],
                                "subject": subject,
                                "calibration_trial_ids": ids[split.calibration_indices].tolist(),
                                "test_trial_ids": ids[split.test_indices].tolist(),
                                "feature_source": "Phase 1 source-only Riemannian fold transform",
                            },
                            destination,
                        )
    return pd.DataFrame(results), pd.DataFrame(predictions)


def aggregate_adaptation(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeated = results.loc[results.repetition >= 0]
    patient = repeated.groupby(["subject", "calibration_trials", "strategy"], as_index=False).agg(
        balanced_accuracy=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        left_recall=("left_recall", "mean"),
        right_recall=("right_recall", "mean"),
        f1=("f1", "mean"),
        training_seconds=("training_seconds", "mean"),
        prediction_seconds=("prediction_seconds", "mean"),
        repetitions=("repetition", "nunique"),
    )
    zero = results.loc[results.calibration_trials == 0, ["subject", "balanced_accuracy"]].rename(
        columns={"balanced_accuracy": "zero_shot_full40"}
    )
    patient = patient.merge(zero, on="subject", how="left")
    fair_zero = patient.loc[
        patient.strategy == "source_only", ["subject", "calibration_trials", "balanced_accuracy"]
    ].rename(columns={"balanced_accuracy": "matched_zero_shot"})
    patient = patient.merge(fair_zero, on=["subject", "calibration_trials"], how="left")
    patient["adaptation_gain"] = patient.balanced_accuracy - patient.matched_zero_shot
    summary = patient.groupby(["calibration_trials", "strategy"], as_index=False).agg(
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        sd_balanced_accuracy=("balanced_accuracy", "std"),
        mean_gain=("adaptation_gain", "mean"),
        median_gain=("adaptation_gain", "median"),
        improved=("adaptation_gain", lambda x: int((x > 0).sum())),
        worsened=("adaptation_gain", lambda x: int((x < 0).sum())),
        unchanged=("adaptation_gain", lambda x: int((x == 0).sum())),
        patients=("subject", "nunique"),
    )
    return patient, summary
