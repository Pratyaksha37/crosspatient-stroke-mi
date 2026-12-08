import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.analyses.features import source_selector, trial_ids
from src.analyses.statistics import bootstrap_interval, finite_permutation_p
from src.evaluation.metrics import compute_metrics


def zero_shot_baseline(feature_by_subject, y, groups, selected_features=20, seed=20261121, c=1.0):
    rows, predictions = [], []
    ids = trial_ids(groups)
    for subject in sorted(feature_by_subject):
        features = feature_by_subject[subject]
        selector, source = source_selector(features, y, groups, subject, selected_features)
        X = selector.transform(features)
        target = ~source
        scaler = StandardScaler().fit(X[source])
        model = LogisticRegression(C=c, solver="liblinear", max_iter=3000, random_state=seed).fit(
            scaler.transform(X[source]), y[source]
        )
        predicted = model.predict(scaler.transform(X[target]))
        scores = model.decision_function(scaler.transform(X[target]))
        metrics = compute_metrics(y[target], predicted, scores)
        rows.append({"subject": subject, "test_trials": int(target.sum()), **metrics})
        for index, prediction, score in zip(np.flatnonzero(target), predicted, scores):
            predictions.append(
                {
                    "subject": subject,
                    "trial_id": ids[index],
                    "trial_index": int(index),
                    "true_label": int(y[index]),
                    "predicted_label": int(prediction),
                    "decision_score": float(score),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(predictions)


def permutation_test(
    feature_by_subject,
    y,
    groups,
    observed,
    permutations=1000,
    selected_features=20,
    seed=20261121,
    c=1.0,
    checkpoint: Path | None = None,
):
    existing = pd.read_csv(checkpoint) if checkpoint and checkpoint.exists() else pd.DataFrame()
    expected_subjects = len(feature_by_subject)
    if len(existing) and (
        "outer_patients" not in existing or not existing.outer_patients.eq(expected_subjects).all()
    ):
        existing = pd.DataFrame()
    records = existing.to_dict("records")
    start = len(existing)
    subjects = sorted(feature_by_subject)
    for permutation in range(start, permutations):
        rng = np.random.default_rng(np.random.SeedSequence([seed, permutation]))
        shuffled = y.copy()
        for group in np.unique(groups):
            index = np.flatnonzero(groups == group)
            shuffled[index] = rng.permutation(shuffled[index])
        patient_scores = []
        for subject in subjects:
            features = feature_by_subject[subject]
            selector, source = source_selector(
                features, shuffled, groups, subject, selected_features
            )
            X = selector.transform(features)
            target = ~source
            scaler = StandardScaler().fit(X[source])
            model = LogisticRegression(
                C=c, solver="liblinear", max_iter=3000, random_state=seed
            ).fit(scaler.transform(X[source]), shuffled[source])
            predicted = model.predict(scaler.transform(X[target]))
            patient_scores.append(compute_metrics(y[target], predicted)["balanced_accuracy"])
        records.append(
            {
                "permutation": permutation,
                "mean_patient_balanced_accuracy": float(np.mean(patient_scores)),
                "seed": seed,
                "outer_patients": expected_subjects,
                "exchangeability": "training labels permuted independently within each source patient; target labels untouched",
            }
        )
        if checkpoint and ((permutation + 1) % 10 == 0 or permutation + 1 == permutations):
            temporary = checkpoint.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(temporary, index=False)
            temporary.replace(checkpoint)
    output = pd.DataFrame(records)
    p_value = finite_permutation_p(observed, output.mean_patient_balanced_accuracy.to_numpy())
    return output, p_value


def distribution_analysis(X, y, groups, sfreq, channels) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive raw-signal and band-power variability; not a predictive embedding."""
    frequencies, spectrum = welch(X, fs=sfreq, nperseg=min(512, X.shape[-1]), axis=-1)
    bands = {"mu": (8, 13), "beta": (13, 30), "combined": (8, 30)}
    trial_rows = []
    log_power = []
    for name, (low, high) in bands.items():
        mask = (frequencies >= low) & (frequencies <= high)
        values = np.log10(np.trapz(spectrum[..., mask], frequencies[mask], axis=-1) + 1e-20)
        log_power.append(values)
    matrix = np.concatenate(log_power, axis=1)
    embedding = PCA(n_components=2, random_state=0).fit_transform(
        StandardScaler().fit_transform(matrix)
    )
    for index in range(len(X)):
        row = {
            "trial_index": index,
            "subject": int(groups[index]),
            "label": int(y[index]),
            "median_absolute_amplitude_uv": float(np.median(np.abs(X[index])) * 1e6),
            "rms_amplitude_uv": float(np.sqrt(np.mean(X[index] ** 2)) * 1e6),
            "mean_channel_variance_uv2": float(np.var(X[index], axis=1).mean() * 1e12),
            "pca1": float(embedding[index, 0]),
            "pca2": float(embedding[index, 1]),
        }
        offset = 0
        for name in bands:
            values = matrix[index, offset : offset + len(channels)]
            row[f"{name}_log10_power"] = float(values.mean())
            offset += len(channels)
        trial_rows.append(row)
    trial = pd.DataFrame(trial_rows)
    patient = trial.groupby("subject", as_index=False).agg(
        median_absolute_amplitude_uv=("median_absolute_amplitude_uv", "mean"),
        rms_amplitude_uv=("rms_amplitude_uv", "mean"),
        mean_channel_variance_uv2=("mean_channel_variance_uv2", "mean"),
        mu_log10_power=("mu_log10_power", "mean"),
        beta_log10_power=("beta_log10_power", "mean"),
        combined_log10_power=("combined_log10_power", "mean"),
        within_patient_pca_dispersion=("pca1", "std"),
    )
    grand = (
        patient[["mu_log10_power", "beta_log10_power", "combined_log10_power"]].mean().to_numpy()
    )
    patient["between_patient_power_distance"] = np.linalg.norm(
        patient[["mu_log10_power", "beta_log10_power", "combined_log10_power"]].to_numpy() - grand,
        axis=1,
    )
    return trial, patient


def bootstrap_results(patient_performance, phase1_results, replicates, seed):
    rows = []
    for name, values in {
        "phase2_zero_shot": patient_performance.balanced_accuracy,
        "phase1_riemannian": phase1_results.loc[
            phase1_results.name == "features_riemannian", "balanced_accuracy"
        ],
    }.items():
        for statistic in ("mean", "median"):
            rows.append(
                {"condition": name, **bootstrap_interval(values, replicates, seed, statistic)}
            )
    return pd.DataFrame(rows)


def write_generalization_summary(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2))
