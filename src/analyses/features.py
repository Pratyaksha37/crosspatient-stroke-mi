import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif

from src.models.pipelines import prepare_input
from src.utils.config import load_config


def load_replay(run: Path) -> dict[str, np.ndarray]:
    with np.load(run / "replay.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def prepare_combined(replay: dict[str, np.ndarray], model) -> np.ndarray:
    return prepare_input(replay["X"], model.spec, float(replay["sfreq"]), load_config())


def fold_features(
    run: Path,
    subject: int,
    prepared: np.ndarray,
    output: Path,
    model_name: str = "features_riemannian",
) -> np.ndarray:
    """Transform trials with the representation fitted without the target patient."""
    output.mkdir(parents=True, exist_ok=True)
    cache = output / f"subject-{subject}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return data["features"]
    bundle = joblib.load(run / f"models/{model_name}/subject-{subject}.joblib")
    model = bundle["model"]
    if subject in bundle["metadata"]["training_subjects"]:
        raise ValueError("Phase 1 model includes its claimed held-out patient")
    features = model.model_.named_steps["features"].transform(prepared).astype(np.float32)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, features=features)
    temporary.replace(cache)
    return features


def source_selector(features, y, groups, subject, k=20) -> tuple[SelectKBest, np.ndarray]:
    source = groups != subject
    selector = SelectKBest(f_classif, k=min(k, features.shape[1]))
    selector.fit(features[source], y[source])
    return selector, source


def trial_ids(groups: np.ndarray) -> np.ndarray:
    counters: dict[int, int] = {}
    values = []
    for group in groups:
        subject = int(group)
        index = counters.get(subject, 0)
        values.append(f"liu2024-{subject}-{index}")
        counters[subject] = index + 1
    return np.asarray(values)


def audit_phase1(run: Path) -> dict:
    results = __import__("pandas").read_csv(run / "patient_level_results.csv")
    predictions = __import__("pandas").read_csv(run / "predictions.csv")
    riemannian = results.loc[results.name == "features_riemannian"]
    feature_summary = (
        results.loc[results.experiment == "feature"]
        .groupby("name")
        .balanced_accuracy.agg(["mean", "std"])
        .round(10)
        .to_dict("index")
    )
    leakage = []
    for row in results.itertuples():
        training = json.loads(row.training_subjects)
        leakage.append(int(row.subject) in training)
    return {
        "run_id": run.name,
        "patients": int(results.subject.nunique()),
        "methods": int(results.name.nunique()),
        "patient_method_rows": int(len(results)),
        "predictions": int(len(predictions)),
        "riemannian_mean_balanced_accuracy": float(riemannian.balanced_accuracy.mean()),
        "feature_representation_summary": feature_summary,
        "all_methods_same_subjects": bool(
            results.groupby("name").subject.apply(lambda x: tuple(sorted(x))).nunique() == 1
        ),
        "heldout_in_training_violations": int(sum(leakage)),
        "duplicate_method_trial_predictions": int(
            predictions.duplicated(["name", "trial_id"]).sum()
        ),
        "completion": json.loads((run / "completion.json").read_text()),
    }
