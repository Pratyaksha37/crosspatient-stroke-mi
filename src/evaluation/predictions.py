import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.utils.validation import check_is_fitted

from src.utils.reproducibility import versions

LABELS = {0: "LEFT HAND", 1: "RIGHT HAND"}


def decision_scores(model, X):
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def save_model(path: Path, model, metadata: dict) -> None:
    check_is_fitted(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    info = {
        **metadata,
        "versions": versions(),
        "labels": LABELS,
        "confidence": "uncalibrated; probabilities intentionally not displayed",
    }
    temporary = path.with_suffix(".tmp")
    joblib.dump({"model": model, "metadata": info}, temporary)
    temporary.replace(path)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))


def load_model(path: Path):
    # Only load locally generated, trusted artifacts: joblib is executable pickle.
    meta = json.loads(path.with_suffix(".json").read_text())
    installed = versions()
    for name, version in meta["versions"].items():
        if version != installed[name]:
            raise ValueError(f"Version mismatch: {name} {version} vs {installed[name]}")
    bundle = joblib.load(path)
    if bundle["metadata"] != meta:
        # JSON converts integer keys to strings; normalize before comparison.
        if json.loads(json.dumps(bundle["metadata"])) != meta:
            raise ValueError("Model metadata mismatch")
    return bundle["model"], meta


def predict_trials(model, X, *, sfreq, channels, metadata) -> list[dict]:
    X = np.asarray(X, dtype=float)
    if X.ndim == 2:
        X = X[None, ...]
    if sfreq != metadata["sfreq"] or list(channels) != metadata["channels"]:
        raise ValueError("Sampling rate or channel order differs from the trained model")
    if list(X.shape[1:]) != metadata["input_shape"] or not np.isfinite(X).all():
        raise ValueError("Invalid signal dimensions or values")
    predicted = model.predict(X)
    scores = decision_scores(model, X)
    return [
        {
            "label": int(y),
            "intention": LABELS[int(y)],
            "decision_score": float(score),
            "probability": None,
            "confidence": "Not calibrated on unseen patients",
        }
        for y, score in zip(predicted, scores)
    ]
