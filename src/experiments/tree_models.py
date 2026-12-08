"""Do tree ensembles (Random Forest, gradient boosting) beat logistic regression here?

Same leakage-safe setup as signal_checks: per-patient label-free re-centring, then
leave-one-patient-out with the tangent space fitted inside each training fold.
Training balanced accuracy is reported next to test balanced accuracy to expose overfitting.

Usage:
    python -m src.experiments.tree_models --jobs 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline

from src.experiments.signal_checks import SEED, recenter, summarize, ts_lr
from src.preprocessing.filtering import bandpass, resample


def ts(model):
    return lambda: make_pipeline(TangentSpace(metric="riemann"), model)


MODELS = {
    "logistic_regression": ts_lr,
    "random_forest_unlimited": ts(RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=1)),
    "random_forest_leaf20": ts(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, max_features="sqrt", random_state=SEED, n_jobs=1)),
    "gradient_boosting_default": ts(HistGradientBoostingClassifier(random_state=SEED)),
    "gradient_boosting_regularised": ts(HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=40,
        l2_regularization=1.0, random_state=SEED)),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default="data/cache/ecf534a908883900")
    ap.add_argument("--out", default="experiments/tree_models")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(Path(args.cache) / "epochs.npz")
    X, y, groups = z["X"], z["y"], z["groups"]
    covs = recenter(Covariances("oas").fit_transform(
        resample(bandpass(X, 500.0, (8, 30)), 500.0, 250.0)), groups)
    subjects = np.unique(groups)

    def fold(name, s):
        tr, te = groups != s, groups == s
        model = MODELS[name]().fit(covs[tr], y[tr])
        return (name, s, balanced_accuracy_score(y[tr], model.predict(covs[tr])),
                balanced_accuracy_score(y[te], model.predict(covs[te])))

    rows = Parallel(n_jobs=args.jobs)(
        delayed(fold)(n, s) for n in MODELS for s in subjects)
    df = pd.DataFrame(rows, columns=["model", "subject", "train_bacc", "test_bacc"])
    df.to_csv(out / "per_patient.csv", index=False)

    wide = df.pivot(index="subject", columns="model", values="test_bacc")
    summary = {}
    for name in MODELS:
        s = summarize(wide[name])
        s["mean_train_bacc"] = round(float(df[df.model == name].train_bacc.mean()), 4)
        if name != "logistic_regression":
            d = wide[name] - wide["logistic_regression"]
            s["vs_logistic_mean_diff"] = round(float(d.mean()), 4)
            s["vs_logistic_wilcoxon_p"] = float(wilcoxon(d, zero_method="zsplit").pvalue)
        summary[name] = s
        print(f"{name:32s} train {s['mean_train_bacc']:.3f}  test {s['mean']:.3f} "
              f"ci {s['ci95']}  >=0.65: {s['n_patients_ge_0.65']}")
    summary["runtime_seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
