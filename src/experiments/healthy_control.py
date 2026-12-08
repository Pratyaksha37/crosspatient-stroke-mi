"""Positive control: run the stroke pipeline on healthy volunteers (PhysioNet EEGMMIDB).

If the same code finds a clear left/right signal in healthy people with a similar number of
trials (about 45 per person), the near-chance stroke results are not a pipeline bug.

To keep the comparison fair, it uses the same 29 electrode positions as Liu2024 (10-20 names
mapped to their 10-10 equivalents), the same 8-30 Hz band, the same covariance estimator and the
same models.

Usage:
    python -m src.experiments.healthy_control --subjects 50 --jobs 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from scipy.stats import binomtest, wilcoxon

from src.experiments.signal_checks import (
    CHANNELS,
    csp_lda,
    loso,
    loso_group_permutation,
    recenter,
    summarize,
    ts_lr,
    within_patient,
    within_patient_permutation,
)

# Liu2024 old 10-20 temporal/parietal names -> 10-10 names used by PhysioNet
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def load(n_subjects: int, band, data_dir: Path):
    os.environ["MNE_DATASETS_EEGBCI_PATH"] = str(data_dir)
    mne.set_config("MNE_DATASETS_EEGBCI_PATH", str(data_dir), set_env=True)
    from moabb.datasets import PhysionetMI
    from moabb.paradigms import LeftRightImagery

    dataset = PhysionetMI(imagined=True, executed=False)
    dataset.feet_runs = []  # only left/right hand runs 4, 8, 12 are needed (and downloaded)
    targets = [RENAME.get(c, c).upper() for c in CHANNELS]
    paradigm = LeftRightImagery(fmin=band[0], fmax=band[1])
    epochs, labels, meta = paradigm.get_data(dataset, subjects=list(range(1, n_subjects + 1)),
                                             return_epochs=True)
    names = [c.upper().strip(".") for c in epochs.ch_names]
    missing = [t for t in targets if t not in names]
    if missing:
        raise ValueError(f"Channels missing in PhysioNet data: {missing}")
    idx = [names.index(t) for t in targets]
    X = epochs.get_data(copy=True)[:, idx]
    y = (np.asarray(labels) == "right_hand").astype(int)
    groups = meta.subject.to_numpy().astype(int)
    return X, y, groups, epochs.info["sfreq"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, default=50)
    ap.add_argument("--data-dir", default="data/physionet")
    ap.add_argument("--out", default="experiments/healthy_control")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-group-perm", type=int, default=100)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data_dir = Path(args.data_dir).resolve()

    X, y, groups, sf = load(args.subjects, (8, 30), data_dir)
    Xmu, ymu, gmu, _ = load(args.subjects, (8, 13), data_dir)
    assert np.array_equal(y, ymu) and np.array_equal(groups, gmu)
    subjects = np.unique(groups)
    counts = pd.Series(groups).value_counts()
    print(f"{X.shape} at {sf} Hz, {len(subjects)} subjects, trials/subject "
          f"{counts.min()}-{counts.max()}, classes {np.bincount(y)}")

    covs = Covariances("oas").fit_transform(X)
    covs_rc = recenter(covs, groups)

    # Physiology: right imagery should lower C3 mu power relative to C4
    c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    lat = np.log(Xmu[:, c3].var(-1)) - np.log(Xmu[:, c4].var(-1))
    eff = np.array([lat[(groups == s) & (y == 1)].mean() - lat[(groups == s) & (y == 0)].mean()
                    for s in subjects])
    k = int((eff < 0).sum())
    physiology = {"expected_sign": k, "n": len(subjects),
                  "sign_binomial_p_one_sided": float(binomtest(k, len(subjects), 0.5,
                                                               alternative="greater").pvalue),
                  "wilcoxon_p_one_sided_less": float(wilcoxon(eff, alternative="less").pvalue)}
    print("physiology:", physiology)

    w = within_patient("within_ts_lr", ts_lr, covs, y, groups, args.jobs)
    w = w.merge(within_patient("within_csp_lda", csp_lda, covs, y, groups, args.jobs),
                on="subject")
    perm = within_patient_permutation(ts_lr, covs, y, groups, args.jobs, args.n_perm)
    w = w.merge(perm.rename(columns={"score": "perm_cv_score", "p": "perm_p"}), on="subject")

    cross = loso("loso_ts_lr_raw", ts_lr, covs, y, groups, args.jobs)
    for name, make, F in [("loso_ts_lr_recentred", ts_lr, covs_rc),
                          ("loso_csp_lda_raw", csp_lda, covs),
                          ("loso_csp_lda_recentred", csp_lda, covs_rc)]:
        cross = cross.merge(loso(name, make, F, y, groups, args.jobs), on="subject")
    null = loso_group_permutation(ts_lr, covs_rc, y, groups, args.jobs, args.n_group_perm)
    obs = float(cross.loso_ts_lr_recentred.mean())

    table = w.merge(cross, on="subject")
    table["mu_lat_right_minus_left"] = eff
    table.to_csv(out / "per_subject.csv", index=False)
    cols = [c for c in table.columns if c.startswith(("within_", "loso_"))]
    summary = {
        "dataset": "PhysioNet EEGMMIDB imagined left/right hand (MOABB PhysionetMI)",
        "subjects": [int(s) for s in subjects],
        "trials": int(len(y)), "trials_per_subject_range": [int(counts.min()),
                                                            int(counts.max())],
        "sfreq": sf, "channels": "Liu2024 29-channel montage (10-10 equivalents)",
        "physiology_mu_lateralisation": physiology,
        "within_permutation": {
            "subjects_p_lt_0.05": int((perm.p < 0.05).sum()),
            "expected_by_chance": round(0.05 * len(perm), 2),
            "binomial_p": float(binomtest(int((perm.p < 0.05).sum()), len(perm), 0.05,
                                          alternative="greater").pvalue)},
        "methods": {c: summarize(table[c]) for c in cols},
        "loso_recentred_label_permutation": {
            "observed": round(obs, 4), "null_mean": round(float(null.mean()), 4),
            "null_95th": round(float(np.percentile(null, 95)), 4),
            "p": float((1 + (null >= obs).sum()) / (1 + null.size)), "n_perm": int(null.size)},
        "runtime_seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
