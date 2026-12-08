"""Lesion-side mirroring: does aligning the affected hemisphere help cross-patient decoding?

Hypothesis: strokes on different sides scramble the expected C3/C4 pattern, so
pooling patients cancels the signal out. For patients paralysed on the LEFT (right-hemisphere
lesion), swap homologous left/right electrodes and relabel trials as affected vs unaffected
hand. Afterwards every patient is in a frame where the affected hand is the RIGHT hand and the
(contralateral) lesioned hemisphere is the LEFT one. Balanced accuracy on affected/unaffected
equals balanced accuracy on left/right, because per patient the relabelling is a bijection.

Control: the same mirroring with randomly assigned sides (same number of patients
mirrored) shows how much any gain comes from the real side information.

Usage:
    python -m src.experiments.lesion_mirroring --jobs 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

from src.experiments.signal_checks import (
    CHANNELS,
    MOTOR,
    SEED,
    loso,
    loso_group_permutation,
    recenter,
    summarize,
    ts_lr,
)
from src.preprocessing.filtering import bandpass, resample

PAIRS = [("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("FC3", "FC4"), ("FT7", "FT8"),
         ("C3", "C4"), ("T3", "T4"), ("CP3", "CP4"), ("TP7", "TP8"), ("P3", "P4"),
         ("T5", "T6"), ("O1", "O2")]


def mirror_index(channels: list[str]) -> np.ndarray:
    swap = {a: b for a, b in PAIRS} | {b: a for a, b in PAIRS}
    return np.array([channels.index(swap.get(c, c)) for c in channels])


def mirror(covs, y, groups, mirrored_subjects, channels):
    """Swap homologous channels and flip labels for the listed subjects."""
    perm = mirror_index(channels)
    covs, y = covs.copy(), y.copy()
    m = np.isin(groups, list(mirrored_subjects))
    covs[m] = covs[m][:, perm][:, :, perm]
    y[m] = 1 - y[m]
    return covs, y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default="data/cache/ecf534a908883900")
    ap.add_argument("--participants", default="experiments/report/supporting/participants.tsv")
    ap.add_argument("--out", default="experiments/lesion_mirroring")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--n-group-perm", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(Path(args.cache) / "epochs.npz")
    X, y, groups = z["X"], z["y"], z["groups"]
    subjects = np.unique(groups)
    meta = pd.read_csv(args.participants, sep="\t")
    meta["subject"] = meta.Participant_ID.str.replace("sub-", "").astype(int)
    side = meta.set_index("subject").ParalysisSide.str.lower().reindex(subjects)
    if side.isna().any() or not side.isin(["left", "right"]).all():
        raise ValueError(f"Missing/invalid paralysis side: {side[side.isna()].index.tolist()}")
    left_paralysed = set(side[side == "left"].index)
    print(f"{len(left_paralysed)} left-paralysed (mirrored), "
          f"{len(subjects) - len(left_paralysed)} right-paralysed")

    sf = 500.0
    X830 = resample(bandpass(X, sf, (8, 30)), sf, 250.0)
    Xmu = resample(bandpass(X, sf, (8, 13)), sf, 250.0)
    motor_names = MOTOR + ["Cz", "FCz"]
    motor_idx = [CHANNELS.index(c) for c in motor_names]
    covs_all = Covariances("oas").fit_transform(X830)
    covs_mot = covs_all[:, motor_idx][:, :, motor_idx]

    # --- Physiology split by paralysis side ---------------------------------
    c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    lat = np.log(Xmu[:, c3].var(-1)) - np.log(Xmu[:, c4].var(-1))
    rows = []
    for s in subjects:
        m = groups == s
        rows.append((s, side[s], lat[m & (y == 1)].mean() - lat[m & (y == 0)].mean()))
    phys = pd.DataFrame(rows, columns=["subject", "paralysis", "mu_lat_right_minus_left"])
    by_side = {}
    for sd, g in phys.groupby("paralysis"):
        k = int((g.mu_lat_right_minus_left < 0).sum())
        by_side[sd] = {"n": len(g), "expected_sign": k,
                       "median_effect": round(float(g.mu_lat_right_minus_left.median()), 4),
                       "sign_p_two_sided": float(binomtest(k, len(g), 0.5).pvalue)}
    by_side["left_vs_right_mannwhitney_p"] = float(mannwhitneyu(
        phys.loc[phys.paralysis == "left", "mu_lat_right_minus_left"],
        phys.loc[phys.paralysis == "right", "mu_lat_right_minus_left"]).pvalue)
    # In the mirrored frame: affected-minus-unaffected lateralisation
    phys["mirrored_effect"] = np.where(phys.paralysis == "left",
                                       -phys.mu_lat_right_minus_left,
                                       phys.mu_lat_right_minus_left)
    k = int((phys.mirrored_effect < 0).sum())
    by_side["mirrored_frame_same_sign_as_right_paralysed_textbook"] = {
        "count_negative": k, "n": len(phys),
        "wilcoxon_two_sided_p": float(wilcoxon(phys.mirrored_effect).pvalue)}
    print("physiology by side:", json.dumps(by_side, indent=1))

    # --- Cross-patient LOSO: original vs mirrored ----------------------------
    results, per_patient = {}, pd.DataFrame({"subject": subjects})
    configs = {"all_channels": (covs_all, CHANNELS), "motor_channels": (covs_mot, motor_names)}
    for cname, (covs, chans) in configs.items():
        for label, mirrored in [("original", set()), ("lesion_mirrored", left_paralysed)]:
            c, yy = mirror(covs, y, groups, mirrored, chans)
            c = recenter(c, groups)
            col = f"{cname}_{label}"
            r = loso(col, ts_lr, c, yy, groups, args.jobs)
            per_patient = per_patient.merge(r, on="subject")
            results[col] = summarize(r[col])
            print(col, results[col]["mean"], results[col]["ci95"])

        # Random-side control: same number of mirrored patients, random identity
        rng = np.random.default_rng(SEED)
        rand_means = []
        for _ in range(args.n_random):
            fake = set(rng.choice(subjects, size=len(left_paralysed), replace=False))
            c, yy = mirror(covs, y, groups, fake, chans)
            r = loso("b", ts_lr, recenter(c, groups), yy, groups, args.jobs)
            rand_means.append(r.b.mean())
        rand_means = np.array(rand_means)
        real = results[f"{cname}_lesion_mirrored"]["mean"]
        results[f"{cname}_random_side_control"] = {
            "n": int(rand_means.size),
            "mean": round(float(rand_means.mean()), 4),
            "p95": round(float(np.percentile(rand_means, 95)), 4),
            "max": round(float(rand_means.max()), 4),
            "p_real_vs_random": float((1 + (rand_means >= real).sum()) / (1 + rand_means.size)),
        }
        print(cname, "random-side control:", results[f"{cname}_random_side_control"])
        diff = per_patient[f"{cname}_lesion_mirrored"] - per_patient[f"{cname}_original"]
        results[f"{cname}_paired_mirrored_minus_original"] = {
            "mean_diff": round(float(diff.mean()), 4),
            "wilcoxon_two_sided_p": float(wilcoxon(diff, zero_method="zsplit").pvalue),
            "patients_better": int((diff > 0).sum()), "patients_worse": int((diff < 0).sum()),
        }
        print(time.time() - t0)

    # Group label-permutation null for the mirrored all-channel model
    c, yy = mirror(covs_all, y, groups, left_paralysed, CHANNELS)
    c = recenter(c, groups)
    null = loso_group_permutation(ts_lr, c, yy, groups, args.jobs, args.n_group_perm)
    obs = results["all_channels_lesion_mirrored"]["mean"]
    results["all_channels_lesion_mirrored_label_permutation"] = {
        "null_mean": round(float(null.mean()), 4),
        "null_95th": round(float(np.percentile(null, 95)), 4),
        "p": float((1 + (null >= obs).sum()) / (1 + null.size)), "n_perm": int(null.size)}

    per_patient = per_patient.merge(phys, on="subject")
    per_patient.to_csv(out / "per_patient.csv", index=False)
    summary = {"n_left_paralysed_mirrored": len(left_paralysed),
               "n_patients": int(len(subjects)),
               "physiology_by_paralysis_side": by_side, "loso": results,
               "runtime_seconds": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
