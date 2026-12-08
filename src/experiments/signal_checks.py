"""Honest sanity checks on the Liu2024 cached epochs.

Questions this script answers, in order:

1. Is there a usable left/right signal *within* each patient at all?
   (If not, cross-patient failure says nothing about cross-patient transfer.)
2. Is the textbook physiology visible? Right-hand imagery should lower mu/beta
   power over the left motor cortex (C3) relative to the right (C4), and vice versa.
3. Does unsupervised per-patient alignment (Riemannian re-centering) rescue
   cross-patient decoding?
4. Does a deliberately simple, interpretable model (C3/C4 band power + logistic
   regression) do any better or worse than the complex ones?

All fitted steps sit inside CV folds. Per-patient re-centering uses only unlabeled
trials of that patient (transductive, label-free) and is reported separately.

Usage:
    python -m src.experiments.signal_checks --cache data/cache/ecf534a908883900 --jobs 8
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
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from scipy.stats import binomtest, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    permutation_test_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing.filtering import bandpass, resample

CHANNELS = ['FP1', 'FP2', 'Fz', 'F3', 'F4', 'F7', 'F8', 'FCz', 'FC3', 'FC4', 'FT7', 'FT8',
            'Cz', 'C3', 'C4', 'T3', 'T4', 'CP3', 'CP4', 'TP7', 'TP8', 'Pz', 'P3', 'P4',
            'T5', 'T6', 'Oz', 'O1', 'O2']
MOTOR = ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4']
SEED = 0


def ts_lr():
    return make_pipeline(TangentSpace(metric="riemann"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


def csp_lda():
    return make_pipeline(CSP(nfilter=6, log=True),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def bp_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def recenter(covs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Whiten each patient's covariances by that patient's own Riemannian mean (label-free)."""
    out = np.empty_like(covs)
    for g in np.unique(groups):
        m = groups == g
        w = invsqrtm(mean_riemann(covs[m]))
        out[m] = w @ covs[m] @ w
    return out


def zscore_by_patient(F: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.empty_like(F)
    for g in np.unique(groups):
        m = groups == g
        out[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-12)
    return out


def within_patient(name, make, feats, y, groups, jobs):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)

    def one(s):
        m = groups == s
        sc = cross_val_score(make(), feats[m], y[m], cv=cv, scoring="balanced_accuracy")
        return s, sc.mean()

    res = Parallel(n_jobs=jobs)(delayed(one)(s) for s in np.unique(groups))
    return pd.DataFrame(res, columns=["subject", name])


def within_patient_permutation(make, feats, y, groups, jobs, n_perm=200):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def one(s):
        m = groups == s
        score, perm, p = permutation_test_score(
            make(), feats[m], y[m], cv=cv, n_permutations=n_perm,
            scoring="balanced_accuracy", random_state=SEED)
        return s, score, perm.mean(), np.percentile(perm, 95), p

    res = Parallel(n_jobs=jobs)(delayed(one)(s) for s in np.unique(groups))
    return pd.DataFrame(res, columns=["subject", "score", "null_mean", "null_95", "p"])


def chronological(make, feats, y, groups):
    """Train on first 20 trials, test on last 20 (no shuffling)."""
    rows = []
    for s in np.unique(groups):
        idx = np.where(groups == s)[0]
        tr, te = idx[:20], idx[20:]
        model = make().fit(feats[tr], y[tr])
        rows.append((s, balanced_accuracy_score(y[te], model.predict(feats[te]))))
    return pd.DataFrame(rows, columns=["subject", "chrono_first_to_second_half"])


def loso(name, make, feats, y, groups, jobs):
    def one(s):
        tr, te = groups != s, groups == s
        model = make().fit(feats[tr], y[tr])
        return s, balanced_accuracy_score(y[te], model.predict(feats[te]))

    res = Parallel(n_jobs=jobs)(delayed(one)(s) for s in np.unique(groups))
    return pd.DataFrame(res, columns=["subject", name])


def loso_group_permutation(make, feats, y, groups, jobs, n_perm=100):
    """Null for mean LOSO balanced accuracy: shuffle labels within every patient."""
    rng = np.random.default_rng(SEED)
    subs = np.unique(groups)

    def mean_bacc(labels):
        accs = []
        for s in subs:
            tr, te = groups != s, groups == s
            model = make().fit(feats[tr], labels[tr])
            accs.append(balanced_accuracy_score(labels[te], model.predict(feats[te])))
        return float(np.mean(accs))

    perms = []
    for _ in range(n_perm):
        yp = y.copy()
        for s in subs:
            m = np.where(groups == s)[0]
            yp[m] = rng.permutation(yp[m])
        perms.append(yp)
    return np.array(Parallel(n_jobs=jobs)(delayed(mean_bacc)(p) for p in perms))


def summarize(series: pd.Series) -> dict:
    a = series.to_numpy()
    rng = np.random.default_rng(SEED)
    boots = rng.choice(a, size=(10000, a.size)).mean(1)
    stat = wilcoxon(a - 0.5, alternative="greater")
    return {
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "sd": round(float(a.std(ddof=1)), 4),
        "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                 round(float(np.percentile(boots, 97.5)), 4)],
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "wilcoxon_vs_0.5_p_one_sided": float(stat.pvalue),
        "n_patients_ge_0.65": int((a >= 0.65).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default="data/cache/ecf534a908883900")
    ap.add_argument("--out", default="experiments/signal_checks")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-group-perm", type=int, default=100)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(Path(args.cache) / "epochs.npz")
    X, y, groups = z["X"], z["y"], z["groups"]
    sf = 500.0
    print(f"loaded {X.shape}, classes {np.bincount(y)}, {len(np.unique(groups))} patients")

    def prep(band):
        return resample(bandpass(X, sf, band), sf, 250.0)

    X830 = prep((8, 30))
    covs = Covariances("oas").fit_transform(X830)
    covs_rc = recenter(covs, groups)

    mot = [CHANNELS.index(c) for c in MOTOR]
    Xmu, Xbeta = prep((8, 13)), prep((13, 30))
    bp = np.concatenate([np.log(Xmu[:, mot].var(-1)), np.log(Xbeta[:, mot].var(-1))], axis=1)
    bp_z = zscore_by_patient(bp, groups)
    print(f"features ready in {time.time() - t0:.0f}s")

    # --- 1. Physiology: C3-C4 lateralisation per patient -------------------
    c3, c4 = CHANNELS.index("C3"), CHANNELS.index("C4")
    lat = np.log(Xmu[:, c3].var(-1)) - np.log(Xmu[:, c4].var(-1))
    phys = []
    for s in np.unique(groups):
        m = groups == s
        # expected: right imagery (y=1) -> lower C3 power -> lower lat
        phys.append((s, lat[m & (y == 1)].mean() - lat[m & (y == 0)].mean()))
    phys = pd.DataFrame(phys, columns=["subject", "mu_lat_right_minus_left"])
    n_expected = int((phys.mu_lat_right_minus_left < 0).sum())
    physiology = {
        "patients_with_expected_sign": n_expected,
        "n": len(phys),
        "sign_binomial_p_one_sided": float(binomtest(n_expected, len(phys), 0.5,
                                                     alternative="greater").pvalue),
        "wilcoxon_p_one_sided_less": float(
            wilcoxon(phys.mu_lat_right_minus_left, alternative="less").pvalue),
    }
    print("physiology:", physiology)

    # --- 2. Within-patient ---------------------------------------------------
    w = within_patient("within_ts_lr", ts_lr, covs, y, groups, args.jobs)
    for name, make, F in [("within_csp_lda", csp_lda, covs), ("within_bp_lr", bp_lr, bp)]:
        w = w.merge(within_patient(name, make, F, y, groups, args.jobs), on="subject")
    w = w.merge(chronological(ts_lr, covs, y, groups), on="subject")
    perm = within_patient_permutation(ts_lr, covs, y, groups, args.jobs, args.n_perm)
    w = w.merge(perm.rename(columns={"score": "perm_cv_score", "p": "perm_p"}), on="subject")
    print(f"within-patient done in {time.time() - t0:.0f}s")

    # --- 3. Cross-patient LOSO ---------------------------------------------
    cross = loso("loso_ts_lr_raw", ts_lr, covs, y, groups, args.jobs)
    for name, make, F in [
        ("loso_ts_lr_recentred", ts_lr, covs_rc),
        ("loso_csp_lda_raw", csp_lda, covs),
        ("loso_csp_lda_recentred", csp_lda, covs_rc),
        ("loso_bp_lr_raw", bp_lr, bp),
        ("loso_bp_lr_patient_z", bp_lr, bp_z),
    ]:
        cross = cross.merge(loso(name, make, F, y, groups, args.jobs), on="subject")
    print(f"LOSO done in {time.time() - t0:.0f}s")

    best = cross.drop(columns="subject").mean().idxmax()
    best_feats = {"loso_ts_lr_raw": (ts_lr, covs), "loso_ts_lr_recentred": (ts_lr, covs_rc),
                  "loso_csp_lda_raw": (csp_lda, covs), "loso_csp_lda_recentred": (csp_lda, covs_rc),
                  "loso_bp_lr_raw": (bp_lr, bp), "loso_bp_lr_patient_z": (bp_lr, bp_z)}[best]
    null = loso_group_permutation(*best_feats, y, groups, args.jobs, args.n_group_perm)
    observed = float(cross[best].mean())
    group_perm = {
        "method": best,
        "note": "method picked as best LOSO mean, so this p-value is optimistic",
        "observed_mean_bacc": observed,
        "null_mean": float(null.mean()),
        "null_95th": float(np.percentile(null, 95)),
        "p": float((1 + (null >= observed).sum()) / (1 + null.size)),
        "n_perm": int(null.size),
    }
    print("group permutation:", group_perm)

    # --- 4. Where does the cross-patient signal come from? -------------------
    # Imagery was video-guided, so frontal (eye) or occipital (visual) channels
    # could carry class information that is not motor imagery.
    subsets = {
        "motor": MOTOR + ["Cz", "FCz"],
        "frontal_eye": ["FP1", "FP2", "F7", "F8", "F3", "F4", "Fz"],
        "posterior_visual": ["O1", "O2", "Oz", "P3", "P4", "Pz", "T5", "T6"],
        "all": CHANNELS,
    }
    bands = {"delta_theta_1_8": (1, 8), "mu_beta_8_30": (8, 30)}
    origin = []
    for bname, band in bands.items():
        Xb = X830 if band == (8, 30) else prep(band)
        for sname, chans in subsets.items():
            idx = [CHANNELS.index(c) for c in chans]
            cv_ = recenter(Covariances("oas").fit_transform(Xb[:, idx]), groups)
            r = loso("bacc", ts_lr, cv_, y, groups, args.jobs)
            origin.append({"band": bname, "channels": sname, "n_channels": len(idx),
                           **summarize(r["bacc"])})
    origin = pd.DataFrame(origin)
    origin.to_csv(out / "signal_origin.csv", index=False)
    print(origin[["band", "channels", "mean", "ci95", "wilcoxon_vs_0.5_p_one_sided"]])

    table = w.merge(cross, on="subject").merge(phys, on="subject")
    table.to_csv(out / "per_patient.csv", index=False)
    cols = [c for c in table.columns if c.startswith(("within_", "loso_", "chrono"))]
    summary = {
        "data": {"trials": int(len(y)), "patients": int(len(np.unique(groups))),
                 "trials_per_patient": 40, "label_order": "strictly alternating L/R",
                 "single_patient_chance_upper_95": "about 0.65 (binomial, 40 trials)"},
        "physiology_mu_lateralisation": physiology,
        "within_patient_permutation": {
            "patients_p_lt_0.05": int((perm.p < 0.05).sum()),
            "expected_by_chance": round(0.05 * len(perm), 2),
            "binomial_p_of_that_count": float(binomtest(int((perm.p < 0.05).sum()), len(perm),
                                                        0.05, alternative="greater").pvalue),
            "mean_null": round(float(perm.null_mean.mean()), 4),
        },
        "methods": {c: summarize(table[c]) for c in cols},
        "loso_group_permutation": group_perm,
        "runtime_seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
