"""Figures for the final report, drawn only from saved result files (no model fitting).

Usage:
    python -m src.visualization.report_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
OUT = EXP / "report" / "figures"

HEALTHY = "#257de0"  # categorical slot 1
STROKE = "#f47230"  # categorical slot 2
NEUTRAL = "#8c8c8c"
CHANCE_FILL = "#ececec"
TEXT = "#1f1f1f"
TEXT_2 = "#5c5c5c"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "axes.titleweight": "bold", "axes.titlesize": 11,
})


def chance_band(n_trials: int) -> tuple[float, float]:
    """Central 95% range of a coin-flip classifier's accuracy on n_trials balanced trials."""
    return binom.ppf(0.025, n_trials, 0.5) / n_trials, binom.ppf(0.975, n_trials, 0.5) / n_trials


def _strip(ax, x, values, color, rng):
    jitter = rng.uniform(-0.17, 0.17, len(values))
    ax.scatter(x + jitter, values, s=26, color=color, edgecolor="white", linewidth=0.8, zorder=3)
    ax.hlines(np.mean(values), x - 0.3, x + 0.3, color=TEXT, linewidth=2, zorder=4)
    ax.text(x + 0.33, np.mean(values), f"mean {np.mean(values):.3f}", va="center",
            fontsize=9, color=TEXT)


def fig_healthy_vs_stroke(stroke, healthy):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    lo, hi = chance_band(40)
    ax.axhspan(lo, hi, color=CHANCE_FILL, zorder=0)
    ax.axhline(0.5, color=NEUTRAL, linewidth=1, linestyle="--", zorder=1)
    ax.text(-0.55, 0.31, "grey band: range a coin flip reaches (95%, 40 trials)",
            fontsize=8, color=TEXT_2, ha="left", va="bottom")
    cols = [("loso_csp_lda_recentred", "CSP + LDA"), ("loso_ts_lr_recentred", "Riemannian + LR")]
    ticks, labels = [], []
    for i, (col, name) in enumerate(cols):
        _strip(ax, i * 2, healthy[col].to_numpy(), HEALTHY, rng)
        _strip(ax, i * 2 + 1, stroke[col].to_numpy(), STROKE, rng)
        ticks += [i * 2, i * 2 + 1]
        labels += [f"Healthy\n{name}", f"Stroke\n{name}"]
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.6, 4.1)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Balanced accuracy on an unseen person")
    ax.set_title("Same code, two datasets: the pipeline finds a signal in healthy people only")
    fig.savefig(OUT / "01_healthy_vs_stroke.png")
    plt.close(fig)


def fig_brain_pattern(stroke, healthy):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, df, color, name in [(axes[0], healthy, HEALTHY, "Healthy"),
                                (axes[1], stroke, STROKE, "Stroke")]:
        eff = np.sort(df["mu_lat_right_minus_left"].to_numpy())
        expected = eff < 0
        ax.bar(np.arange(len(eff)), eff, width=0.8,
               color=[color if e else "#d0d0d0" for e in expected])
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.set_title(f"{name}: {expected.sum()} of {len(eff)} expected", fontsize=10)
        ax.set_xlabel("People, sorted by effect")
        ax.set_xticks([])
    axes[0].set_ylabel("C3 − C4 mu power change\n(right minus left imagery)")
    fig.text(0.5, -0.03, "Coloured = expected direction (below 0); grey = opposite direction.",
             ha="center", fontsize=8, color=TEXT_2)
    fig.suptitle("Textbook motor-imagery signature over the motor cortex", fontweight="bold")
    fig.savefig(OUT / "02_brain_pattern.png")
    plt.close(fig)


def fig_everything_tried(stroke, trees, mirroring, phase_methods):
    rows = [(f"Method comparison: {n.replace('_', ' ')}", v, "grid") for n, v in
            phase_methods.items()]
    named = {
        "loso_csp_lda_raw": "CSP + LDA",
        "loso_csp_lda_recentred": "CSP + LDA, re-centred",
        "loso_bp_lr_raw": "C3/C4 band power + LR",
        "loso_bp_lr_patient_z": "C3/C4 band power + LR, per-patient z",
        "loso_ts_lr_raw": "Riemannian + LR",
        "loso_ts_lr_recentred": "Riemannian + LR, re-centred",
    }
    rows += [(n, stroke[c].mean(), "check") for c, n in named.items()]
    rows.append(("Riemannian + LR, re-centred, lesion-mirrored",
                 mirroring["all_channels_lesion_mirrored"].mean(), "check"))
    for m, n in [("random_forest_unlimited", "Random Forest (unlimited)"),
                 ("random_forest_leaf20", "Random Forest (min 20 per leaf)"),
                 ("gradient_boosting_default", "Gradient boosting"),
                 ("gradient_boosting_regularised", "Gradient boosting (regularised)")]:
        rows.append((n + ", re-centred", trees.loc[trees.model == m, "test_bacc"].mean(), "check"))
    df = pd.DataFrame(rows, columns=["name", "mean", "kind"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    colors = [NEUTRAL if k == "grid" else STROKE for k in df.kind]
    ax.barh(df.name, df["mean"] - 0.45, left=0.45, height=0.7, color=colors)
    ax.axvline(0.5, color=TEXT, linewidth=1, linestyle="--")
    ax.text(0.5, len(df) - 0.2, " chance", fontsize=8, color=TEXT_2, va="bottom")
    for y, v in enumerate(df["mean"]):
        ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0.45, 0.6)
    ax.set_xlabel("Mean balanced accuracy across 47 unseen stroke patients")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title("Everything tried on the stroke data stays within 0.05 of chance")
    ax.text(0.597, 0.5, "grey = original 17-method comparison\norange = follow-up checks",
            fontsize=8, color=TEXT_2, ha="right", va="bottom")
    fig.savefig(OUT / "03_everything_tried.png")
    plt.close(fig)


def fig_overfitting(trees):
    order = ["logistic_regression", "random_forest_unlimited", "random_forest_leaf20",
             "gradient_boosting_default", "gradient_boosting_regularised"]
    names = ["Logistic\nregression", "Random Forest\n(unlimited)", "Random Forest\n(leaf ≥ 20)",
             "Gradient\nboosting", "Gradient boosting\n(regularised)"]
    g = trees.groupby("model")[["train_bacc", "test_bacc"]].mean().loc[order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - 0.19, g.train_bacc, 0.36, color="#84b9f3", label="Training patients")
    ax.bar(x + 0.19, g.test_bacc, 0.36, color=STROKE, label="Unseen patient")
    for i, (tr, te) in enumerate(zip(g.train_bacc, g.test_bacc)):
        ax.text(i - 0.19, tr + 0.01, f"{tr:.2f}", ha="center", fontsize=8, color=TEXT)
        ax.text(i + 0.19, te + 0.01, f"{te:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.axhline(0.5, color=NEUTRAL, linewidth=1, linestyle="--")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Balanced accuracy")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Tree models memorise the training patients and generalise worse")
    fig.savefig(OUT / "04_overfitting.png")
    plt.close(fig)


def fig_signal_origin(origin):
    origin = origin.copy()
    ci = origin.ci95.apply(json.loads)
    origin["lo"], origin["hi"] = ci.str[0], ci.str[1]
    order = ["motor", "frontal_eye", "posterior_visual", "all"]
    labels = ["Motor strip", "Frontal / eye", "Posterior / visual", "All 29"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for j, (band, color, name) in enumerate([("mu_beta_8_30", STROKE, "8–30 Hz (motor rhythms)"),
                                             ("delta_theta_1_8", NEUTRAL, "1–8 Hz (slow / eye)")]):
        d = origin[origin.band == band].set_index("channels").loc[order]
        x = np.arange(len(order)) + (j - 0.5) * 0.36
        ax.bar(x, d["mean"] - 0.45, 0.34, bottom=0.45, color=color, label=name)
        ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="none",
                    ecolor=TEXT, elinewidth=1, capsize=2)
    ax.axhline(0.5, color=TEXT, linewidth=1, linestyle="--")
    ax.set_xticks(np.arange(len(order)), labels)
    ax.set_ylim(0.45, 0.6)
    ax.set_ylabel("Mean balanced accuracy (95% CI)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("The small stroke signal is strongest over the motor strip")
    fig.savefig(OUT / "05_signal_origin.png")
    plt.close(fig)


def fig_within_patient(stroke, healthy):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, df, color, name in [(axes[0], healthy, HEALTHY, "Healthy"),
                                (axes[1], stroke, STROKE, "Stroke")]:
        d = df.assign(margin=df.perm_cv_score - df.null_95).sort_values("margin")
        sig = (d.perm_p < 0.05).to_numpy()
        ax.bar(np.arange(len(d)), d.margin, width=0.8,
               color=[color if s_ else "#d0d0d0" for s_ in sig])
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        ax.set_title(f"{name}: {sig.sum()} of {len(d)} beat chance", fontsize=10)
        ax.set_xlabel("People, sorted")
        ax.set_xticks([])
    axes[0].set_ylabel("Accuracy minus the level\n95% of shuffled-label runs reach")
    fig.suptitle("Trained and tested on each person's own trials", fontweight="bold")
    fig.text(0.5, -0.03, "Coloured = beats that person's own shuffled-label test (p < 0.05); "
             "about 5% of people would by luck alone.", ha="center", fontsize=8, color=TEXT_2)
    fig.savefig(OUT / "06_within_patient.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stroke = pd.read_csv(EXP / "signal_checks" / "per_patient.csv")
    healthy = pd.read_csv(EXP / "healthy_control" / "per_subject.csv")
    trees = pd.read_csv(EXP / "tree_models" / "per_patient.csv")
    mirroring = pd.read_csv(EXP / "lesion_mirroring" / "per_patient.csv")
    origin = pd.read_csv(EXP / "signal_checks" / "signal_origin.csv")
    pl = pd.read_csv(EXP / "method_comparison" / "patient_level_results.csv")
    phase_methods = pl.groupby("name").balanced_accuracy.mean().to_dict()

    fig_healthy_vs_stroke(stroke, healthy)
    fig_brain_pattern(stroke, healthy)
    fig_everything_tried(stroke, trees, mirroring, phase_methods)
    fig_overfitting(trees)
    fig_signal_origin(origin)
    fig_within_patient(stroke, healthy)
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
