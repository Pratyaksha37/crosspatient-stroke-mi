from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save(fig, directory: Path, name: str, caption: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    (directory / f"{name}.txt").write_text(caption + "\n")
    plt.close(fig)


def generate_figures(
    directory: Path,
    patient_performance: pd.DataFrame,
    distribution_trials: pd.DataFrame,
    feature_stability: pd.DataFrame,
    permutation: pd.DataFrame,
    observed: float,
    bootstrap: pd.DataFrame,
    patient_adaptation: pd.DataFrame,
    efficiency: pd.DataFrame,
    reliability: pd.DataFrame,
    selective: pd.DataFrame,
    affected: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="talk")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(patient_performance.balanced_accuracy, bins=12, ax=ax, color="#3b82f6")
    ax.axvline(0.5, color="black", linestyle="--", label="chance reference")
    ax.set(
        xlabel="Patient balanced accuracy",
        ylabel="Patients",
        title="Phase 2 zero-shot distribution",
    )
    ax.legend()
    _save(
        fig,
        directory,
        "zero_shot_distribution",
        "Distribution across held-out patients; dashed line is the 0.5 reference.",
    )

    heat = patient_performance.set_index("subject")[["balanced_accuracy"]].T
    fig, ax = plt.subplots(figsize=(16, 2.7))
    sns.heatmap(heat, vmin=0.25, vmax=0.75, center=0.5, cmap="vlag", annot=True, fmt=".2f", ax=ax)
    ax.set(xlabel="Held-out patient", ylabel="", title="Patient-wise zero-shot balanced accuracy")
    _save(
        fig,
        directory,
        "patient_accuracy_heatmap",
        "Each cell is measured on one held-out patient's 40 trials.",
    )

    sample = distribution_trials.sample(min(1880, len(distribution_trials)), random_state=0)
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(sample.pca1, sample.pca2, c=sample.subject, cmap="turbo", s=12, alpha=0.65)
    fig.colorbar(scatter, ax=ax, label="Patient ID")
    ax.set(
        xlabel="PCA 1", ylabel="PCA 2", title="Descriptive between-patient band-power variability"
    )
    _save(
        fig,
        directory,
        "between_patient_variability",
        "PCA is descriptive and was not used for predictive evaluation.",
    )

    stable = feature_stability.loc[
        feature_stability.metric.isin(["jaccard", "mean_absolute_component_correlation"])
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=stable, x="analysis", y="value", ax=ax)
    ax.tick_params(axis="x", rotation=15)
    ax.set(
        xlabel="Analysis",
        ylabel="Fold-pair stability",
        title="Feature stability across outer folds",
    )
    _save(
        fig,
        directory,
        "feature_stability",
        "Fold-pair coordinate/pattern similarity; CSP indices are not electrodes.",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(permutation.mean_patient_balanced_accuracy, bins=30, ax=ax, color="#94a3b8")
    ax.axvline(observed, color="#dc2626", linewidth=2, label=f"observed {observed:.3f}")
    ax.set(
        xlabel="Mean patient balanced accuracy",
        ylabel="Permutations",
        title="Training-label permutation null",
    )
    ax.legend()
    _save(
        fig,
        directory,
        "permutation_null",
        "Training labels were permuted within source patients; target labels stayed untouched.",
    )

    means = bootstrap.loc[bootstrap.statistic == "mean"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(means))
    ax.errorbar(
        x,
        means.estimate,
        yerr=[means.estimate - means.ci95_low, means.ci95_high - means.estimate],
        fmt="o",
        capsize=6,
    )
    ax.axhline(0.5, color="black", linestyle="--")
    ax.set_xticks(x, means.condition, rotation=15)
    ax.set(ylabel="Mean patient balanced accuracy", title="Patient-bootstrap 95% intervals")
    _save(
        fig, directory, "bootstrap_intervals", "Percentile intervals from patient-level resampling."
    )

    compare = patient_adaptation.loc[
        patient_adaptation.strategy.isin(["source_only", "target_weighted"])
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=compare, x="calibration_trials", y="balanced_accuracy", hue="strategy", ax=ax)
    ax.set(
        xlabel="Calibration trials",
        ylabel="Balanced accuracy",
        title="Matched zero-shot versus adaptation",
    )
    _save(
        fig,
        directory,
        "zero_shot_vs_adapted",
        "Each adapted score is averaged over reproducible calibration repetitions.",
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(
        data=efficiency,
        x="calibration_trials",
        y="mean_balanced_accuracy",
        hue="strategy",
        marker="o",
        ax=ax,
    )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="chance reference")
    ax.set_ylim(0.45, 0.55)
    ax.set(
        xlabel="Calibration trials",
        ylabel="Mean patient balanced accuracy",
        title="Calibration sample efficiency",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    _save(
        fig,
        directory,
        "calibration_efficiency",
        "Mean over patients; calibration trials are excluded from evaluation.",
    )

    gain = patient_adaptation.loc[patient_adaptation.strategy == "target_weighted"]
    pivot = gain.pivot(index="subject", columns="calibration_trials", values="adaptation_gain")
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(pivot, center=0, cmap="vlag", annot=False, ax=ax)
    ax.set(xlabel="Calibration trials", ylabel="Patient", title="Patient-wise adaptation gain")
    _save(
        fig,
        directory,
        "patient_adaptation_gain",
        "Gain is adapted minus source-only balanced accuracy on identical test trials.",
    )

    counts = efficiency.loc[efficiency.strategy == "target_weighted"].melt(
        id_vars="calibration_trials",
        value_vars=["improved", "worsened", "unchanged"],
        var_name="outcome",
        value_name="patient_count",
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=counts, x="calibration_trials", y="patient_count", hue="outcome", ax=ax)
    ax.set(xlabel="Calibration trials", ylabel="Patients", title="Patients helped and harmed")
    _save(
        fig,
        directory,
        "helped_vs_harmed",
        "Counts use repetition-averaged patient gain; no worsened patients are hidden.",
    )

    aggregate = (
        reliability.groupby(["method", "bin"], as_index=False)
        .agg(
            mean_probability=("mean_probability", "mean"),
            observed_frequency=("observed_frequency", "mean"),
        )
        .dropna()
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    for method, group in aggregate.groupby("method"):
        ax.plot(group.mean_probability, group.observed_frequency, marker="o", label=method)
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed right-hand frequency",
        title="Reliability diagram",
    )
    ax.legend()
    _save(
        fig,
        directory,
        "reliability_diagram",
        "Probability calibrators were trained only on source-patient grouped out-of-fold predictions.",
    )

    curve = selective.groupby("coverage", as_index=False).selective_risk.mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve.coverage, curve.selective_risk, marker="o")
    ax.set(xlabel="Coverage", ylabel="Selective risk (1 − accuracy)", title="Risk–coverage curve")
    _save(
        fig,
        directory,
        "selective_risk_coverage",
        "Lower coverage retains higher-confidence trials; no threshold is claimed clinically safe.",
    )

    affected_mean = affected.groupby(
        ["condition", "calibration_trials", "hand_status"], as_index=False
    ).recall.mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=affected_mean, x="calibration_trials", y="recall", hue="hand_status", ax=ax)
    ax.set(
        xlabel="Calibration trials",
        ylabel="Recall",
        title="Affected versus unaffected hand imagery",
    )
    _save(
        fig,
        directory,
        "affected_unaffected",
        "Affected side comes from official paralysis metadata; repeated trials remain patient-dependent.",
    )
