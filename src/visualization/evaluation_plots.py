import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src.visualization.common import save_figure


def evaluation_figures(rows, predictions, directory):
    for experiment, group in rows.groupby("experiment"):
        names = group.name.unique()
        values = [group.loc[group.name == n, "balanced_accuracy"].to_numpy() for n in names]
        fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.6), 5))
        ax.boxplot(values, tick_labels=names, showmeans=True)
        ax.axhline(0.5, color="gray", linestyle="--", label="Balanced chance reference")
        ax.set(
            ylim=(0, 1.03),
            ylabel="Held-out patient balanced accuracy",
            title=f"{experiment.title()} comparison",
        )
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        save_figure(
            fig,
            directory,
            f"{experiment}_comparison",
            "Each distribution contains actual held-out patient scores; boxes are descriptive, not confidence intervals.",
        )
    means = rows.groupby("name").balanced_accuracy.mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, max(4, len(means) * 0.3)))
    ax.barh(means.index, means.values)
    ax.set(xlim=(0, 1), xlabel="Mean patient balanced accuracy", title="All predeclared methods")
    save_figure(
        fig,
        directory,
        "model_comparison",
        "Unweighted mean of patient-level balanced accuracy; do not select and re-report a winner as unbiased.",
    )
    for name, group in predictions.groupby("name"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ConfusionMatrixDisplay.from_predictions(
            group.true_label,
            group.predicted_label,
            labels=[0, 1],
            display_labels=["Left", "Right"],
            ax=axes[0],
            colorbar=False,
        )
        if group.true_label.nunique() == 2:
            fpr, tpr, _ = roc_curve(group.true_label, group.decision_score)
            axes[1].plot(fpr, tpr)
        axes[1].plot([0, 1], [0, 1], "--", color="gray")
        axes[1].set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title="Pooled out-of-fold ROC",
        )
        fig.suptitle(name)
        save_figure(
            fig,
            directory,
            f"confusion_roc_{name}",
            "Out-of-fold trials only. Fold decision scores may have different scales; pooled ROC is descriptive.",
        )
    table = rows.pivot(index="subject", columns="name", values="balanced_accuracy")
    fig, ax = plt.subplots(figsize=(max(10, len(table) * 0.25), 5))
    for name in table:
        ax.plot(np.arange(len(table)), table[name], ".-", alpha=0.6, label=name)
    ax.set_xticks(np.arange(len(table)), table.index, rotation=90)
    ax.set(
        xlabel="Held-out patient",
        ylabel="Balanced accuracy",
        ylim=(0, 1.05),
        title="Patient-level performance",
    )
    ax.legend(fontsize=6, bbox_to_anchor=(1.02, 1))
    save_figure(
        fig,
        directory,
        "patient_performance",
        "Identical patient identities across experiments; missing folds remain missing.",
    )
    times = rows.groupby("name").training_seconds.mean()
    fig, ax = plt.subplots(figsize=(10, max(4, len(times) * 0.3)))
    ax.barh(times.index, times.values)
    ax.set(xlabel="Mean training + tuning time per patient (s)", title="Computational cost")
    save_figure(
        fig,
        directory,
        "training_time",
        "Measured wall-clock time; includes inner search and outer refit, excludes download and plotting.",
    )
