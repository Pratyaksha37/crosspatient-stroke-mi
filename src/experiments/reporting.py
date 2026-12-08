import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import compute_metrics, summarize
from src.evaluation.statistical_analysis import paired_comparisons, selection_stability

RESULT_NAMES = {
    "baseline": "baseline_results.csv",
    "frequency": "frequency_comparison.csv",
    "feature": "feature_comparison.csv",
    "selection": "feature_selection_results.csv",
    "tuning": "tuning_results.csv",
}


def save_results(destination: Path, rows, predictions, metadata):
    rows.to_csv(destination / "patient_level_results.csv", index=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    for experiment, filename in RESULT_NAMES.items():
        rows.loc[rows.experiment == experiment].to_csv(destination / filename, index=False)
    summary = {}
    for name, frame in rows.groupby("name"):
        p = predictions.loc[predictions.name == name]
        summary[name] = {
            "patient_balanced_accuracy": summarize(frame.balanced_accuracy),
            "pooled_trial_metrics": compute_metrics(
                p.true_label, p.predicted_label, p.decision_score
            ),
            "mean_training_seconds": float(frame.training_seconds.mean()),
        }
    (destination / "final_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (destination / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2))
    stats = paired_comparisons(
        rows,
        metadata["config"]["experiments"]["seed"],
        metadata["config"]["experiments"]["bootstrap_samples"],
    )
    stats.to_csv(destination / "statistical_comparisons.csv", index=False)
    (destination / "selection_stability.json").write_text(
        json.dumps(selection_stability(rows), indent=2)
    )
    errors = (
        rows.groupby("subject")
        .agg(
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            left_recall=("left_recall", "mean"),
            right_recall=("right_recall", "mean"),
            models_evaluated=("name", "nunique"),
        )
        .sort_values("mean_balanced_accuracy")
    )
    errors.to_csv(destination / "patient_error_analysis.csv")
    return summary, stats


def markdown_table(frame):
    headers = list(frame.columns)
    return (
        "| "
        + " | ".join(headers)
        + " |\n| "
        + " | ".join(["---"] * len(headers))
        + " |\n"
        + "\n".join(
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        )
    )


def write_report(destination, metadata, rows, summary, stats):
    actual = metadata["source"] == "Liu2024"
    final = (
        actual
        and metadata["mode"] == "full"
        and metadata["complete"]
        and metadata["experiment"] == "all"
    )
    status = (
        "FULL EVALUATION COMPLETE"
        if final
        else "NOT RUN — RESULTS UNAVAILABLE (full research evaluation)"
    )
    text = f"# Cross-patient motor imagery research report\n\n{status}\n\n"
    text += f"Available run: **{metadata['source']} / {metadata['mode'].upper()}**. Complete requested run: {metadata['complete']}.\n\n"
    sections = {
        "Abstract": "This offline prototype tests patient-independent hand motor imagery classification. Only measured outputs below are reported; synthetic and QUICK runs are engineering checks.",
        "Introduction": "EEG reflects electrical activity recorded at the scalp. Generalizing across patients is harder than splitting trials from the same patient.",
        "Research question": "Can training on other patients predict left versus right imagery for an unseen patient?",
        "Dataset description": f"Source: {metadata['source']}. Included subjects: {metadata['subjects']}. Trials: {metadata['trials']}. See dataset_overview.json for exact counts, channel names, checksums and exclusions.",
        "Methodology": "All comparisons share LeaveOneGroupOut outer folds. No metadata or patient ID enters the signal tensor. Model definitions are predeclared.",
        "Preprocessing": "Source epochs use the configured MI window. Per-trial Butterworth SOS zero-phase filtering and polyphase resampling are serialized inside each fitted pipeline. FBCSP applies only its own subbands.",
        "Feature extraction methods": "MNE OAS-regularized log-variance CSP; separate CSP per filter-bank band; pyRiemann OAS covariance and training-reference tangent mapping.",
        "Classifiers": "Shrinkage LDA, logistic regression, linear SVM, RBF SVM. Uncalibrated decision scores are never displayed as confidence probabilities.",
        "Feature selection": "None, ANOVA, mutual information, L1 coefficient ranking and extra-trees SelectFromModel. All fitted inside folds; selected indices/counts recorded.",
        "Hyperparameter optimization": "GridSearchCV (QUICK) or bounded RandomizedSearchCV (FULL) uses patient-grouped inner folds and balanced accuracy. The default comparison is untuned. Full grids are intentionally more expensive.",
        "Validation strategy": f"Outer LeaveOneGroupOut; inner GroupKFold with up to {metadata['config']['experiments']['inner_splits']} folds. Expected patients per method: {len(metadata['subjects'])}. See completion.json for missing methods/patients. Features, scaling, selection and classifiers fit only within training boundaries.",
        "Evaluation metrics": "Report mean patient balanced accuracy separately from pooled trial metrics. Precision, recall and F1 treat RIGHT as positive. Undefined ROC-AUC is null.",
    }
    for heading, body in sections.items():
        text += f"## {heading}\n\n{body}\n\n"
    table = pd.DataFrame(
        [
            {
                "Model": name,
                "Patients": s["patient_balanced_accuracy"]["n"],
                "Mean patient BA": round(s["patient_balanced_accuracy"]["mean"], 4),
                "Pooled BA": round(s["pooled_trial_metrics"]["balanced_accuracy"], 4),
            }
            for name, s in summary.items()
        ]
    )
    text += "## Actual experimental results\n\n" + markdown_table(table) + "\n\n"
    text += "## Model comparison\n\nExploratory comparisons only. No best-model selection is claimed as an unbiased prospective estimate.\n\n"
    text += "## Patient-level analysis\n\nSee patient_error_analysis.csv, predictions.csv and selection_stability.json. Differences are descriptive; no clinical cause is inferred. Decision-score scales differ across models.\n\n"
    text += (
        "## Statistical analysis\n\n"
        + (
            markdown_table(stats.round(5))
            if len(stats)
            else "Insufficient matched patients for paired tests."
        )
        + "\n\n"
    )
    text += "Wilcoxon comparisons use Holm correction across all computed pairs; intervals bootstrap paired patient differences. Shared training sets and repeated exploratory comparisons limit inference.\n\n"
    text += (
        "## Figures\n\n"
        + "\n".join(
            f"- [{p.stem}]({p.relative_to(destination)})"
            for p in sorted((destination / "figures").glob("*.png"))
        )
        + "\n\n"
    )
    text += "## Limitations\n\nNo clinical validation, stimulation, acquisition or proven rehabilitation benefit. EDFs are preprocessed and artifact-contaminated; source event metadata are shared across subjects. Known derived patients are excluded. Model scores are not calibrated confidence. QUICK and synthetic results cannot answer the clinical research question.\n\n"
    text += (
        "## Conclusion\n\n"
        + (
            "The tables document measured patient-independent performance for this predeclared suite. External validation remains necessary."
            if final
            else "The full research question remains unanswered by this development run."
        )
        + "\n\n"
    )
    text += "## References\n\n[Liu et al., Scientific Data](https://doi.org/10.1038/s41597-023-02787-8); [MOABB Liu2024](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Liu2024.html).\n"
    path = destination / "research_report.md"
    path.write_text(text)
    if final:
        # Keep authoritative report within its immutable run; pointer outside avoids silent replacement.
        pointer = destination.parent / "report" / "supporting" / "final_research_report.md"
        if not pointer.exists():
            pointer.write_text(
                text.replace("(figures/", f"(../../{destination.name}/figures/")
            )
