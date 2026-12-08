import ast
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.analyses.features import source_selector


def patient_error_analysis(patient_performance: pd.DataFrame) -> pd.DataFrame:
    output = patient_performance.copy()
    output["class_recall_gap"] = (output.left_recall - output.right_recall).abs()
    output["prediction_errors"] = (output.test_trials * (1 - output.accuracy)).round().astype(int)
    output["performance_rank"] = output.balanced_accuracy.rank(
        ascending=False, method="min"
    ).astype(int)
    output["asymmetry_rank"] = output.class_recall_gap.rank(ascending=False, method="min").astype(
        int
    )
    return output.sort_values("performance_rank")


def feature_stability(
    feature_by_subject,
    y,
    groups,
    phase1_run: Path,
    selected_features=20,
) -> pd.DataFrame:
    subjects = sorted(feature_by_subject)
    supports = {}
    for subject in subjects:
        selector, _ = source_selector(
            feature_by_subject[subject], y, groups, subject, selected_features
        )
        supports[subject] = set(selector.get_support(indices=True).tolist())
    rows = []
    for a, b in combinations(subjects, 2):
        union = supports[a] | supports[b]
        rows.append(
            {
                "analysis": "riemannian_anova_selection",
                "fold_a": a,
                "fold_b": b,
                "value": len(supports[a] & supports[b]) / len(union),
                "metric": "jaccard",
                "interpretation": "tangent-coordinate overlap, not electrode importance",
            }
        )
    patterns = {}
    for subject in subjects:
        bundle = joblib.load(phase1_run / f"models/csp_lda/subject-{subject}.joblib")
        csp = bundle["model"].model_.named_steps["features"]
        patterns[subject] = np.asarray(csp.patterns_[:6])
    for a, b in combinations(subjects, 2):
        correlations = []
        for component in range(min(len(patterns[a]), len(patterns[b]))):
            correlations.append(
                abs(np.corrcoef(patterns[a][component], patterns[b][component])[0, 1])
            )
        rows.append(
            {
                "analysis": "csp_pattern_stability",
                "fold_a": a,
                "fold_b": b,
                "value": float(np.nanmean(correlations)),
                "metric": "mean_absolute_component_correlation",
                "interpretation": "activation-pattern similarity at matched component indices",
            }
        )
    selection = pd.read_csv(phase1_run / "feature_selection_results.csv")
    for row in selection.itertuples():
        indices = ast.literal_eval(row.selected_indices)
        rows.append(
            {
                "analysis": f"fbcsp_{row.name}",
                "fold_a": int(row.subject),
                "fold_b": np.nan,
                "value": len(indices),
                "metric": "selected_count",
                "interpretation": "feature indices refer to fold-specific CSP coordinates",
            }
        )
    return pd.DataFrame(rows)


def affected_hand_analysis(
    participants: pd.DataFrame,
    zero_predictions: pd.DataFrame,
    calibration_predictions: pd.DataFrame,
) -> pd.DataFrame:
    metadata = participants.copy()
    metadata["subject"] = metadata.Participant_ID.str.extract(r"(\d+)").astype(int)
    metadata["affected_label"] = metadata.ParalysisSide.str.lower().map({"left": 0, "right": 1})
    if metadata.affected_label.isna().any():
        raise ValueError("Unrecognized paralysis side in official participant table")
    records = []

    def collect(frame, strategy, size, repetition):
        merged = frame.merge(metadata[["subject", "affected_label", "ParalysisSide"]], on="subject")
        for subject, group in merged.groupby("subject"):
            affected = int(group.affected_label.iloc[0])
            for status, label in [("affected", affected), ("unaffected", 1 - affected)]:
                subset = group.loc[group.true_label == label]
                records.append(
                    {
                        "subject": subject,
                        "paralysis_side": group.ParalysisSide.iloc[0],
                        "condition": strategy,
                        "calibration_trials": size,
                        "repetition": repetition,
                        "hand_status": status,
                        "trials": len(subset),
                        "recall": float((subset.predicted_label == subset.true_label).mean()),
                    }
                )

    collect(zero_predictions, "phase2_zero_shot", 0, -1)
    weighted = calibration_predictions.loc[calibration_predictions.strategy == "target_weighted"]
    for (size, repetition), group in weighted.groupby(["calibration_trials", "repetition"]):
        collect(group, "target_weighted", int(size), int(repetition))
    return pd.DataFrame(records)


def metadata_summary(participants: pd.DataFrame, eligible_subjects) -> dict:
    table = participants.copy()
    table["subject"] = table.Participant_ID.str.extract(r"(\d+)").astype(int)
    table = table.loc[table.subject.isin(eligible_subjects)]
    return {
        "source": "official Figshare participants.tsv file 42345150",
        "eligible_rows": int(len(table)),
        "fields": list(table.columns),
        "paralysis_side_counts": table.ParalysisSide.value_counts().to_dict(),
        "missing_by_field": table.isna().sum().astype(int).to_dict(),
        "mapping": "left paralysis -> left-hand imagery affected; right paralysis -> right-hand imagery affected",
        "caution": "Paralysis side is metadata, not inferred from EEG; hand-level observations remain repeated within patients.",
    }


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2))
