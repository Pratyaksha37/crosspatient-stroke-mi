import argparse
import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.analyses.adaptation import aggregate_adaptation, run_adaptation
from src.analyses.analysis import (
    affected_hand_analysis,
    feature_stability,
    metadata_summary,
    patient_error_analysis,
    save_json,
)
from src.analyses.features import audit_phase1, fold_features, load_replay, prepare_combined
from src.analyses.generalization import (
    bootstrap_results,
    distribution_analysis,
    permutation_test,
    write_generalization_summary,
    zero_shot_baseline,
)
from src.analyses.plots import generate_figures
from src.analyses.reporting import write_reports
from src.analyses.statistics import all_strategy_comparisons, calibration_comparisons
from src.analyses.uncertainty import run_uncertainty
from src.utils.paths import ROOT
from src.utils.reproducibility import identifier, versions

LOG = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _phase1_fingerprint(run: Path) -> dict:
    names = [
        "predictions.csv",
        "patient_level_results.csv",
        "completion.json",
        "experiment_metadata.json",
    ]
    return {name: _sha256(run / name) for name in names}


def _subject_checkpoints(
    feature_by_subject,
    y,
    groups,
    output,
    repetitions,
    config,
    resume,
):
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    result_frames, prediction_frames = [], []
    for subject, features in feature_by_subject.items():
        result_path = checkpoint / f"subject-{subject}-results.csv"
        prediction_path = checkpoint / f"subject-{subject}-predictions.csv"
        if resume and result_path.exists() and prediction_path.exists():
            saved_results = pd.read_csv(result_path)
            saved_predictions = pd.read_csv(prediction_path)
            repeated = saved_results.loc[saved_results.repetition >= 0]
            expected_rows = 3 * repetitions * 4
            if len(repeated) == expected_rows and repeated.repetition.nunique() == repetitions:
                result_frames.append(saved_results)
                prediction_frames.append(saved_predictions)
                continue
        results, predictions = run_adaptation(
            {subject: features},
            y,
            groups,
            output,
            calibration_per_class=tuple(config["calibration_per_class"]),
            repetitions=repetitions,
            selected_features=config["selected_features"],
            seed=config["seed"],
            c=config["logistic_c"],
        )
        results.to_csv(result_path, index=False)
        predictions.to_csv(prediction_path, index=False)
        result_frames.append(results)
        prediction_frames.append(predictions)
    return pd.concat(result_frames, ignore_index=True), pd.concat(
        prediction_frames, ignore_index=True
    )


def _uncertainty_checkpoints(feature_by_subject, y, groups, output, config, resume):
    checkpoint = output / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    names = ("metrics", "reliability", "selective", "predictions")
    collected = {name: [] for name in names}
    for subject, features in feature_by_subject.items():
        paths = {name: checkpoint / f"subject-{subject}-{name}.csv" for name in names}
        if resume and all(path.exists() for path in paths.values()):
            frames = [pd.read_csv(paths[name]) for name in names]
        else:
            frames = run_uncertainty(
                {subject: features},
                y,
                groups,
                selected_features=config["selected_features"],
                seed=config["seed"],
                c=config["logistic_c"],
                inner_splits=config["inner_splits"],
                coverages=tuple(config["selective_coverages"]),
            )
            for name, frame in zip(names, frames):
                frame.to_csv(paths[name], index=False)
        for name, frame in zip(names, frames):
            collected[name].append(frame)
    return tuple(pd.concat(collected[name], ignore_index=True) for name in names)


def run(mode="quick", resume=False):
    config = yaml.safe_load((ROOT / "configs/analyses.yaml").read_text())
    phase1 = ROOT / "experiments/method_comparison"
    general = ROOT / "experiments/statistics"
    adaptation_dir = ROOT / "experiments/patient_calibration"
    uncertainty_dir = ROOT / "experiments/confidence"
    statistical = ROOT / "experiments/statistics"
    reports = ROOT / "experiments/report/supporting"
    for directory in (general, adaptation_dir, uncertainty_dir, statistical, reports):
        directory.mkdir(parents=True, exist_ok=True)
    fingerprint_before = _phase1_fingerprint(phase1)
    audit = audit_phase1(phase1)
    save_json(general / "phase1_audit.json", audit)
    replay = load_replay(phase1)
    y, groups = replay["y"].astype(int), replay["groups"].astype(int)
    subjects = sorted(np.unique(groups).tolist())
    if mode == "quick":
        subjects = subjects[: config["quick_patients"]]
    elif mode != "full":
        raise ValueError("mode must be quick or full")
    repetitions = config["full_repetitions"] if mode == "full" else config["quick_repetitions"]
    permutations = config["full_permutations"] if mode == "full" else config["quick_permutations"]
    first_bundle = joblib.load(
        phase1 / f"models/{config['primary_model']}/subject-{subjects[0]}.joblib"
    )
    prepared = prepare_combined(replay, first_bundle["model"])
    cache = adaptation_dir / "feature_cache"
    feature_by_subject = {}
    for subject in subjects:
        LOG.info("Phase 2 source-only representation for target patient %s", subject)
        feature_by_subject[subject] = fold_features(
            phase1, subject, prepared, cache, config["primary_model"]
        )

    patient_performance, zero_predictions = zero_shot_baseline(
        feature_by_subject,
        y,
        groups,
        config["selected_features"],
        config["seed"],
        config["logistic_c"],
    )
    patient_error_analysis(patient_performance).to_csv(
        general / "patient_performance.csv", index=False
    )
    zero_predictions.to_csv(adaptation_dir / "zero_shot_predictions.csv", index=False)
    phase1_results = pd.read_csv(phase1 / "patient_level_results.csv")
    bootstrap = bootstrap_results(
        patient_performance,
        phase1_results,
        config["bootstrap_replicates"],
        config["seed"],
    )
    bootstrap.to_csv(general / "bootstrap_results.csv", index=False)
    distribution_trials, distribution_patients = distribution_analysis(
        replay["X"], y, groups, float(replay["sfreq"]), replay["channels"].tolist()
    )
    distribution_trials.to_csv(general / "distribution_trials.csv", index=False)
    distribution_patients.to_csv(general / "distribution_analysis.csv", index=False)
    stability = feature_stability(
        feature_by_subject, y, groups, phase1, config["selected_features"]
    )
    stability.to_csv(general / "feature_stability.csv", index=False)
    observed = float(patient_performance.balanced_accuracy.mean())
    permutation, permutation_p = permutation_test(
        feature_by_subject,
        y,
        groups,
        observed,
        permutations,
        config["selected_features"],
        config["seed"],
        config["logistic_c"],
        general / "permutation_results.csv",
    )

    adaptation_results, calibration_predictions = _subject_checkpoints(
        feature_by_subject,
        y,
        groups,
        adaptation_dir,
        repetitions,
        config,
        resume,
    )
    adaptation_results.to_csv(adaptation_dir / "adaptation_results.csv.gz", index=False)
    calibration_predictions.to_csv(adaptation_dir / "calibration_predictions.csv.gz", index=False)
    patient_adaptation, efficiency = aggregate_adaptation(adaptation_results)
    patient_adaptation.to_csv(adaptation_dir / "patient_adaptation_gain.csv", index=False)
    efficiency.to_csv(adaptation_dir / "calibration_sample_efficiency.csv", index=False)

    uncertainty, reliability, selective, uncertainty_predictions = _uncertainty_checkpoints(
        feature_by_subject, y, groups, uncertainty_dir, config, resume
    )
    uncertainty.to_csv(uncertainty_dir / "calibration_metrics.csv", index=False)
    reliability.to_csv(uncertainty_dir / "reliability_results.csv", index=False)
    selective.to_csv(uncertainty_dir / "selective_prediction.csv", index=False)
    uncertainty_predictions.to_csv(uncertainty_dir / "uncertainty_predictions.csv", index=False)

    calibration_paired = calibration_comparisons(patient_adaptation, config["seed"])
    strategy_paired = all_strategy_comparisons(patient_adaptation, config["seed"])
    paired = pd.concat(
        [
            calibration_paired.assign(family="calibration_size"),
            strategy_paired.assign(family="strategy"),
        ],
        ignore_index=True,
    )
    paired.to_csv(statistical / "paired_comparisons.csv", index=False)
    paired[
        [
            c
            for c in [
                "family",
                "a_trials",
                "b_trials",
                "calibration_trials",
                "a",
                "b",
                "p_value",
                "p_holm",
            ]
            if c in paired
        ]
    ].to_csv(statistical / "adjusted_p_values.csv", index=False)
    paired[
        [
            c
            for c in [
                "family",
                "a_trials",
                "b_trials",
                "calibration_trials",
                "a",
                "b",
                "mean_difference",
                "median_difference",
                "rank_biserial",
            ]
            if c in paired
        ]
    ].to_csv(statistical / "effect_sizes.csv", index=False)
    paired[
        [
            c
            for c in [
                "family",
                "a_trials",
                "b_trials",
                "calibration_trials",
                "a",
                "b",
                "ci95_low",
                "ci95_high",
            ]
            if c in paired
        ]
    ].to_csv(statistical / "confidence_intervals.csv", index=False)

    participants = pd.read_csv(reports / "participants.tsv", sep="\t")
    affected = affected_hand_analysis(participants, zero_predictions, calibration_predictions)
    affected.to_csv(general / "affected_hand_analysis.csv", index=False)
    clinical_summary = metadata_summary(participants, sorted(np.unique(groups)))
    save_json(reports / "clinical_metadata_audit.json", clinical_summary)

    complete = bool(
        len(subjects) * 3 * repetitions * 4
        == len(adaptation_results.loc[adaptation_results.repetition >= 0])
        and calibration_predictions.groupby(
            ["subject", "calibration_trials", "repetition", "strategy"]
        )
        .size()
        .min()
        == 28
    )
    generalization_summary = {
        "mode": mode,
        "complete": bool(complete),
        "subjects": subjects,
        "observed_mean_patient_balanced_accuracy": observed,
        "permutations": permutations,
        "permutation_p_value": permutation_p,
        "null_hypothesis": "within each source patient, left/right labels are exchangeable and the complete supervised training procedure has no predictive association with untouched target labels",
        "phase1_audit": audit,
    }
    write_generalization_summary(general / "generalization_summary.json", generalization_summary)
    save_json(
        adaptation_dir / "adaptation_metadata.json",
        {
            "experiment_id": identifier(
                {"config": config, "mode": mode, "phase1": fingerprint_before}
            ),
            "mode": mode,
            "complete": bool(complete),
            "subjects": subjects,
            "repetitions": repetitions,
            "calibration_per_class": config["calibration_per_class"],
            "strategies": ["source_only", "source_plus_target", "target_only", "target_weighted"],
            "selected_features": config["selected_features"],
            "seed": config["seed"],
            "versions": versions(),
            "phase1_fingerprint": fingerprint_before,
        },
    )
    save_json(
        uncertainty_dir / "uncertainty_metadata.json",
        {
            "complete": bool(complete),
            "calibration": "source-patient grouped out-of-fold only",
            "methods": ["uncalibrated", "sigmoid", "isotonic"],
            "outer_target_labels_used_for_calibration": False,
            "selective_threshold_status": "retrospective curves only; no clinically safe threshold claimed",
        },
    )
    generate_figures(
        reports / "figures",
        patient_performance,
        distribution_trials,
        stability,
        permutation,
        observed,
        bootstrap,
        patient_adaptation,
        efficiency,
        reliability,
        selective,
        affected,
    )
    write_reports(
        reports,
        audit,
        bootstrap,
        permutation_p,
        observed,
        efficiency,
        calibration_paired,
        uncertainty,
        affected,
        clinical_summary,
        mode,
        complete,
    )
    fingerprint_after = _phase1_fingerprint(phase1)
    if fingerprint_before != fingerprint_after:
        raise RuntimeError("Immutable Phase 1 artifacts changed during Phase 2")
    save_json(
        reports / "phase1_immutability.json",
        {"before": fingerprint_before, "after": fingerprint_after, "unchanged": True},
    )
    print(
        json.dumps(
            {
                "mode": mode,
                "complete": complete,
                "subjects": len(subjects),
                "permutation_p": permutation_p,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 2 generalization, adaptation, and uncertainty experiments"
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.mode, args.resume)


if __name__ == "__main__":
    main()
