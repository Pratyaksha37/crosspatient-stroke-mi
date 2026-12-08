import argparse
import json
import logging
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib")
)

import mne
import numpy as np
import pandas as pd

from src.data.loader import load_liu2024
from src.data.metadata import describe
from src.data.synthetic import synthetic_eeg
from src.evaluation.cross_patient import evaluate
from src.experiments.reporting import save_results, write_report
from src.experiments.specifications import specifications
from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.utils.paths import ROOT
from src.utils.reproducibility import data_digest, identifier, source_digest, versions


def run(args):
    config = load_config(args.config_dir)
    start = perf_counter()
    setup_logging(ROOT / "experiments/logs" / f"{args.mode}-{args.experiment}.log")
    mne.set_log_level("ERROR")
    if args.synthetic and args.mode == "full":
        raise ValueError(
            "FULL is reserved for all eligible Liu2024 patients; use --mode quick for synthetic"
        )
    data = (
        synthetic_eeg(seed=config["experiments"]["seed"])
        if args.synthetic
        else load_liu2024(args.mode, config)
    )
    identity = {
        "config": config,
        "source": data.provenance["source"],
        "mode": args.mode,
        "experiment": args.experiment,
        "versions": versions(),
        "code_sha256": source_digest(),
        "data_sha256": data_digest(data.X, data.y, data.groups),
    }
    run_id = identifier(identity)
    # One canonical run directory; the run ID is recorded in manifest.json and
    # experiment_metadata.json. Use --output for a separate protocol.
    destination = args.output or ROOT / "experiments/method_comparison"
    manifest_path = destination / "manifest.json"
    if manifest_path.exists() and not args.resume:
        raise FileExistsError(f"Run exists: {destination}; pass --resume")
    destination.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != identity:
        raise ValueError("Resume identity mismatch")
    manifest_path.write_text(json.dumps(identity, indent=2))
    (destination / "dataset_overview.json").write_text(json.dumps(describe(data), indent=2))
    # Local-only trial replay cache, excluded from version control.
    replay = destination / "replay.npz"
    if not replay.exists():
        np.savez_compressed(
            replay,
            X=data.X,
            y=data.y,
            groups=data.groups,
            sfreq=data.sfreq,
            channels=np.array(data.channels),
        )
    specs = specifications(args.experiment)
    all_rows, all_predictions, completed = [], [], {}
    prepared_inputs = {}
    deadline = start + args.max_seconds if args.max_seconds else None
    try:
        for spec in specs:
            from src.models.pipelines import prepare_input

            preparation_key = "fbcsp" if spec["features"] == "fbcsp" else spec["band"]
            if preparation_key not in prepared_inputs:
                logging.info("Preparing fixed signal representation: %s", preparation_key)
                prepared_inputs[preparation_key] = prepare_input(data.X, spec, data.sfreq, config)
            rows, predictions, complete = evaluate(
                data,
                spec,
                config,
                args.mode,
                destination,
                args.resume,
                deadline,
                prepared_inputs[preparation_key],
            )
            completed[spec["name"]] = {
                "complete": complete,
                "missing_subjects": sorted(
                    set(map(int, data.groups)) - set(rows.subject if len(rows) else [])
                ),
            }
            if len(rows):
                all_rows.append(rows)
                all_predictions.append(predictions)
            if not complete:
                break
    except Exception as exc:
        logging.exception("FAILED — SEE EXPERIMENT LOG")
        (destination / "failure.json").write_text(
            json.dumps({"status": "FAILED — SEE EXPERIMENT LOG", "error": repr(exc)})
        )
        raise
    for spec in specs:
        completed.setdefault(
            spec["name"],
            {"complete": False, "missing_subjects": sorted(map(int, np.unique(data.groups)))},
        )
    (destination / "completion.json").write_text(json.dumps(completed, indent=2))
    complete = all(record["complete"] for record in completed.values())
    metadata = {
        **identity,
        "run_id": run_id,
        "subjects": sorted(map(int, np.unique(data.groups))),
        "trials": len(data.y),
        "complete": complete,
        "duration_seconds": perf_counter() - start,
        "folds_per_method": len(np.unique(data.groups)),
    }
    (destination / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2))
    if all_rows:
        rows, predictions = (
            pd.concat(
                [frame.dropna(axis=1, how="all") for frame in all_rows],
                ignore_index=True,
            ),
            pd.concat(all_predictions, ignore_index=True),
        )
        summary, stats = save_results(destination, rows, predictions, metadata)
        from src.visualization.eeg_plots import exploratory_figures
        from src.visualization.evaluation_plots import evaluation_figures

        exploratory_figures(data, destination / "figures", config)
        evaluation_figures(rows, predictions, destination / "figures")
        from src.evaluation.predictions import load_model
        from src.visualization.feature_plots import fitted_feature_figures

        first_model = sorted((destination / "models").glob("*/*.joblib"))[0]
        fitted, model_meta = load_model(first_model)
        fitted_feature_figures(
            fitted, data, model_meta["held_out_subject"], destination / "figures"
        )
        write_report(destination, metadata, rows, summary, stats)
    else:
        (destination / "research_report.md").write_text(
            "# Incomplete research evaluation\n\nNOT RUN — RESULTS UNAVAILABLE\n\n"
            "The time budget expired before the first outer fold. "
            "See completion.json for all missing methods and patients.\n"
        )
    logging.info("Run %s: complete=%s, output=%s", run_id, complete, destination)
    return destination, complete


def main(default_experiment="all"):
    parser = argparse.ArgumentParser(description="Reproducible patient-independent EEG experiments")
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="QUICK is development only; FULL includes every eligible patient",
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "baseline", "frequency", "feature", "selection", "tuning"],
        default=default_experiment,
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Explicit engineering fixture, never patient research",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse completed folds from the identical run"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Stop between folds after this time budget; report incomplete",
    )
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        _, complete = run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        logging.exception("Experiment failed")
        parser.exit(1, f"FAILED — SEE EXPERIMENT LOG: {exc}\n")
    if not complete:
        parser.exit(
            2, "INCOMPLETE — resume the same command with --resume and a larger time budget.\n"
        )


if __name__ == "__main__":
    main()
