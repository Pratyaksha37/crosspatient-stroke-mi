import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from src.evaluation.metrics import compute_metrics
from src.evaluation.nested_validation import outer_splits
from src.evaluation.predictions import decision_scores, save_model
from src.models.pipelines import RawInferenceModel, build_pipeline
from src.models.tuning import tune

LOG = logging.getLogger(__name__)


def evaluate(
    data,
    spec,
    config,
    mode,
    destination: Path,
    resume=False,
    deadline=None,
    prepared_X=None,
):
    data.validate()
    folder = destination / "folds" / spec["name"]
    folder.mkdir(parents=True, exist_ok=True)
    rows, predictions = [], []
    evaluation_X = data.X if prepared_X is None else prepared_X
    pipeline = build_pipeline(
        spec, data.sfreq, len(data.channels), config, prepared=prepared_X is not None
    )
    complete = True
    for train, test in outer_splits(data.y, data.groups):
        subject = int(data.groups[test[0]])
        checkpoint = folder / f"subject-{subject}.json"
        if checkpoint.exists():
            if not resume:
                raise FileExistsError(f"Use --resume to reuse {checkpoint}")
            saved = json.loads(checkpoint.read_text())
            if (
                saved["predictions"]
                and [r["trial_id"] for r in saved["predictions"]]
                != data.metadata.iloc[test].trial_id.tolist()
            ):
                raise ValueError("Checkpoint trial identities differ")
            rows.append(saved["metrics"])
            predictions.extend(saved["predictions"])
            continue
        if deadline is not None and perf_counter() >= deadline:
            complete = False
            break
        LOG.info(
            "%s: holding out patient %s (%d training trials)", spec["name"], subject, len(train)
        )
        start = perf_counter()
        with threadpool_limits(limits=1):
            if spec.get("tuned", True):
                search = tune(
                    clone(pipeline),
                    evaluation_X[train],
                    data.y[train],
                    data.groups[train],
                    spec,
                    config,
                    mode,
                )
                model, best, inner = (
                    search.best_estimator_,
                    search.best_params_,
                    float(search.best_score_),
                )
            else:
                model = clone(pipeline).fit(evaluation_X[train], data.y[train])
                best, inner = {}, None
            training_seconds = perf_counter() - start
            start = perf_counter()
            predicted = model.predict(evaluation_X[test])
            scores = decision_scores(model, evaluation_X[test])
            prediction_seconds = perf_counter() - start
        indices = model.named_steps["select"].get_support(indices=True).tolist()
        row = {
            **spec,
            "subject": subject,
            "n_trials": len(test),
            "training_subjects": sorted(map(int, np.unique(data.groups[train]))),
            "validation": "LeaveOneGroupOut / GroupKFold",
            "nested_tuning": spec["tuned"],
            "seed": config["experiments"]["seed"],
            "best_parameters": best,
            "inner_balanced_accuracy": inner,
            "training_seconds": training_seconds,
            "prediction_seconds": prediction_seconds,
            "selected_indices": indices,
            "selected_count": len(indices),
            **compute_metrics(data.y[test], predicted, scores),
        }
        preds = [
            {
                "name": spec["name"],
                "experiment": spec["experiment"],
                "subject": subject,
                "trial_id": data.metadata.iloc[index].trial_id,
                "trial_index": int(index),
                "true_label": int(data.y[index]),
                "predicted_label": int(pred),
                "decision_score": float(score),
                "confidence_type": "uncalibrated decision score",
            }
            for index, pred, score in zip(test, predicted, scores)
        ]
        # All saved models exclude the named patient; the app uses only that patient's trials.
        model_path = destination / "models" / spec["name"] / f"subject-{subject}.joblib"
        if not model_path.exists():
            inference_model = (
                model if prepared_X is None else RawInferenceModel(model, spec, data.sfreq, config)
            )
            save_model(
                model_path,
                inference_model,
                {
                    "spec": spec,
                    "held_out_subject": subject,
                    "training_subjects": row["training_subjects"],
                    "sfreq": data.sfreq,
                    "channels": data.channels,
                    "input_shape": list(data.X.shape[1:]),
                    "preprocessing": config["preprocessing"],
                    "source": data.provenance["source"],
                    "mode": mode,
                    "fixed_preprocessing_cached_before_group_splits": prepared_X is not None,
                },
            )
        payload = {"metrics": row, "predictions": preds}
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
        temporary.replace(checkpoint)
        rows.append(row)
        predictions.extend(preds)
    frame, prediction_frame = pd.DataFrame(rows), pd.DataFrame(predictions)
    if complete:
        if len(prediction_frame) != len(data.y) or prediction_frame.trial_id.duplicated().any():
            raise AssertionError("Each trial must have exactly one out-of-fold prediction")
        if set(frame.subject) != set(data.groups):
            raise AssertionError("Missing held-out patients")
    return frame, prediction_frame, complete


def main():
    from src.experiments.run_all import main as run

    run(default_experiment="baseline")


if __name__ == "__main__":
    main()
