import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cross_patient import evaluate
from src.experiments.reporting import save_results
from src.experiments.specifications import specifications


def test_nested_outputs_and_resume(eeg, config, tmp_path):
    spec = specifications()[1]
    rows, predictions, complete = evaluate(eeg, spec, config, "quick", tmp_path)
    assert complete and len(rows) == 4
    assert len(predictions) == len(eeg.y)
    assert not predictions.trial_id.duplicated().any()
    assert np.isfinite(rows.balanced_accuracy).all()
    for _, row in rows.iterrows():
        assert row.subject not in row.training_subjects
    metadata = {"config": config}
    summary, _ = save_results(tmp_path, rows, predictions, metadata)
    assert spec["name"] in summary
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == len(eeg.y)
    assert json.loads((tmp_path / "final_summary.json").read_text()) == summary
    resumed, pred, complete = evaluate(eeg, spec, config, "quick", tmp_path, resume=True)
    pd.testing.assert_frame_equal(rows, resumed)
    pd.testing.assert_frame_equal(predictions, pred)
    with pytest.raises(FileExistsError):
        evaluate(eeg, spec, config, "quick", tmp_path)


def test_budget_stops_between_folds_with_explicit_missing_results(eeg, config, tmp_path):
    from time import perf_counter

    rows, predictions, complete = evaluate(
        eeg, specifications()[0], config, "quick", tmp_path, deadline=perf_counter() - 1
    )
    assert not complete
    assert rows.empty and predictions.empty
    assert not list(tmp_path.glob("models/**/*.joblib"))
