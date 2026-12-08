import json

import numpy as np
import pytest

from src.evaluation.predictions import load_model, predict_trials, save_model
from src.experiments.specifications import specifications
from src.models.pipelines import build_pipeline


def test_save_load_inference(eeg, config, tmp_path):
    spec = specifications()[0]
    model = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config).fit(eeg.X[:24], eeg.y[:24])
    meta = {
        "sfreq": eeg.sfreq,
        "channels": eeg.channels,
        "input_shape": list(eeg.X.shape[1:]),
        "held_out_subject": 4,
        "training_subjects": [1, 2, 3],
    }
    path = tmp_path / "model.joblib"
    save_model(path, model, meta)
    loaded, metadata = load_model(path)
    np.testing.assert_array_equal(model.predict(eeg.X[24:]), loaded.predict(eeg.X[24:]))
    batch = predict_trials(
        loaded, eeg.X[24:], sfreq=eeg.sfreq, channels=eeg.channels, metadata=metadata
    )
    single = predict_trials(
        loaded, eeg.X[24], sfreq=eeg.sfreq, channels=eeg.channels, metadata=metadata
    )
    assert batch[0]["label"] == single[0]["label"]
    assert batch[0]["decision_score"] == pytest.approx(single[0]["decision_score"], abs=1e-10)
    assert single[0]["intention"] in {"LEFT HAND", "RIGHT HAND"}
    assert single[0]["probability"] is None
    with pytest.raises(ValueError):
        predict_trials(loaded, eeg.X[24], sfreq=250, channels=eeg.channels, metadata=metadata)
    with pytest.raises(ValueError):
        predict_trials(
            loaded, eeg.X[24], sfreq=eeg.sfreq, channels=eeg.channels[::-1], metadata=metadata
        )
    with pytest.raises(FileExistsError):
        save_model(path, model, meta)
    metadata["versions"]["mne"] = "0.0"
    path.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Version mismatch"):
        load_model(path)
