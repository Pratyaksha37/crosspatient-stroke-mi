import json

import numpy as np
from streamlit.testing.v1 import AppTest

from src.evaluation.predictions import save_model
from src.experiments.specifications import specifications
from src.models.pipelines import build_pipeline
from src.utils.paths import ROOT


def test_app_empty_and_prediction(eeg, config, tmp_path, monkeypatch):
    monkeypatch.setenv("BCI_RESULTS_DIR", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    # Without models the app falls back to the results-only view (no live replay tab).
    assert "Live replay" not in [t.label for t in app.tabs]
    assert any("Live trial replay is available" in x.value for x in app.caption)
    folder = tmp_path / "fixture"
    folder.mkdir()
    spec = specifications()[0]
    model = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config).fit(eeg.X[:24], eeg.y[:24])
    save_model(
        folder / "models/csp_lda/subject-4.joblib",
        model,
        {
            "sfreq": eeg.sfreq,
            "channels": eeg.channels,
            "input_shape": list(eeg.X.shape[1:]),
            "held_out_subject": 4,
            "training_subjects": [1, 2, 3],
        },
    )
    np.savez_compressed(
        folder / "replay.npz",
        X=eeg.X,
        y=eeg.y,
        groups=eeg.groups,
        sfreq=eeg.sfreq,
        channels=np.array(eeg.channels),
    )
    (folder / "manifest.json").write_text(json.dumps({"source": "SYNTHETIC", "mode": "quick"}))
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not app.exception
    patient_box = next(x for x in app.selectbox if x.label == "Held-out patient")
    assert patient_box.options == ["Patient 4"]
    next(b for b in app.button if b.label == "Predict intended hand").click().run()
    assert not app.exception
    cards = [x.value for x in app.markdown if 'class="result"' in x.value]
    assert cards and ("Left hand" in cards[0] or "Right hand" in cards[0])
