import pytest

from src.experiments.specifications import specifications
from src.models.classifiers import make_classifier
from src.models.pipelines import RawInferenceModel, build_pipeline, prepare_input


@pytest.mark.parametrize("name", ["lda", "logistic", "linear_svm", "rbf_svm"])
def test_classifiers(eeg, config, name):
    spec = specifications("baseline")[0] | {"classifier": name}
    pipe = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config)
    pipe.fit(eeg.X[:24], eeg.y[:24])
    assert set(pipe.predict(eeg.X[24:])).issubset({0, 1})
    assert "select" in pipe.named_steps
    with pytest.raises(ValueError):
        make_classifier("unknown")


@pytest.mark.parametrize("family", ["csp", "fbcsp", "riemannian"])
def test_cached_fixed_preprocessing_matches_raw_inference(eeg, config, family):
    spec = specifications("feature")[0] | {"features": family}
    prepared = prepare_input(eeg.X, spec, eeg.sfreq, config)
    model = build_pipeline(spec, eeg.sfreq, len(eeg.channels), config, prepared=True).fit(
        prepared[:24], eeg.y[:24]
    )
    wrapped = RawInferenceModel(model, spec, eeg.sfreq, config)
    assert wrapped.predict(eeg.X[24:]).tolist() == model.predict(prepared[24:]).tolist()
    assert wrapped.feature_transform(eeg.X[24:]).shape[0] == 8
