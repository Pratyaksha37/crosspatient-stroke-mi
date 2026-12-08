import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features.csp import make_csp
from src.features.fbcsp import FilterBankCSP
from src.features.feature_selection import FeatureSelector
from src.features.riemannian import make_riemannian
from src.models.classifiers import make_classifier
from src.preprocessing.eeg_preprocessing import EEGPreprocessor
from src.preprocessing.filtering import bandpass, resample


def _as_float64(X):
    return np.asarray(X, dtype=np.float64)


def prepare_input(X, spec: dict, sfreq: float, config: dict) -> np.ndarray:
    """Apply only fixed, per-trial signal operations before grouped CV.

    No population statistic or label enters this operation. Float32 retains far
    more precision than the released EDF while keeping the five-band cache usable
    on a laptop. The serialized inference wrapper applies the identical operation.
    """
    p = config["preprocessing"]
    target = p["target_sfreq"]
    if spec["features"] != "fbcsp":
        band = tuple(p["bands"][spec["band"]])
        values = bandpass(X, sfreq, band, p["filter_order"])
        return resample(values, sfreq, target).astype(np.float32)
    broadband = resample(X, sfreq, target)
    bands = tuple(map(tuple, p["filter_bank"]))
    output = np.empty((len(X), len(bands), X.shape[1], broadband.shape[-1]), dtype=np.float32)
    for index, band in enumerate(bands):
        output[:, index] = bandpass(broadband, target, band, p["filter_order"])
    return output


class RawInferenceModel(BaseEstimator):
    """Attach fixed raw-signal preprocessing to a fitted prepared-input model."""

    def __init__(self, fitted_model, spec: dict, sfreq: float, config: dict):
        self.fitted_model = fitted_model
        self.model_ = fitted_model
        self.spec = spec
        self.sfreq = sfreq
        self.config = config
        self.classes_ = fitted_model.classes_
        self.target_sfreq = config["preprocessing"]["target_sfreq"]

    def fit(self, X, y=None):
        raise RuntimeError("RawInferenceModel is created only from an already fitted fold model")

    def prepare(self, X):
        return prepare_input(np.asarray(X), self.spec, self.sfreq, self.config)

    def predict(self, X):
        return self.model_.predict(self.prepare(X))

    def decision_function(self, X):
        return self.model_.decision_function(self.prepare(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(self.prepare(X))

    def feature_transform(self, X):
        feature_index = list(self.model_.named_steps).index("features")
        return self.model_[: feature_index + 1].transform(self.prepare(X))

    @property
    def feature_extractor(self):
        return self.model_.named_steps["features"]

    def preprocess_for_display(self, X):
        if self.spec["features"] == "fbcsp":
            return resample(np.asarray(X), self.sfreq, self.target_sfreq)
        return self.prepare(X)


def build_pipeline(
    spec: dict, sfreq: float, n_channels: int, config: dict, prepared: bool = False
) -> Pipeline:
    p, e = config["preprocessing"], config["experiments"]
    count = min(e["components"], n_channels)
    family = spec["features"]
    if family == "csp":
        extractor = make_csp(count)
    elif family == "fbcsp":
        extractor = FilterBankCSP(
            p["target_sfreq"],
            tuple(map(tuple, p["filter_bank"])),
            count,
            order=p["filter_order"],
            prefiltered=prepared,
        )
    elif family == "riemannian":
        extractor = make_riemannian()
    else:
        raise ValueError(f"Unknown feature family {family}")
    # FBCSP receives broadband epochs; each band is applied once inside its extractor.
    band = None if family == "fbcsp" else tuple(p["bands"][spec["band"]])
    steps = []
    if not prepared:
        steps.append(
            ("preprocess", EEGPreprocessor(sfreq, p["target_sfreq"], band, p["filter_order"]))
        )
    elif family == "csp":
        # MNE CSP requires float64. The shared fixed cache remains float32.
        steps.append(("float64", FunctionTransformer(_as_float64)))
    steps.extend(
        [
            ("features", extractor),
            ("scale", StandardScaler()),
            ("select", FeatureSelector(spec["selection"], spec.get("k", 4), e["seed"])),
            ("classifier", make_classifier(spec["classifier"], e["seed"])),
        ]
    )
    return Pipeline(steps)
