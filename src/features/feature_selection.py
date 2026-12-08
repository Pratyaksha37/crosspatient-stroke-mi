from functools import partial

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Fold-fitted selection with explicit clamping to the available dimensions."""

    def __init__(self, method="none", k="all", seed=42):
        self.method = method
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        k = self.n_features_in_ if self.k == "all" else min(int(self.k), self.n_features_in_)
        if k < 1:
            raise ValueError("Feature count must be positive")
        if self.method == "none":
            self.selector_ = None
            self.indices_ = np.arange(self.n_features_in_)
        else:
            if self.method in {"anova", "mi"}:
                score = (
                    f_classif
                    if self.method == "anova"
                    else partial(mutual_info_classif, random_state=self.seed)
                )
                self.selector_ = SelectKBest(score, k=k)
            elif self.method in {"l1", "model"}:
                estimator = (
                    LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=0.1,
                        random_state=self.seed,
                        max_iter=3000,
                    )
                    if self.method == "l1"
                    else ExtraTreesClassifier(n_estimators=64, random_state=self.seed, n_jobs=1)
                )
                # Rank by fitted importance; -inf prevents a zero-column pipeline.
                self.selector_ = SelectFromModel(estimator, threshold=-np.inf, max_features=k)
            else:
                raise ValueError(f"Unknown selector {self.method}")
            self.selector_.fit(X, y)
            self.indices_ = self.selector_.get_support(indices=True)
        return self

    def transform(self, X):
        check_is_fitted(self, "indices_")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension mismatch")
        return X[:, self.indices_]

    def get_support(self, indices=False):
        check_is_fitted(self, "indices_")
        return self.indices_ if indices else np.isin(np.arange(self.n_features_in_), self.indices_)
