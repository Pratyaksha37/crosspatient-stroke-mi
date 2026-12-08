from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC


def make_classifier(name: str, seed: int = 42):
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "logistic":
        return LogisticRegression(C=1, solver="liblinear", max_iter=3000, random_state=seed)
    if name == "linear_svm":
        return LinearSVC(C=1, dual="auto", max_iter=10000, random_state=seed)
    if name == "rbf_svm":
        return SVC(C=1, gamma="scale", probability=False, random_state=seed)
    raise ValueError(f"Unknown classifier: {name}")
