from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.pipeline import Pipeline


def make_riemannian(estimator="oas") -> Pipeline:
    # tsupdate=False is essential: the reference must never adapt to a test patient.
    return Pipeline(
        [
            ("covariance", Covariances(estimator=estimator)),
            ("tangent", TangentSpace(metric="riemann", tsupdate=False)),
        ]
    )
