"""Strict downstream discriminant types for Python 3.10 and later."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import LinearDiscriminantAnalysis, OAS, QuadraticDiscriminantAnalysis


class LinearRule(LinearDiscriminantAnalysis):
    pass


class QuadraticRule(QuadraticDiscriminantAnalysis):
    pass


def check() -> None:
    rng = np.random.default_rng(166)
    codes = np.repeat([0, 1, 2], 30)
    rows = (rng.normal(size=(len(codes), 4)) + codes[:, None] * [.5, 1., .3, -.5])[:, ::-1]
    labels = np.array(["north", "south", "west"])[codes]
    names = ["a", "b", "c", "d"]
    priors = np.array([.2, .3, .5])

    linear = assert_type(
        LinearRule(n_components=np.int64(2), priors=priors, store_covariance=np.bool_(True),
                   tol=np.float32(.0001)).fit(rows, labels),
        LinearRule,
    )
    assert_type(linear.classes_, NDArray[Any])
    assert_type(linear.priors_, NDArray[np.float64])
    assert_type(linear.means_, NDArray[np.float64])
    assert_type(linear.covariance_, NDArray[np.float64])
    assert_type(linear.coef_, NDArray[np.float64])
    assert_type(linear.intercept_, NDArray[np.float64])
    assert_type(linear.scalings_, NDArray[np.float64])
    assert_type(linear.explained_variance_ratio_, NDArray[np.float64])
    assert_type(linear.xbar_, NDArray[np.float64])
    assert_type(linear.n_features_in_, int)
    assert_type(linear.predict(rows), NDArray[Any])
    assert_type(linear.predict_proba(rows), NDArray[np.float64])
    assert_type(linear.predict_log_proba(rows), NDArray[np.float64])
    assert_type(linear.decision_function(rows), NDArray[np.float64])
    assert_type(linear.score(rows, labels, sample_weight=np.ones(len(rows))), float)
    assert_type(linear.get_feature_names_out(names), NDArray[np.object_])
    coordinates = assert_type(linear.transform(rows), NDArray[np.float64])
    assert coordinates.shape == (len(rows), 2)
    assert_type(LinearRule(solver="svd").fit_transform(rows, labels), NDArray[np.float64])

    quadratic = assert_type(
        QuadraticRule(solver="eigen", shrinkage=np.float32(.2),
                      store_covariance=True).fit(rows, labels),
        QuadraticRule,
    )
    assert_type(quadratic.classes_, NDArray[Any])
    assert_type(quadratic.priors_, NDArray[np.float64])
    assert_type(quadratic.means_, NDArray[np.float64])
    assert_type(quadratic.covariance_, list[NDArray[np.float64]])
    assert_type(quadratic.scalings_, list[NDArray[np.float64]])
    assert_type(quadratic.rotations_, list[NDArray[np.float64]])
    assert_type(quadratic.n_features_in_, int)
    assert_type(quadratic.predict(rows), NDArray[Any])
    assert_type(quadratic.predict_proba(rows), NDArray[np.float64])
    assert_type(quadratic.predict_log_proba(rows), NDArray[np.float64])
    assert_type(quadratic.decision_function(rows), NDArray[np.float64])
    assert_type(quadratic.score(rows, labels), float)
    assert len(quadratic.covariance_) == len(quadratic.classes_)

    covariance = OAS()  # type: ignore[no-untyped-call]
    with_covariance = LinearRule(solver="eigen", covariance_estimator=covariance).fit(rows, labels)
    assert_type(with_covariance.predict_proba(rows), NDArray[np.float64])
    quadratic_covariance = QuadraticRule(solver="eigen", covariance_estimator=covariance).fit(rows, labels)
    assert_type(quadratic_covariance.predict_proba(rows), NDArray[np.float64])
    for cls in (LinearRule, QuadraticRule):
        binary = cls().fit(rows[codes < 2], labels[codes < 2])
        assert binary.decision_function(rows[:5]).shape == (5,)

    if TYPE_CHECKING:
        LinearRule(solver="bad")  # type: ignore[arg-type]
        LinearRule(n_components=1.5)  # type: ignore[arg-type]
        LinearRule(covariance_estimator="bad")  # type: ignore[arg-type]
        LinearRule().fit(rows)  # type: ignore[call-arg]
        LinearRule().fit_transform(rows)  # type: ignore[call-arg]
        linear.transform()  # type: ignore[call-arg]
        QuadraticRule(solver="lsqr")  # type: ignore[arg-type]
        QuadraticRule(reg_param="bad")  # type: ignore[arg-type]
        QuadraticRule().fit(rows)  # type: ignore[call-arg]


if __name__ == "__main__":
    check()
