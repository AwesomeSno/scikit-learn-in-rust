"""Strict downstream types for isotonic regression on Python 3.10 and later."""
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

from sklearn_rust import IsotonicRegression


class CalibrationCurve(IsotonicRegression):
    pass


def check() -> None:
    x = np.asarray([0., 1., 2., 3., 4., 5.])
    y = np.asarray([2., 1., 2., 2.8, 2.4, 4.])
    weights = np.asarray([1., 2., 1., 1., 1., 1.])
    model = assert_type(
        CalibrationCurve(y_min=np.float32(0), y_max=np.int64(5), increasing="auto",
                         out_of_bounds="clip").fit(x, y, sample_weight=weights),
        CalibrationCurve,
    )
    assert_type(model.increasing_, bool)
    assert_type(model.X_thresholds_, NDArray[np.float64])
    assert_type(model.y_thresholds_, NDArray[np.float64])
    assert_type(model.X_min_, float)
    assert_type(model.X_max_, float)
    assert_type(model.predict(x), NDArray[np.float64])
    assert_type(model.transform(x), NDArray[np.float64])
    assert_type(model.score(x, y, sample_weight=weights), float)
    assert_type(model.get_feature_names_out(), NDArray[np.object_])
    fitted = assert_type(
        CalibrationCurve(out_of_bounds="clip").fit_transform(x, y, sample_weight=weights),
        NDArray[np.float64],
    )
    assert fitted.shape == x.shape
    np.testing.assert_array_equal(model.predict(x), model.transform(x))
    descending = assert_type(CalibrationCurve(increasing=np.bool_(False)).fit(x, y), CalibrationCurve)
    assert not descending.increasing_

    if TYPE_CHECKING:
        CalibrationCurve(increasing="up")  # type: ignore[arg-type]
        CalibrationCurve(out_of_bounds="extend")  # type: ignore[arg-type]
        CalibrationCurve(y_min="low")  # type: ignore[arg-type]
        CalibrationCurve().fit(x)  # type: ignore[call-arg]
        CalibrationCurve().fit_transform(x)  # type: ignore[call-arg]
        CalibrationCurve().predict()  # type: ignore[call-arg]


if __name__ == "__main__":
    check()
