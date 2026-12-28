"""Kernel ridge for dense, CSR and precomputed kernel matrices."""
from typing import Any, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native, metrics
from ._base import _array, _features, _integer, _Estimator, _weight_vector
from ._row_types import _CSR, _Rows

_KernelRidge = TypeVar("_KernelRidge", bound="KernelRidge")


class KernelRidge(_Estimator):
    """Fit in kernel space and project held-out observations in bounded blocks."""
    _estimator_type = "regressor"
    _sparse_input = True
    _pairwise_input = property(lambda self: self.kernel == "precomputed")
    _requires_y = True
    _target_multi_output = True
    _params = ("alpha", "kernel", "gamma", "degree", "coef0")
    dual_coef_: NDArray[np.float64]
    X_fit_: NDArray[np.float64] | _CSR

    def __init__(self, alpha: ArrayLike = 1., *, kernel: str = "linear", gamma: float | None = None,
                 degree: int | np.integer[Any] = 3, coef0: float = 1.) -> None:
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def fit(self: _KernelRidge, X: _Rows, y: ArrayLike,
            sample_weight: ArrayLike | None = None) -> _KernelRidge:
        x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
        targets = _array(y)
        alpha = np.atleast_1d(_array(self.alpha))
        if targets.ndim not in (1, 2) or alpha.ndim != 1:
            raise ValueError("Expected vector or matrix targets and scalar or vector alpha")
        single = targets.ndim == 1
        if single:
            targets = targets[:, None]
        # sklearn sends Python floats directly to the solver, including
        # 0.0. Integer zero goes through the all-zero vector check.
        w = (sample_weight if isinstance(sample_weight, float)
             else _weight_vector(sample_weight, len(targets)))
        opts = (self.kernel, self.gamma, _integer(self.degree, "degree", 0), self.coef0)
        model = _native.DualRidge(_features(x), targets, opts, alpha.tolist(), w)
        coef = model.coefficients()
        self.dual_coef_ = coef[:, 0] if single else coef
        self.X_fit_ = cast("NDArray[np.float64] | _CSR", x)
        return self._store(model, x)

    def predict(self, X: _Rows) -> NDArray[np.float64]:
        y: NDArray[np.float64] = self._fitted().predict(_features(X))
        return y[:, 0] if self.dual_coef_.ndim == 1 else y

    def score(self, X: _Rows, y: ArrayLike) -> float:
        actual, pred = _array(y), self.predict(X)
        if actual.shape != pred.shape:
            raise ValueError("Mismatched target shape")
        if actual.ndim == 1:
            return metrics.r2_score(actual, pred)
        return float(np.mean([metrics.r2_score(a, b) for a, b in zip(actual.T, pred.T)]))
