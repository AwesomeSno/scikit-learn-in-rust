"""Gaussian classification with pooled or separate covariance matrices."""
from typing import TYPE_CHECKING, Any, Literal, TypeVar
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _Classifier, _Estimator, _integer, _Transformer
from .covariance import EmpiricalCovariance

_D = TypeVar("_D", bound="_Discriminant")
_Q = TypeVar("_Q", bound="QuadraticDiscriminantAnalysis")
_Real = float | np.integer[Any] | np.floating[Any]
_Shrinkage = _Real | Literal["auto"] | None


class _Discriminant(_Classifier):
    _params: tuple[str, ...] = (
        "solver", "shrinkage", "priors", "store_covariance", "tol", "covariance_estimator",
    )
    solver: Literal["svd", "lsqr", "eigen"]
    priors: ArrayLike | None
    store_covariance: bool | np.bool_
    tol: _Real
    classes_: NDArray[Any]
    priors_: NDArray[np.float64]
    means_: NDArray[np.float64]

    def _regularization(self):
        estimator = self.covariance_estimator
        if self.solver == "svd" and (estimator is not None or self.shrinkage is not None):
            raise ValueError("Use a covariance-based solver for shrinkage")
        if estimator is not None:
            if self.shrinkage not in (None, 0):
                raise ValueError("Specify only one of shrinkage and covariance_estimator")
            if not isinstance(estimator, EmpiricalCovariance) or estimator.assume_centered:
                raise ValueError("Expected a native empirical or shrinkage estimator with centering")
            return estimator._method, estimator.shrinkage
        if self.shrinkage is None:
            return None
        if isinstance(self.shrinkage, str):
            if self.shrinkage != "auto":
                raise ValueError("Expected shrinkage='auto' or a fraction")
            return "auto", 0.
        return "fixed", self.shrinkage

    def fit(self: _D, X: ArrayLike, y: ArrayLike) -> _D:
        x = _array(X)
        classes, labels = self._labels(y)
        priors = None if self.priors is None else _array(self.priors)
        if priors is not None and abs(priors.sum() - 1.) > 1e-5:
            warnings.warn("Priors do not sum to 1; renormalizing", stacklevel=2)
        k = getattr(self, "n_components", None)
        if k is not None:
            k = _integer(k, "n_components", 1)
        reg = getattr(self, "reg_param", None)
        settings = (self.solver, k, reg, self.store_covariance, self.tol)
        try:
            model = _native.GaussianRule(x, labels, settings, priors, self._regularization())
        except ValueError as exc:
            if "not full rank" in str(exc) or "is singular" in str(exc):
                raise np.linalg.LinAlgError(str(exc)) from exc
            raise
        for key in ("scalings_", "explained_variance_ratio_", "xbar_", "covariance_"):
            self.__dict__.pop(key, None)
        self.__dict__.update(model.attributes())
        self.classes_ = classes
        if reg is None:
            # LDA's SVD can retain fewer axes than the requested limit. LSQR
            # still exposes the fitted limit for naming, but has no projection.
            limit = min(x.shape[1], len(classes) - 1) if k is None else k
            self._n_features_out = (
                min(limit, self.scalings_.shape[1])  # type: ignore[attr-defined]
                if hasattr(self, "scalings_") else limit
            )
        return self._store(model, x)

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().scores(_array(X), "probability")

    def predict_log_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().scores(_array(X), "log")

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        scores = self._fitted().scores(_array(X), "decision")
        return scores[:, 0] if scores.shape[1] == 1 else scores


class LinearDiscriminantAnalysis(_Discriminant, _Transformer):
    """Shared covariance. SVD and eigen solvers also learn a supervised projection."""
    _params = _Discriminant._params + ("n_components",)
    covariance_: NDArray[np.float64]
    coef_: NDArray[np.float64]
    intercept_: NDArray[np.float64]
    scalings_: NDArray[np.float64]
    explained_variance_ratio_: NDArray[np.float64]
    xbar_: NDArray[np.float64]

    def __init__(self, solver: Literal["svd", "lsqr", "eigen"] = "svd",
                 shrinkage: _Shrinkage = None, priors: ArrayLike | None = None,
                 n_components: int | np.integer[Any] | None = None,
                 store_covariance: bool | np.bool_ = False, tol: _Real = 1e-4,
                 covariance_estimator: EmpiricalCovariance | None = None) -> None:
        self.solver = solver
        self.shrinkage = shrinkage
        self.priors = priors
        self.n_components = n_components
        self.store_covariance = store_covariance
        self.tol = tol
        self.covariance_estimator = covariance_estimator

    if TYPE_CHECKING:
        def fit_transform(self, X: ArrayLike, y: ArrayLike) -> NDArray[np.float64]: ...  # type: ignore[override]

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        if self.solver == "lsqr":
            raise NotImplementedError("Use 'svd' or 'eigen' for a discriminant projection")
        return self._fitted().scores(_array(X), "transform")

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Name discriminant coordinates in projection order."""
        self._fitted()
        return self._prefixed_names(input_features, self._n_features_out)


class QuadraticDiscriminantAnalysis(_Discriminant, _Estimator):
    """Class-specific covariance with SVD regularization or eigen shrinkage."""
    _params = _Discriminant._params + ("reg_param",)
    covariance_: list[NDArray[np.float64]]
    scalings_: list[NDArray[np.float64]]
    rotations_: list[NDArray[np.float64]]

    def __init__(self, *, solver: Literal["svd", "eigen"] = "svd",
                 shrinkage: _Shrinkage = None, priors: ArrayLike | None = None,
                 reg_param: _Real = 0., store_covariance: bool | np.bool_ = False,
                 tol: _Real = 1e-4,
                 covariance_estimator: EmpiricalCovariance | None = None) -> None:
        self.solver = solver
        self.shrinkage = shrinkage
        self.priors = priors
        self.reg_param = reg_param
        self.store_covariance = store_covariance
        self.tol = tol
        self.covariance_estimator = covariance_estimator

    def fit(self: _Q, X: ArrayLike, y: ArrayLike) -> _Q:
        if self.reg_param is None:
            raise ValueError("Expected reg_param in [0, 1]")
        return super().fit(X, y)
