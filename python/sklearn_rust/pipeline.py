"""Pipeline and FeatureUnion estimators."""
import copy
from time import perf_counter
from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_Estimator, _estimator_type_of, _feature_block, _fit_transform, _fresh_estimator,
                    _input_names, _not_fitted, _pairwise_input_of, _stack_blocks, _stack_names,
                    _tags_of, _transform_names, _wrapped_is_fitted)
from ._members import _ordered_map, _workers
from ._row_types import _DenseOrCSR


_PipelineT = TypeVar("_PipelineT", bound="Pipeline")
_FeatureUnionT = TypeVar("_FeatureUnionT", bound="FeatureUnion")


def _final_method(method):
    """Expose only supported calls, retaining the method name used by scorers."""
    name = method.__name__

    def get(self):
        if not self.steps:
            raise AttributeError(f"An empty pipeline has no {name}")
        final = self.steps[-1][1]
        if name in ("transform", "fit_transform") and (
            final in (None, "passthrough") or hasattr(final, "transform")
        ):
            # Without a combined call we can fit, then transform.
            return method.__get__(self)
        if not hasattr(final, name):
            raise AttributeError(f"The final estimator has no {name}")
        return method.__get__(self)

    return property(get, doc=method.__doc__)


class Pipeline(_Estimator):
    """Apply transforms and a final estimator in sequence.

    Pass fit arguments to a named step, e.g. ``ridge__sample_weight=w``.
    A separate ``score(..., sample_weight=v)`` weights only the final score.
    """
    _params = ("steps",)

    def __init__(self, steps):
        self.steps = steps

    @property
    def _estimator_type(self):
        return _estimator_type_of(self.steps[-1][1]) if self.steps else None

    def _first_active(self):
        return next((step for _, step in self.steps if step not in (None, "passthrough")), None)

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self._first_active())

    @property
    def _removes_nan(self):
        return any(getattr(step, "_removes_nan", False) for _, step in self.steps)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        inputs = [_tags_of(step).input_tags for step in steps]
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        if inputs:
            # The vectorizer consumes documents even if its output is CSR.
            tags.input_tags.string = inputs[0].string
            tags.input_tags.dict = inputs[0].dict
            tags.input_tags.two_d_array = inputs[0].two_d_array
            tags.input_tags.three_d_array = inputs[0].three_d_array
            # A scaler can preserve NaNs. Only stop checking at a step that
            # actually removes them, including a nested imputation pipeline.
            for step, capabilities in zip(steps, inputs):
                tags.input_tags.allow_nan = capabilities.allow_nan
                if not capabilities.allow_nan or getattr(step, "_removes_nan", False):
                    break
        final = self.steps[-1][1] if self.steps else None
        if final is not None and final != "passthrough":
            last = _tags_of(final)
            tags.target_tags.multi_output = last.target_tags.multi_output
            tags.transformer_tags = copy.deepcopy(last.transformer_tags)
            tags.classifier_tags = copy.deepcopy(last.classifier_tags)
            tags.regressor_tags = copy.deepcopy(last.regressor_tags)
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        for _, step in reversed(self.steps):
            if step is not None and step != "passthrough":
                return _wrapped_is_fitted(step)
        return True

    @property
    def classes_(self):
        """Labels in the final classifier's probability-column order."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no classes_")
        return self.steps[-1][1].classes_

    # Unlike estimators that use _store, a pipeline delegates its width and cannot set it.
    @property
    def n_features_in_(self) -> int:  # type: ignore[override]
        """Input width before the first transformation."""
        return self._first_active().n_features_in_

    @property
    def feature_names_in_(self):
        return self._first_active().feature_names_in_

    @property
    def named_steps(self):
        return dict(self.steps)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Pass each step's output names to the next transformer."""
        names = input_features
        for name, step in self.steps:
            if step is not None and step != "passthrough":
                names = _transform_names(name, step, names)
        if names is None:
            raise ValueError("Provide input_features for an all-passthrough pipeline")
        return np.asarray(names, dtype=object)

    def _route_fit_params(self, fit_params):
        if not self.steps:
            raise ValueError("Cannot fit an empty pipeline")
        routed = {}
        for name, _ in self.steps:
            if (not isinstance(name, str) or not name or "__" in name
                    or name in self._params or name in routed):
                raise ValueError(f"Invalid or duplicate step name: {name!r}")
            routed[name] = {}
        steps = self.named_steps
        for key, value in fit_params.items():
            name, _, param = key.partition("__")
            if not param:
                raise ValueError(f"Use step__parameter for fit arguments, got {key!r}")
            if name not in steps or steps[name] in (None, "passthrough"):
                raise ValueError(f"Unknown or disabled step for {key!r}")
            routed[name][param] = value
        # Validate nested destinations before an outer prefix can be refitted.
        for name, params in routed.items():
            if params and isinstance(steps[name], Pipeline):
                steps[name]._route_fit_params(params)
        return routed

    def _fit_transform_steps(self, X, y, fit_params):
        routed = self._route_fit_params(fit_params)
        Xt = X
        for name, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = _fit_transform(step, Xt, y, **routed[name])
        return Xt, routed[self.steps[-1][0]]

    def fit(self: _PipelineT, X: Any, y: Any = None, **fit_params: Any) -> _PipelineT:
        Xt, params = self._fit_transform_steps(X, y, fit_params)
        final = self.steps[-1][1]
        if final is not None and final != "passthrough":
            final.fit(Xt, y, **params)
        return self

    def _transform_prefix(self, X):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.transform(Xt)
        return Xt

    @_final_method
    def predict(self, X):
        return self.steps[-1][1].predict(self._transform_prefix(X))

    @_final_method
    def predict_proba(self, X):
        return self.steps[-1][1].predict_proba(self._transform_prefix(X))

    @_final_method
    def predict_log_proba(self, X):
        return self.steps[-1][1].predict_log_proba(self._transform_prefix(X))

    @_final_method
    def decision_function(self, X):
        return self.steps[-1][1].decision_function(self._transform_prefix(X))

    @_final_method
    def transform(self, X):
        Xt = self._transform_prefix(X)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.transform(Xt)

    @_final_method
    def fit_transform(self, X, y=None, **fit_params):
        Xt, params = self._fit_transform_steps(X, y, fit_params)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else _fit_transform(final, Xt, y, **params)

    @_final_method
    def score(self, X, y=None, sample_weight=None):
        params = {} if sample_weight is None else {"sample_weight": sample_weight}
        return self.steps[-1][1].score(self._transform_prefix(X), y, **params)


class FeatureUnion(_Estimator):
    """Concatenate weighted branches, using CSR when any branch is sparse.

    The default is serial and fits the supplied transformers in place.
    ``n_jobs`` bounds concurrent branch fits and transforms. Parallel fits
    copy estimator templates, respecting their clone hooks; frozen steps can
    remain shared. Parallel branches also receive independent input copies,
    so a mutating transformer cannot change another branch's input. Fitted
    parallel branches replace their templates only after every branch succeeds.
    """
    _params = ("transformer_list", "n_jobs", "transformer_weights", "verbose",
               "verbose_feature_names_out")
    verbose_feature_names_out = True
    n_jobs: int | np.integer[Any] | None = None
    verbose = False

    def __init__(self, transformer_list: list[tuple[str, Any]], *,
                 n_jobs: int | np.integer[Any] | None = None,
                 transformer_weights: dict[str, float] | None = None,
                 verbose: bool = False, verbose_feature_names_out: bool = True) -> None:
        self.transformer_list = transformer_list
        self.n_jobs = n_jobs
        self.transformer_weights = transformer_weights
        self.verbose = verbose
        self.verbose_feature_names_out = verbose_feature_names_out

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            tags.input_tags.sparse = all(
                trans == "passthrough" or _tags_of(trans).input_tags.sparse
                for _, trans in self._active_branches()
            )
        except (AttributeError, TypeError, ValueError):
            tags.input_tags.sparse = False
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return all(trans == "passthrough" or _wrapped_is_fitted(trans)
                   for _, trans in self._active_branches())

    def _active_branches(self):
        return ((name, trans) for name, trans in self.transformer_list if trans not in (None, "drop"))

    def _plan(self):
        workers = _workers(self.n_jobs)
        if not isinstance(self.verbose, (bool, np.bool_)):
            raise ValueError("verbose must be a Boolean")
        if not isinstance(self.verbose_feature_names_out, (bool, np.bool_)):
            raise ValueError("verbose_feature_names_out must be a Boolean")
        if self.transformer_weights is not None and not isinstance(self.transformer_weights, dict):
            raise ValueError("transformer_weights must be a dictionary or None")
        branches = list(self.transformer_list)
        names = set()
        for item in branches:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("Expected a (name, transformer) pair")
            name, trans = item
            if not isinstance(name, str) or not name or "__" in name or name in names or name in self._params:
                raise ValueError(f"Duplicate or invalid transformer name: {name!r}")
            names.add(name)
            if trans in (None, "drop", "passthrough"):
                continue
            if not hasattr(trans, "transform") or not (hasattr(trans, "fit") or hasattr(trans, "fit_transform")):
                raise TypeError(f"Transformer {name!r} must implement fit and transform")
        if self.transformer_weights and self.transformer_weights.keys() - names:
            raise ValueError("transformer_weights contains a name outside transformer_list")
        active = [(i, name, trans) for i, (name, trans) in enumerate(branches)
                  if trans not in (None, "drop")]
        return branches, active, workers

    @staticmethod
    def _width(X, branches):
        # A union of text or dictionary vectorizers may have no input width.
        for _, trans in branches:
            if trans in (None, "drop"):
                continue
            if trans == "passthrough":
                return _feature_block(X).shape[1]
            if hasattr(trans, "n_features_in_"):
                return trans.n_features_in_
        return None

    def _publish(self, branches, X):
        width = self._width(X, branches)
        self.transformer_list = branches
        if width is None:
            self.__dict__.pop("n_features_in_", None)
        else:
            self.n_features_in_ = width

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Concatenate branch names, prefixing each with its branch by default."""
        blocks = []
        for name, trans in self._active_branches():
            if trans == "passthrough":
                if not hasattr(self, "n_features_in_"):
                    raise _not_fitted()
                out = _input_names(self.n_features_in_, input_features)
            else:
                out = _transform_names(name, trans, input_features)
            blocks.append((name, out))
        return _stack_names(blocks, bool(self.verbose_feature_names_out))

    def _weighted(self, name, arr):
        if self.transformer_weights and name in self.transformer_weights:
            return arr * self.transformer_weights[name]
        return arr

    def fit(self: _FeatureUnionT, X: Any, y: Any = None, **fit_params: Any) -> _FeatureUnionT:
        branches, active, workers = self._plan()

        def train(item):
            i, name, trans = item
            start = perf_counter()
            if trans != "passthrough":
                x, target = (copy.deepcopy(X), copy.deepcopy(y)) if workers > 1 else (X, y)
                trans = (_fresh_estimator(trans) if workers > 1 else trans).fit(x, target, **fit_params)
            if self.verbose:
                print(f"[FeatureUnion] Processing {name}, total={perf_counter() - start:.3f}s")
            return i, name, trans

        for i, name, trans in _ordered_map(train, active, workers):
            branches[i] = (name, trans)
        self._publish(branches, X)
        return self

    def _combine(self, X, active, workers, apply):
        def transform(item):
            _, name, trans = item
            x = copy.deepcopy(X) if workers > 1 else X
            out = x if trans == "passthrough" else apply(trans, x)
            return self._weighted(name, _feature_block(out))

        blocks = _ordered_map(transform, active, workers)
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        return _stack_blocks(blocks, rows)

    def transform(self, X: Any) -> _DenseOrCSR:
        _, active, workers = self._plan()
        return self._combine(X, active, workers, lambda trans, x: trans.transform(x))

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> _DenseOrCSR:
        branches, active, workers = self._plan()

        def train(item):
            i, name, trans = item
            start = perf_counter()
            x, target = (copy.deepcopy(X), copy.deepcopy(y)) if workers > 1 else (X, y)
            if trans == "passthrough":
                out = x
            else:
                trans = _fresh_estimator(trans) if workers > 1 else trans
                out = _fit_transform(trans, x, target, **fit_params)
            block = self._weighted(name, _feature_block(out))
            if self.verbose:
                print(f"[FeatureUnion] Processing {name}, total={perf_counter() - start:.3f}s")
            return i, name, trans, block

        fitted = _ordered_map(train, active, workers)
        for i, name, trans, _ in fitted:
            branches[i] = (name, trans)
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        result = _stack_blocks([block for _, _, _, block in fitted], rows)
        self._publish(branches, X)
        return result
