"""Ordered jobs for independent estimators and named ensemble members."""
from collections import deque
from itertools import islice
from numbers import Integral
import os
from time import perf_counter

import numpy as np

from ._base import _input_names, _not_fitted, _tags_of, _Transformer


def _workers(n_jobs):
    """Default to serial execution; negative values count back from all CPUs."""
    if n_jobs is None:
        return 1
    if not isinstance(n_jobs, Integral) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer or None")
    jobs = int(n_jobs)
    return jobs if jobs > 0 else max(1, (os.cpu_count() or 1) + 1 + jobs)


def _ordered_map(func, items, workers, *, count=None):
    """Limit both worker threads and outstanding jobs, including lazy class pairs."""
    workers = min(workers, len(items) if count is None else count)
    if workers <= 1:
        return list(map(func, items))
    from concurrent.futures import ThreadPoolExecutor

    # Executor.map eagerly queues every pair on Python 3.10–3.13. Keep a
    # window in declaration order and publish results only after all succeed.
    it = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(func, item) for item in islice(it, workers))
        results = []
        for item in it:
            results.append(pending.popleft().result())
            pending.append(pool.submit(func, item))
        results.extend(future.result() for future in pending)
    return results


class _NamedEstimators(dict):
    """Support both mapping and attribute lookup without importing sklearn."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _EnsembleMembers(_Transformer):
    @property
    def named_estimators(self):
        return _NamedEstimators(self.estimators)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            inputs = [_tags_of(est).input_tags for _, est in self.estimators if est != "drop"]
        except (AttributeError, TypeError, ValueError):
            return tags  # Invalid member configurations are diagnosed at fit.
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        tags.input_tags.allow_nan = all(t.allow_nan for t in inputs)
        return tags

    def _validate_members(self):
        if not isinstance(self.estimators, (list, tuple)) or not self.estimators:
            raise ValueError("Expected a nonempty list of (name, estimator) pairs")
        active = []
        names = set()
        for item in self.estimators:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Expected a (name, estimator) pair")
            name, est = item
            if not isinstance(name, str) or "__" in name or name in names or name in self._params:
                raise ValueError(f"Duplicate or invalid estimator name: {name!r}")
            names.add(name)
            if est != "drop":
                active.append((name, est))
        if not active:
            raise ValueError("At least one estimator must be active")
        return active

    def _map_members(self, active, train, label):
        def run(item):
            start = perf_counter()
            result = train(*item)
            if self.verbose:
                print(f"[{label}] {item[0]}: {perf_counter() - start:.3f}s")
            return result

        return _ordered_map(run, active, _workers(self.n_jobs))

    def _store_members(self, active, fitted):
        named = self.named_estimators
        names = None
        for (name, _), model in zip(active, fitted):
            named[name] = model
            names = getattr(model, "feature_names_in_", names)
        self.estimators_, self.named_estimators_ = list(fitted), named
        if names is None:
            self.__dict__.pop("feature_names_in_", None)
        else:
            self.feature_names_in_ = names

    def _member_inputs(self, input_features):
        fitted = getattr(self, "feature_names_in_", None)
        if fitted is not None:
            if input_features is not None and not np.array_equal(input_features, fitted):
                raise ValueError("input_features does not match feature_names_in_")
            input_features = fitted
        return _input_names(self.n_features_in_, input_features)

    def _members(self):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        return self.estimators_
