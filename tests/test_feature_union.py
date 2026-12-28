"""Parallel union branches retain values, ordering and independent state."""
from threading import Barrier, Event, get_ident
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import BaseEstimator, clone, get_tags
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import FeatureUnion as Reference
from sklearn.utils.validation import check_is_fitted

import sklearn_rust as rust


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.coo_matrix])
@pytest.mark.parametrize("jobs", [None, 1, 2, -1, -2])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_weighted_branch_order_names_and_sparse_match_reference(storage, jobs, method):
    rng = np.random.default_rng(167)
    x = rng.integers(0, 5, size=(32, 4)).astype(float)
    query = rng.integers(0, 5, size=(11, 4)).astype(float)
    weights = {"scale": -.5, "raw": 2., "max": 1.5}

    def model(lib, cls, **options):
        return cls([
            ("scale", lib.StandardScaler(with_mean=False)),
            ("unused", "drop"),
            ("raw", "passthrough"),
            ("max", lib.MaxAbsScaler()),
        ], transformer_weights=weights.copy(), **options)

    actual = model(rust, rust.FeatureUnion, n_jobs=jobs)
    expected = model(preprocessing, Reference)
    values = getattr(actual, method)(storage(x))
    reference = getattr(expected, method)(storage(x))
    if method == "fit_transform":
        if sparse.issparse(values):
            assert values.format == reference.format == "csr"
            values, reference = values.toarray(), reference.toarray()
        assert_allclose(values, reference, rtol=1e-13, atol=1e-13)
    result, wanted = actual.transform(storage(query)), expected.transform(storage(query))
    if sparse.issparse(result):
        assert result.format == wanted.format == "csr"
        result, wanted = result.toarray(), wanted.toarray()
    assert_allclose(result, wanted, rtol=1e-13, atol=1e-13)
    names = ["one", "two", "three", "four"]
    assert_array_equal(actual.get_feature_names_out(names), expected.get_feature_names_out(names))
    actual.set_params(transformer_weights={"scale": .25, "raw": -3., "max": 0.})
    expected.set_params(transformer_weights={"scale": .25, "raw": -3., "max": 0.})
    a, b = actual.transform(storage(query)), expected.transform(storage(query))
    if sparse.issparse(a):
        a, b = a.toarray(), b.toarray()
    assert_allclose(a, b, rtol=1e-13, atol=1e-13)


def test_sparse_tag_follows_the_current_branches_and_passthrough():
    model = rust.FeatureUnion([("raw", "passthrough"), ("drop", "drop")])
    assert get_tags(model).input_tags.sparse
    model.set_params(transformer_list=[("scale", rust.StandardScaler(with_mean=False))])
    assert get_tags(model).input_tags.sparse
    model.set_params(scale__with_mean=True)
    assert not get_tags(model).input_tags.sparse
    model.set_params(scale__with_mean=False)
    assert get_tags(model).input_tags.sparse
    x = sparse.coo_array([[0., 2.], [3., 0.], [1., 5.]])
    assert model.fit_transform(x).format == "csr"


def test_fitted_status_follows_branches_even_without_an_input_width():
    model = rust.FeatureUnion([("text", rust.CountVectorizer())])
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
    model.fit(["rain", "sun"])
    assert not hasattr(model, "n_features_in_")
    check_is_fitted(model)
    frozen = rust.FrozenEstimator(model)
    assert_array_equal(frozen.fit(["new"]).transform(["rain"]), model.transform(["rain"]))
    with pytest.raises(NotFittedError):
        check_is_fitted(clone(model))


def test_upstream_sparse_checks_run_without_changing_estimator_inventory():
    # Importing estimator_checks enables experimental searches in scikit-learn.
    script = """
from sklearn.utils.estimator_checks import (
    check_estimator_sparse_array, check_estimator_sparse_matrix, check_estimator_sparse_tag,
)
from sklearn_rust import FeatureUnion, MaxAbsScaler, StandardScaler

for model in [
    FeatureUnion([("scale", StandardScaler(with_mean=False)), ("raw", "passthrough")], n_jobs=2),
    FeatureUnion([("scale", MaxAbsScaler())]),
    FeatureUnion([("scale", StandardScaler())]),
]:
    for check in (check_estimator_sparse_array, check_estimator_sparse_matrix, check_estimator_sparse_tag):
        check("FeatureUnion", model)
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=90)


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_shared_template_is_fitted_independently(method):
    template = rust.StandardScaler()
    model = rust.FeatureUnion([("left", template), ("right", template)], n_jobs=2)
    x = np.arange(20.).reshape(10, 2)
    getattr(model, method)(x)
    left, right = (trans for _, trans in model.transformer_list)
    assert left is not right and left is not template and right is not template
    assert not hasattr(template, "mean_")
    assert_allclose(model.transform(x), np.hstack([left.transform(x), right.transform(x)]))


@pytest.mark.parametrize("jobs", [None, 1])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_serial_fit_preserves_the_supplied_transformer_identity(jobs, method):
    x = np.arange(20.).reshape(10, 2)
    template, reference = rust.StandardScaler(), preprocessing.StandardScaler()
    model = rust.FeatureUnion([("left", template), ("right", template)], n_jobs=jobs)
    expected = Reference([("left", reference), ("right", reference)], n_jobs=jobs)
    getattr(model, method)(x)
    getattr(expected, method)(x)
    assert model.transformer_list[0][1] is model.transformer_list[1][1] is template
    assert expected.transformer_list[0][1] is expected.transformer_list[1][1] is reference
    assert_array_equal(template.mean_, reference.mean_)
    assert_allclose(model.transform(x), expected.transform(x))


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_parallel_setting_copies_even_a_single_active_transformer(method):
    template = rust.StandardScaler()
    model = rust.FeatureUnion([("only", template)], n_jobs=2)
    getattr(model, method)(np.arange(20.).reshape(10, 2))
    assert model.transformer_list[0][1] is not template
    assert not hasattr(template, "mean_")


@pytest.mark.parametrize("jobs", [None, 1])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_failed_serial_refit_retains_in_place_side_effects_like_reference(jobs, method):
    class Branch(BaseEstimator):
        def __init__(self):
            self.fail = False

        def fit(self, X, y=None):
            if self.fail:
                raise ValueError("branch failed")
            self.value_ = float(np.mean(X))
            return self

        def transform(self, X):
            return np.full((len(X), 1), self.value_)

    x = np.arange(12.).reshape(6, 2)
    for union in (rust.FeatureUnion, Reference):
        first, second = Branch(), Branch()
        model = union([("first", first), ("second", second)], n_jobs=jobs).fit(x)
        original = first.value_
        second.fail = True
        with pytest.raises(ValueError, match="branch failed"):
            getattr(model, method)(x + 100.)
        assert model.transformer_list[0][1] is first
        assert model.transformer_list[1][1] is second
        assert first.value_ == original + 100.
        assert second.value_ == original
        check_is_fitted(model)
        assert_array_equal(model.transform(x), [[original + 100., original]] * len(x))


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_single_parallel_branch_cannot_mutate_caller_inputs(method):
    class Mutate:
        def fit(self, X, y=None):
            X[:] = -1
            y[:] = -2
            return self

        def transform(self, X):
            X[:] = -3
            return X

    x = np.arange(12.).reshape(6, 2)
    y = np.arange(6.)
    original_x, original_y = x.copy(), y.copy()
    model = rust.FeatureUnion([("only", Mutate())], n_jobs=2)
    getattr(model, method)(x, y)
    assert_array_equal(x, original_x)
    assert_array_equal(y, original_y)
    model.transform(x)
    assert_array_equal(x, original_x)


@pytest.mark.parametrize("jobs", [None, 1, 2])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_frozen_branch_preserves_original_model_and_identity(jobs, method):
    x = np.arange(12.).reshape(6, 2)
    inner = rust.StandardScaler().fit(x)
    frozen = rust.FrozenEstimator(inner)
    model = rust.FeatureUnion([("frozen", frozen)], n_jobs=jobs)
    getattr(model, method)(x + 100.)
    assert model.transformer_list[0][1] is frozen
    assert frozen.estimator is inner
    assert_array_equal(inner.mean_, [5., 6.])
    assert_allclose(model.transform(x), inner.transform(x))
    check_is_fitted(model)


@pytest.mark.parametrize("jobs", [None, 1, 2])
@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_fit_arguments_reach_each_branch(jobs, method):
    class Branch:
        def fit(self, X, y=None, *, marker):
            self.marker = marker
            return self

        def transform(self, X):
            return np.full((len(X), 1), self.marker)

    x = np.arange(12.).reshape(6, 2)
    for union in (rust.FeatureUnion, Reference):
        model = union([("first", Branch()), ("second", Branch())], n_jobs=jobs)
        getattr(model, method)(x, marker=7)
        assert_array_equal(model.transform(x), [[7, 7]] * len(x))


def test_parallel_jobs_overlap_and_keep_branch_order():
    start, response = Barrier(2, timeout=12), Barrier(2, timeout=12)
    second_fit, second_transform = Event(), Event()
    caller = get_ident()

    class Branch:
        def __init__(self, value):
            self.value = value

        def fit(self, X, y=None):
            self.worker = get_ident()
            assert self.worker != caller
            start.wait()
            if self.value == 1:
                assert second_fit.wait(10)
            else:
                second_fit.set()
            return self

        def transform(self, X):
            assert get_ident() != caller
            response.wait()
            if self.value == 1:
                assert second_transform.wait(10)
            else:
                second_transform.set()
            return np.full((len(X), 1), self.value)

    model = rust.FeatureUnion([("first", Branch(1)), ("second", Branch(2))], n_jobs=2)
    model.fit(np.zeros((3, 2)))
    assert len({t.worker for _, t in model.transformer_list} | {caller}) == 3
    assert_array_equal(model.transform(np.zeros((3, 2))), [[1., 2.]] * 3)


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_failed_refit_does_not_publish_partial_fitted_branches(method):
    class Branch:
        def __init__(self, fail=False):
            self.fail = fail

        def fit(self, X, y=None):
            if self.fail:
                raise ValueError("branch failed")
            self.value = float(np.mean(X))
            return self

        def transform(self, X):
            return np.full((len(X), 1), self.value)

    x = np.arange(8.).reshape(4, 2)
    model = rust.FeatureUnion([("a", Branch()), ("b", Branch())], n_jobs=2).fit(x)
    before = model.transform(x)
    state = [trans for _, trans in model.transformer_list]
    state[1].fail = True
    with pytest.raises(ValueError, match="branch failed"):
        getattr(model, method)(x + 100.)
    assert all(trans is saved for (_, trans), saved in zip(model.transformer_list, state))
    assert_array_equal(model.transform(x), before)


def test_parallel_branches_get_independent_mutable_inputs_and_targets():
    class Mutate:
        def fit(self, X, y=None):
            y[:] = -100
            return self

        def transform(self, X):
            X *= 2
            return X

    class Read:
        def fit(self, X, y=None):
            self.targets = y.copy()
            return self

        def transform(self, X):
            return X

    x = np.arange(12.).reshape(6, 2)
    y = np.arange(6.)
    original_x, original_y = x.copy(), y.copy()
    model = rust.FeatureUnion([("mutate", Mutate()), ("read", Read())], n_jobs=2)
    assert_array_equal(model.fit_transform(x, y), np.hstack((2 * original_x, original_x)))
    assert_array_equal(model.transformer_list[1][1].targets, original_y)
    assert_array_equal(model.transform(x), np.hstack((2 * original_x, original_x)))
    assert_array_equal(x, original_x)
    assert_array_equal(y, original_y)


def test_validation_and_progress_report(capsys):
    model = rust.FeatureUnion([("keep", rust.MaxAbsScaler()), ("raw", "passthrough")],
                              n_jobs=2, verbose=True)
    fresh = clone(model)
    assert fresh.n_jobs == model.n_jobs and fresh.verbose is model.verbose
    assert [name for name, _ in fresh.transformer_list] == ["keep", "raw"]
    model.fit([[1., 3.], [2., 0.]])
    text = capsys.readouterr().out
    assert "[FeatureUnion] Processing keep" in text
    assert "[FeatureUnion] Processing raw" in text
    for options in ({"n_jobs": 0}, {"n_jobs": "two"}, {"verbose": "yes"},
                    {"transformer_weights": {"missing": 2.}},
                    {"transformer_list": [("x", "drop"), ("x", "passthrough")]}):
        with pytest.raises((ValueError, TypeError)):
            clone(model).set_params(**options).fit([[1., 3.], [2., 0.]])
