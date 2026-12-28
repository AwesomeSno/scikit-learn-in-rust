"""Inverse checks for target transformers preserve fit state and sklearn behavior."""
import warnings

import numpy as np
import pytest
from sklearn import compose, linear_model, preprocessing
from sklearn.base import BaseEstimator, TransformerMixin, clone

import sklearn_rust as rust


def twice(x):
    return x * 2


def identity(x):
    return x


def inverse_warnings(model, x, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    return [str(w.message) for w in caught if "not strictly inverse" in str(w.message)]


@pytest.mark.parametrize("outer", [True, False, np.bool_(True)])
@pytest.mark.parametrize("target", ["vector", "matrix"])
def test_callable_round_trip_and_disabled_check_match_reference(outer, target):
    x = np.arange(24.).reshape(12, 2)
    y = 1. + x[:, 0]
    if target == "matrix":
        y = np.c_[y, y * 3.]
    actual = rust.TransformedTargetRegressor(rust.Ridge(), func=twice, inverse_func=identity,
                                            check_inverse=outer)
    expected = compose.TransformedTargetRegressor(linear_model.Ridge(), func=twice,
                                                   inverse_func=identity, check_inverse=outer)
    a, b = inverse_warnings(actual, x, y), inverse_warnings(expected, x, y)
    assert len(a) == len(b) == (2 if outer else 0)
    assert actual.get_params(deep=False)["check_inverse"] == expected.get_params(deep=False)["check_inverse"]
    assert clone(actual).get_params(deep=False)["check_inverse"] == outer
    assert actual.set_params(check_inverse=False).check_inverse is False
    np.testing.assert_allclose(actual.predict(x), expected.predict(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.parametrize("inner", [True, False])
def test_transformer_check_and_outer_check_are_independent(outer, inner):
    x = np.arange(24.).reshape(12, 2)
    y = 1. + x[:, 0]
    a = rust.FunctionTransformer(twice, identity, check_inverse=inner)
    b = preprocessing.FunctionTransformer(twice, identity, check_inverse=inner)
    actual = rust.TransformedTargetRegressor(rust.Ridge(), transformer=a, check_inverse=outer)
    expected = compose.TransformedTargetRegressor(linear_model.Ridge(), transformer=b, check_inverse=outer)
    warnings_a = inverse_warnings(actual, x, y)
    warnings_b = inverse_warnings(expected, x, y)
    assert len(warnings_a) == len(warnings_b) == int(inner) + int(outer)
    np.testing.assert_allclose(actual.predict(x), expected.predict(x), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("outer", [True, False])
def test_outer_check_samples_like_reference_without_extra_calls_when_disabled(outer):
    events = []

    class Trace(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            events.append(("transform", len(X)))
            return X * 2

        def inverse_transform(self, X):
            events.append(("inverse", len(X)))
            return X / 2

    x = np.arange(46.).reshape(23, 2)
    y = x[:, 0] + 1
    expected = compose.TransformedTargetRegressor(linear_model.Ridge(), transformer=Trace(), check_inverse=outer)
    actual = rust.TransformedTargetRegressor(rust.Ridge(), transformer=Trace(), check_inverse=outer)
    expected.fit(x, y)
    reference = events[:]
    events.clear()
    actual.fit(x, y)
    assert events == reference
    assert reference == ([('transform', 12), ('inverse', 12), ('transform', 23)] if outer
                         else [('transform', 23)])


@pytest.mark.parametrize("invalid", [None, 0, 1, "yes"])
def test_invalid_check_parameter_does_not_replace_a_fitted_pair(invalid):
    x = np.arange(12.).reshape(6, 2)
    y = x[:, 0] + 1
    model = rust.TransformedTargetRegressor(rust.Ridge()).fit(x, y)
    before, pair = model.predict(x), (model.regressor_, model.transformer_)
    with pytest.raises((ValueError, TypeError)):
        model.set_params(check_inverse=invalid).fit(x, y)
    assert model.regressor_ is pair[0] and model.transformer_ is pair[1]
    np.testing.assert_array_equal(model.predict(x), before)


def test_failed_round_trip_does_not_publish_partial_refit():
    class Broken(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return X

        def inverse_transform(self, X):
            raise ValueError("inverse failed")

    x = np.arange(12.).reshape(6, 2)
    y = x[:, 0] + 1
    model = rust.TransformedTargetRegressor(rust.Ridge()).fit(x, y)
    before, pair = model.predict(x), (model.regressor_, model.transformer_)
    model.set_params(transformer=Broken(), check_inverse=True)
    with pytest.raises(ValueError, match="inverse failed"):
        model.fit(x, y)
    assert model.regressor_ is pair[0] and model.transformer_ is pair[1]
    np.testing.assert_array_equal(model.predict(x), before)
