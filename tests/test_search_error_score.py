"""Search failure handling compared with scikit-learn's single-score behavior."""
import sys
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import FitFailedWarning
from sklearn import model_selection as reference

import sklearn_rust as rust


class ToggleRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, fail=False, fail_score=False, fail_full=False):
        self.fail = fail
        self.fail_score = fail_score
        self.fail_full = fail_full

    def fit(self, X, y):
        if (self.fail is True or (self.fail == "partial" and np.asarray(X)[0, 0] < 10)
                or (self.fail_full and len(X) == 10)):
            raise ValueError("controlled fit failure")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def score_or_fail(estimator, X, y):
    if estimator.fail_score:
        raise RuntimeError("controlled scorer failure")
    return -float(np.mean((estimator.predict(X) - y) ** 2))


def invalid_score(estimator, X, y):
    return np.array([1., 2.])


def data():
    X = np.arange(20., dtype=float).reshape(10, 2)
    return X, X[:, 0] / 2.


def make_search(module, kind, estimator, space, **kwargs):
    if kind == "GridSearchCV":
        return module.GridSearchCV(estimator, space, **kwargs)
    return module.RandomizedSearchCV(estimator, space, n_iter=2, random_state=11, **kwargs)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("workers", [None, 2])
@pytest.mark.parametrize("error_score", [np.nan, -123.])
def test_partial_fit_failures_match_reference(kind, workers, error_score):
    X, y = data()
    options = dict(cv=2, refit=False, return_train_score=True, error_score=error_score)
    ours = make_search(rust, kind, ToggleRegressor(), {"fail": [False, True]},
                       n_jobs=workers, **options)
    control = make_search(reference, kind, ToggleRegressor(), {"fail": [False, True]},
                          n_jobs=1, **options)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        ours.fit(X, y)
    with warnings.catch_warnings(record=True) as reference_warnings:
        warnings.simplefilter("always")
        control.fit(X, y)
    for key in ("split0_test_score", "split1_test_score", "mean_test_score", "std_test_score",
                "split0_train_score", "split1_train_score", "mean_train_score", "std_train_score"):
        assert_allclose(ours.cv_results_[key], control.cv_results_[key], equal_nan=True)
    assert_array_equal(ours.cv_results_["rank_test_score"], control.cv_results_["rank_test_score"])
    assert ours.best_index_ == control.best_index_
    assert ours.cv_results_["params"] == control.cv_results_["params"]
    assert sum(isinstance(w.message, FitFailedWarning) for w in actual_warnings) == 1
    assert sum(isinstance(w.message, FitFailedWarning) for w in reference_warnings) == 1
    assert any(f"set to {error_score}" in str(w.message) for w in actual_warnings)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("workers", [None, 2])
def test_scorer_exceptions_use_fallback_but_invalid_results_still_raise(kind, workers):
    X, y = data()
    options = dict(cv=2, refit=False, scoring=score_or_fail,
                   error_score=-99., return_train_score=True)
    ours = make_search(rust, kind, ToggleRegressor(), {"fail_score": [False, True]},
                       n_jobs=workers, **options)
    control = make_search(reference, kind, ToggleRegressor(), {"fail_score": [False, True]}, **options)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        ours.fit(X, y)
    with warnings.catch_warnings(record=True) as reference_warnings:
        warnings.simplefilter("always")
        control.fit(X, y)
    for key in ("mean_test_score", "mean_train_score", "rank_test_score"):
        assert_allclose(ours.cv_results_[key], control.cv_results_[key])
    assert sum("Scoring failed" in str(w.message) for w in actual_warnings) == 4
    assert sum("Scoring failed" in str(w.message) for w in reference_warnings) == 4
    assert not any(isinstance(w.message, FitFailedWarning) for w in actual_warnings)
    ours.set_params(scoring=invalid_score)
    with pytest.raises(ValueError, match="scor"):
        ours.fit(X, y)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("error_score", [np.nan, -9.])
def test_one_failed_fold_matches_reference(kind, error_score):
    X, y = data()
    options = dict(cv=2, refit=False, return_train_score=True, error_score=error_score)
    ours = make_search(rust, kind, ToggleRegressor(), {"fail": [False, "partial"]}, **options)
    control = make_search(reference, kind, ToggleRegressor(), {"fail": [False, "partial"]}, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours.fit(X, y)
        control.fit(X, y)
    for key in ("split0_test_score", "split1_test_score", "mean_test_score", "std_test_score",
                "split0_train_score", "split1_train_score", "rank_test_score", "mean_score_time"):
        if key == "mean_score_time":
            assert ours.cv_results_[key][1] >= 0
        else:
            assert_allclose(ours.cv_results_[key], control.cv_results_[key], equal_nan=True)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_all_scorer_failures_are_not_fit_failures_and_raise_is_respected(kind):
    X, y = data()
    search = make_search(rust, kind, ToggleRegressor(), {"fail_score": [True, True]},
                         cv=2, refit=False, scoring=score_or_fail, error_score=-3.)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        search.fit(X, y)
    assert_allclose(search.cv_results_["mean_test_score"], [-3., -3.])
    assert not any(isinstance(w.message, FitFailedWarning) for w in observed)
    search.set_params(error_score="raise")
    with pytest.raises(RuntimeError, match="controlled scorer failure"):
        search.fit(X, y)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_default_nan_and_failed_candidate_selected_for_refit(kind):
    X, y = data()
    search = make_search(rust, kind, ToggleRegressor(), {"fail": [False, True]},
                         cv=2, refit=False)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        search.fit(X, y)
    assert np.isnan(search.cv_results_["mean_test_score"][1])
    assert any(isinstance(w.message, FitFailedWarning) for w in observed)
    search.set_params(refit=True, error_score=1e10)
    with pytest.warns(FitFailedWarning), pytest.raises(ValueError, match="controlled fit failure"):
        search.fit(X, y)


@pytest.mark.parametrize("successful_score", [-np.inf, np.inf, -1e50])
def test_failure_rank_matches_reference_for_extreme_successful_scores(successful_score):
    X, y = data()

    def score(estimator, X, y):
        return successful_score

    options = dict(cv=2, refit=False, scoring=score, error_score=np.nan)
    ours = rust.GridSearchCV(ToggleRegressor(), {"fail": [False, True]}, **options)
    control = reference.GridSearchCV(ToggleRegressor(), {"fail": [False, True]}, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours.fit(X, y)
        control.fit(X, y)
    assert_array_equal(ours.cv_results_["rank_test_score"], control.cv_results_["rank_test_score"])
    assert ours.best_index_ == control.best_index_


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_raise_and_all_fit_failures_preserve_previous_fitted_state(kind):
    X, y = data()
    search = make_search(rust, kind, ToggleRegressor(), {"fail": [False, False]},
                         cv=2, error_score="raise")
    search.fit(X, y)
    old_estimator, old_results = search.best_estimator_, search.cv_results_
    old_prediction = search.predict(X)
    key = "param_grid" if kind == "GridSearchCV" else "param_distributions"
    search.set_params(**{key: {"fail": [False, True]}})
    with pytest.raises(ValueError, match="controlled fit failure"):
        search.fit(X, y)
    assert search.best_estimator_ is old_estimator and search.cv_results_ is old_results
    assert_array_equal(search.predict(X), old_prediction)
    search.set_params(error_score=-7., **{key: {"fail": [True, True]}})
    with pytest.raises(ValueError, match=r"All the .* fits failed"):
        search.fit(X, y)
    assert search.best_estimator_ is old_estimator and search.cv_results_ is old_results
    assert_array_equal(search.predict(X), old_prediction)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_refit_errors_are_never_replaced(kind):
    X, y = data()
    search = make_search(rust, kind, ToggleRegressor(), {"fail_full": [False, False]},
                         cv=2, error_score=-7.)
    search.fit(X, y)
    old_estimator, old_results = search.best_estimator_, search.cv_results_
    old_prediction = search.predict(X)
    key = "param_grid" if kind == "GridSearchCV" else "param_distributions"
    search.set_params(**{key: {"fail_full": [True, True]}})
    with pytest.raises(ValueError, match="controlled fit failure"):
        search.fit(X, y)
    assert search.best_estimator_ is old_estimator and search.cv_results_ is old_results
    assert_array_equal(search.predict(X), old_prediction)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_error_score_parameter_validation_clone_and_legacy_default(kind):
    X, y = data()
    search = make_search(rust, kind, ToggleRegressor(), {"fail": [False, False]}, cv=2, refit=False)
    assert np.isnan(search.get_params()["error_score"])
    assert np.isnan(clone(search).get_params()["error_score"])
    del search.__dict__["error_score"]  # State serialized before this parameter existed.
    assert np.isnan(search.error_score)
    for invalid in (None, "other", 1 + 2j, [1.], np.array(1.)):
        with pytest.raises(ValueError, match="error_score"):
            search.set_params(error_score=invalid).fit(X, y)
    for valid in (True, -3, np.float32(-2), np.inf, -np.inf):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.set_params(error_score=valid).fit(X, y)


def test_invalid_error_score_does_not_consume_random_state_or_splits():
    X, y = data()
    rng, control = np.random.RandomState(21), np.random.RandomState(21)
    folds = iter([([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])])
    search = rust.RandomizedSearchCV(ToggleRegressor(), {"fail": [False, True]},
                                    n_iter=1, cv=folds, random_state=rng, error_score=None)
    with pytest.raises(ValueError, match="error_score"):
        search.fit(X, y)
    assert next(folds)[0] == [0, 1, 2, 3, 4]
    assert_array_equal(rng.rand(10), control.rand(10))


def test_unsupervised_search_uses_the_same_failure_policy():
    class Unsupervised(BaseEstimator):
        def __init__(self, fail=False):
            self.fail = fail

        def fit(self, X):
            if self.fail:
                raise ValueError("controlled fit failure")
            return self

        def score(self, X):
            return -float(np.mean(X))

    X, _ = data()
    options = dict(cv=2, refit=False, error_score=-99.)
    ours = rust.GridSearchCV(Unsupervised(), {"fail": [False, True]}, **options)
    control = reference.GridSearchCV(Unsupervised(), {"fail": [False, True]}, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours.fit(X)
        control.fit(X)
    assert_allclose(ours.cv_results_["mean_test_score"], control.cv_results_["mean_test_score"])


@pytest.mark.parametrize("workers", [None, 2])
def test_failure_fallback_keeps_weighted_fit_and_score_routing(workers):
    class Weighted(RegressorMixin, BaseEstimator):
        def __init__(self, fail=False):
            self.fail = fail

        def fit(self, X, y, sample_weight=None):
            if self.fail:
                raise ValueError("controlled fit failure")
            self.mean_ = np.average(y, weights=sample_weight)
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

        def score(self, X, y, sample_weight=None):
            return -float(np.average((self.predict(X) - y) ** 2, weights=sample_weight))

    X, y = data()
    weight = np.arange(1., 11.)
    options = dict(cv=2, refit=False, return_train_score=True, error_score=-99.)
    ours = rust.GridSearchCV(Weighted(), {"fail": [False, True]}, n_jobs=workers, **options)
    control = reference.GridSearchCV(Weighted(), {"fail": [False, True]}, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours.fit(X, y, sample_weight=weight)
        control.fit(X, y, sample_weight=weight)
    for key in ("split0_test_score", "split1_test_score", "mean_train_score", "mean_test_score"):
        assert_allclose(ours.cv_results_[key], control.cv_results_[key])


def test_missing_sklearn_uses_a_runtime_warning(monkeypatch):
    class Minimal:
        _estimator_type = "regressor"

        def __init__(self, fail=False):
            self.fail = fail

        def get_params(self, deep=True):
            return {"fail": self.fail}

        def set_params(self, **params):
            self.__dict__.update(params)
            return self

        def fit(self, X, y):
            if self.fail:
                raise ValueError("controlled fit failure")
            return self

        def predict(self, X):
            return np.zeros(len(X))

    X, y = data()
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.exceptions", None)
    scorer = lambda est, rows, target: -float(np.mean((est.predict(rows) - target) ** 2))
    with pytest.warns(RuntimeWarning, match="fits failed"):
        result = rust.GridSearchCV(Minimal(), {"fail": [False, True]}, cv=2,
                                   scoring=scorer, error_score=-99., refit=False).fit(X, y)
    assert result.cv_results_["mean_test_score"][1] == -99.
