"""Search progress compared with scikit-learn's single-score searches."""
import pickle
import re
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from joblib.logger import short_format_time
from sklearn import model_selection as reference
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import FitFailedWarning

import sklearn_rust as rust


class MeanRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, bias=0, fail=False):
        self.bias = bias
        self.fail = fail

    def fit(self, X, y):
        if self.fail:
            raise ValueError("controlled fit failure")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_ + self.bias)


X = np.arange(20.).reshape(10, 2)
Y = X[:, 0] / 2


def make_search(module, kind, space, **options):
    if kind == "GridSearchCV":
        return module.GridSearchCV(MeanRegressor(), space, **options)
    return module.RandomizedSearchCV(
        MeanRegressor(), space, n_iter=2, random_state=11, **options
    )


def without_time(output):
    return re.sub(r"total time=\s*\d+\.\d+(?:s|min)", "total time=<elapsed>", output)


def score_or_fail(estimator, X, y):
    if estimator.bias:
        raise RuntimeError("controlled scoring failure")
    return -float(np.mean((estimator.predict(X) - y) ** 2))


@pytest.mark.parametrize("seconds", [0., .04, 1.25, 59.9, 60., 60.1, 3600.])
@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_elapsed_format_matches_reference(seconds, platform, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "platform", platform)
    assert rust.model_selection._search_duration(seconds) == short_format_time(seconds)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("verbose", [0, 1, 2, 3, 10])
@pytest.mark.parametrize("train_scores", [False, True])
def test_serial_progress_matches_reference(kind, verbose, train_scores, capsys):
    options = dict(cv=2, n_jobs=1, refit=False, verbose=verbose,
                   return_train_score=train_scores)
    expected = make_search(reference, kind, {"bias": [0, 2]}, **options).fit(X, Y)
    reference_output = capsys.readouterr().out
    actual = make_search(rust, kind, {"bias": [0, 2]}, **options).fit(X, Y)
    output = capsys.readouterr().out
    assert without_time(output) == without_time(reference_output)
    assert actual.cv_results_["params"] == expected.cv_results_["params"]
    for key in ("split0_test_score", "split1_test_score", "mean_test_score", "rank_test_score"):
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key])
    if train_scores:
        for key in ("split0_train_score", "split1_train_score", "mean_train_score"):
            assert_allclose(actual.cv_results_[key], expected.cv_results_[key])


@pytest.mark.parametrize("space", [{}, {"fail": [False], "bias": [2, 0]}])
def test_empty_and_unsorted_parameter_descriptions_match_reference(space, capsys):
    outputs = []
    for module in (reference, rust):
        module.GridSearchCV(MeanRegressor(), space, cv=2, n_jobs=1, refit=False,
                            verbose=10).fit(X, Y)
        outputs.append(capsys.readouterr().out)
    assert without_time(outputs[0]) == without_time(outputs[1])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("verbose", [3, 10])
@pytest.mark.parametrize("error_score", [-123., np.nan])
@pytest.mark.parametrize("train_scores", [False, True])
def test_failed_folds_report_fallback_scores(kind, verbose, error_score, train_scores, capsys):
    options = dict(cv=2, n_jobs=1, refit=False, verbose=verbose, error_score=error_score,
                   return_train_score=train_scores)
    output = []
    results = []
    for module in (reference, rust):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            model = make_search(module, kind, {"fail": [False, True]}, **options).fit(X, Y)
        assert sum(isinstance(item.message, FitFailedWarning) for item in recorded) == 1
        output.append(capsys.readouterr().out)
        results.append(model.cv_results_)
    assert without_time(output[0]) == without_time(output[1])
    assert_allclose(results[0]["mean_test_score"], results[1]["mean_test_score"], equal_nan=True)
    if train_scores:
        assert_allclose(results[0]["mean_train_score"], results[1]["mean_train_score"],
                        equal_nan=True)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_scoring_failures_report_the_fallback(kind, capsys):
    options = dict(cv=2, n_jobs=1, refit=False, verbose=3, error_score=-17.,
                   return_train_score=True, scoring=score_or_fail)
    outputs, results = [], []
    for module in (reference, rust):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            model = make_search(module, kind, {"bias": [0, 2]}, **options).fit(X, Y)
        assert any("Scoring failed" in str(item.message) for item in recorded)
        outputs.append(capsys.readouterr().out)
        results.append(model.cv_results_)
    assert without_time(outputs[0]) == without_time(outputs[1])
    assert_allclose(results[0]["mean_test_score"], results[1]["mean_test_score"])
    assert_allclose(results[0]["mean_train_score"], results[1]["mean_train_score"])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_raise_logs_start_but_not_completion_for_failed_fit(kind, capsys):
    for module in (reference, rust):
        model = make_search(module, kind, {"fail": [True]}, cv=2, n_jobs=1,
                            refit=False, verbose=10, error_score="raise")
        with pytest.raises(ValueError, match="controlled fit failure"):
            model.fit(X, Y)
        output = capsys.readouterr().out
        assert output.startswith("Fitting 2 folds for each of 1 candidates, totalling 2 fits\n")
        assert "START fail=True" in output
        assert "] END " not in output


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_parallel_progress_does_not_change_results(kind, capsys):
    options = dict(cv=2, refit=False, return_train_score=True)
    serial = make_search(rust, kind, {"bias": [0, 2]}, n_jobs=1, **options).fit(X, Y)
    assert capsys.readouterr().out == ""
    parallel = make_search(rust, kind, {"bias": [0, 2]}, n_jobs=2, verbose=10, **options).fit(X, Y)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Fitting 2 folds for each of 2 candidates, totalling 4 fits"
    starts = [line for line in lines[1:] if "] START " in line]
    ends = [line for line in lines[1:] if "] END " in line]
    assert len(starts) == len(ends) == 4
    for candidate in (1, 2):
        for fold in (1, 2):
            prefix = f"[CV {fold}/2; {candidate}/2]"
            assert sum(line.startswith(prefix) for line in starts) == 1
            assert sum(line.startswith(prefix) for line in ends) == 1
    assert serial.cv_results_["params"] == parallel.cv_results_["params"]
    for key in ("split0_test_score", "split1_test_score", "mean_train_score", "rank_test_score"):
        assert_array_equal(serial.cv_results_[key], parallel.cv_results_[key])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("value", [-1, np.int64(-1), 1.5, np.float64(2), None, "2"])
def test_invalid_verbosity_preserves_fitted_state(kind, value, capsys):
    model = make_search(rust, kind, {"bias": [0, 2]}, cv=2).fit(X, Y)
    prediction, fitted = model.predict(X), model.best_estimator_
    model.set_params(verbose=value)
    with pytest.raises(ValueError, match="verbose"):
        model.fit(X, Y)
    assert model.best_estimator_ is fitted
    assert_array_equal(model.predict(X), prediction)
    assert capsys.readouterr().out == ""
    expected = make_search(reference, kind, {"bias": [0, 2]}, cv=2, verbose=value)
    with pytest.raises(ValueError):
        expected.fit(X, Y)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("value", [False, True, np.bool_(True), np.int64(1)])
def test_valid_verbosity_clones_and_old_instances_default_to_silent(kind, value, capsys):
    model = make_search(rust, kind, {"bias": [0, 2]}, cv=2, verbose=value)
    assert clone(model).get_params(deep=False)["verbose"] == value
    model.fit(X, Y)
    assert bool(capsys.readouterr().out) == bool(value)
    del model.verbose  # Earlier pickles did not contain this parameter.
    assert model.verbose == 0
    assert clone(model).verbose == 0
    restored = pickle.loads(pickle.dumps(model))
    assert restored.verbose == 0
    restored.fit(X, Y)
    assert capsys.readouterr().out == ""
