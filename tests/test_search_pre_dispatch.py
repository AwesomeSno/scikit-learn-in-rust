"""Search dispatch windows compared with scikit-learn and joblib."""
import pickle
import random
import sys
from threading import Barrier, Event, Lock, Thread

import joblib
import numpy as np
import pytest
from joblib._utils import eval_expr
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import model_selection as reference
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor

import sklearn_rust as rust


X = np.arange(20.).reshape(10, 2)
Y = X[:, 0] / 2


def make_search(module, kind, **options):
    if kind == "GridSearchCV":
        return module.GridSearchCV(DummyRegressor(), {"strategy": ["mean", "median"]}, **options)
    return module.RandomizedSearchCV(
        DummyRegressor(), {"strategy": ["mean", "median"]},
        n_iter=2, random_state=11, **options
    )


@pytest.mark.parametrize("workers", [2, 3, 4])
@pytest.mark.parametrize("expression", [
    "n_jobs", "2*n_jobs", "n_jobs + 1", "(5*n_jobs)//2", "3*n_jobs/2",
    "2**3", "9%n_jobs", "30-n_jobs", "-(-n_jobs)", "1.5*n_jobs",
])
def test_dispatch_expressions_match_joblib(expression, workers):
    from sklearn_rust.model_selection import _dispatch_window

    expected = int(eval_expr(expression.replace("n_jobs", str(workers))))
    if expected < 1:
        with pytest.raises(ValueError):
            _dispatch_window(expression, workers, 100)
    else:
        assert _dispatch_window(expression, workers, 100) == min(expected, 100)
    assert _dispatch_window("all", workers, 7) == 7


@pytest.mark.parametrize("workers", [2, 3, 4])
def test_small_generated_expressions_match_joblib(workers):
    from sklearn_rust.model_selection import _dispatch_window

    rng = random.Random(167)

    def expression(depth):
        if depth == 0:
            return rng.choice(("n_jobs", "0", "1", "2", "3", "4", "5"))
        left = expression(depth - 1)
        op = rng.choice(("+", "-", "*", "/", "//", "%", "**"))
        right = expression(depth - 1)
        return f"({left}{op}{right})"

    accepted = rejected = 0
    for _ in range(400):
        text = expression(2)
        try:
            expected = int(eval_expr(text.replace("n_jobs", str(workers))))
            if expected < 1:
                raise ValueError("empty dispatch")
        except (TypeError, ValueError, OverflowError):
            with pytest.raises(ValueError):
                _dispatch_window(text, workers, 100)
            rejected += 1
        else:
            assert _dispatch_window(text, workers, 100) == min(expected, 100)
            accepted += 1
    assert accepted > 20 and rejected > 20


@pytest.mark.parametrize("expression", [
    "__import__('os')", "n_jobs.__class__", "[1]*2", "invalid", "n_jobs/0",
    "0", "-1", "1000001", "2**(10**6)", "1" * 31,
])
def test_parallel_expressions_reject_invalid_or_unbounded_arithmetic(expression):
    from sklearn_rust.model_selection import _dispatch_window

    with pytest.raises(ValueError):
        _dispatch_window(expression, 2, 10)


def test_unrepresentable_integer_is_ignored_only_in_serial():
    from sklearn_rust.model_selection import _dispatch_window

    assert _dispatch_window(sys.maxsize + 1, 1, 10) == 1
    with pytest.raises(ValueError):
        _dispatch_window(sys.maxsize + 1, 2, 10)


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("dispatch", [1, 2, True, np.int64(2), "n_jobs", "2*n_jobs",
                                      "3*n_jobs/2", "all"])
def test_dispatch_preserves_reference_scores(kind, workers, dispatch):
    options = dict(cv=2, n_jobs=workers, pre_dispatch=dispatch, return_train_score=True)
    with joblib.parallel_backend("threading"):
        expected = make_search(reference, kind, **options).fit(X, Y)
    actual = make_search(rust, kind, **options).fit(X, Y)
    assert actual.cv_results_["params"] == expected.cv_results_["params"]
    for key in ("split0_test_score", "split1_test_score", "mean_test_score",
                "mean_train_score", "rank_test_score"):
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key])
    assert_array_equal(actual.predict(X), expected.predict(X))


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_expression_uses_requested_workers_before_task_count_cap(kind):
    extra = {} if kind == "GridSearchCV" else {"n_iter": 1, "random_state": 11}
    options = dict(cv=2, n_jobs=4, pre_dispatch="n_jobs/3", **extra)
    with joblib.parallel_backend("threading"):
        expected = getattr(reference, kind)(DummyRegressor(), {"strategy": ["mean"]},
                                            **options).fit(X, Y)
    actual = getattr(rust, kind)(DummyRegressor(), {"strategy": ["mean"]}, **options).fit(X, Y)
    assert_allclose(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"])


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("workers,dispatch,valid", [
    (1, 0, True), (1, -1, True), (1, False, True), (1, "invalid", True),
    (1, "0", True), (1, "-1", True), (1, "n_jobs/0", True),
    (2, 0, False), (2, -1, False), (2, False, False), (2, "invalid", False),
    (1, None, False), (2, None, False), (1, 1.5, False), (2, 1.5, False),
    (1, np.bool_(True), False), (2, np.bool_(True), False),
])
def test_serial_bypass_and_invalid_values_match_reference(kind, workers, dispatch, valid):
    options = dict(cv=2, n_jobs=workers, pre_dispatch=dispatch)
    with joblib.parallel_backend("threading"):
        expected = make_search(reference, kind, **options)
        if valid:
            expected.fit(X, Y)
        else:
            with pytest.raises(ValueError):
                expected.fit(X, Y)
    actual = make_search(rust, kind, **options)
    if valid:
        actual.fit(X, Y)
        assert_allclose(actual.predict(X), expected.predict(X))
    else:
        with pytest.raises(ValueError, match="pre_dispatch"):
            actual.fit(X, Y)


@pytest.mark.parametrize("window", [1, 3])
def test_ordered_window_does_not_consume_past_the_dispatch_bound(window):
    from sklearn_rust.model_selection import _search_ordered

    entered = Barrier(min(window, 2) + 1, timeout=10)
    release = Event()
    dispatched = Event()
    consumed, result, errors = [], [], []

    def tasks():
        for i in range(8):
            consumed.append(i)
            if i + 1 == window:
                dispatched.set()
            yield i

    def work(i):
        if i < min(window, 2):
            entered.wait()
            if not release.wait(10):
                raise RuntimeError("test release timed out")
        return i

    def run():
        try:
            result.extend(_search_ordered(work, tasks(), 2, window))
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=run)
    thread.start()
    try:
        entered.wait()
        assert dispatched.wait(10)
        assert consumed == list(range(window))
    finally:
        release.set()
        thread.join(15)
    assert not thread.is_alive()
    assert not errors
    assert result == list(range(8))


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("module", [reference, rust], ids=["reference", "port"])
@pytest.mark.parametrize("dispatch", [1, 2])
def test_dispatch_controls_initial_parallel_fits(kind, module, dispatch):
    first, second, release, lock = Event(), Event(), Event(), Lock()
    started, errors = [], []

    class Gated(RegressorMixin, BaseEstimator):
        def __init__(self, bias=0):
            self.bias = bias

        def fit(self, X, y):
            with lock:
                started.append(self.bias)
                first.set()
                if len(started) >= 2:
                    second.set()
            if not release.wait(10):
                raise RuntimeError("test release timed out")
            return self

        def predict(self, X):
            return np.full(len(X), self.bias)

    options = dict(cv=2, n_jobs=2, pre_dispatch=dispatch, refit=False)
    if kind == "GridSearchCV":
        model = module.GridSearchCV(Gated(), {"bias": [0, 1]}, **options)
    else:
        model = module.RandomizedSearchCV(Gated(), {"bias": [0, 1]}, n_iter=2,
                                          random_state=11, **options)

    def run():
        try:
            with joblib.parallel_backend("threading"):
                model.fit(X, Y)
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=run)
    thread.start()
    try:
        assert first.wait(10)
        assert second.wait(.25 if dispatch == 1 else 10) is (dispatch == 2)
    finally:
        release.set()
        thread.join(15)
    assert not thread.is_alive()
    assert not errors
    assert len(started) == 4


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_one_pending_job_keeps_verbose_progress(kind, capsys):
    model = make_search(rust, kind, cv=2, n_jobs=2, pre_dispatch=1,
                        verbose=10, refit=False).fit(X, Y)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Fitting 2 folds for each of 2 candidates, totalling 4 fits"
    assert sum("] START " in line for line in lines[1:]) == 4
    assert sum("] END " in line for line in lines[1:]) == 4
    assert len(model.cv_results_["params"]) == 2


@pytest.mark.parametrize("kind", ["GridSearchCV", "RandomizedSearchCV"])
def test_older_instances_and_invalid_refits_preserve_state(kind):
    model = make_search(rust, kind, cv=2, n_jobs=2, pre_dispatch=1).fit(X, Y)
    assert clone(model).pre_dispatch == 1
    predicted, fitted = model.predict(X), model.best_estimator_
    model.set_params(pre_dispatch="invalid")
    with pytest.raises(ValueError, match="pre_dispatch"):
        model.fit(X, Y)
    assert model.best_estimator_ is fitted
    assert_array_equal(model.predict(X), predicted)
    del model.pre_dispatch
    assert model.pre_dispatch == "2*n_jobs"
    assert clone(model).pre_dispatch == "2*n_jobs"
    restored = pickle.loads(pickle.dumps(model))
    assert restored.pre_dispatch == "2*n_jobs"
    restored.fit(X, Y)
    assert_array_equal(restored.predict(X), predicted)


def test_invalid_type_does_not_consume_random_state():
    stream = np.random.RandomState(17)
    before = stream.get_state()
    model = rust.RandomizedSearchCV(
        DummyRegressor(), {"strategy": ["mean", "median"]}, cv=2, n_iter=1,
        random_state=stream, n_jobs=2, pre_dispatch=None
    )
    with pytest.raises(ValueError, match="pre_dispatch"):
        model.fit(X, Y)
    after = stream.get_state()
    assert before[0] == after[0]
    assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
