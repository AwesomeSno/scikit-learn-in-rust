"""Independent fits may finish in any order, but predictions depend on their positions."""
import inspect
from threading import Barrier, Event, get_ident

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn import multiclass, multioutput
from sklearn.base import clone

import sklearn_rust as rust
from sklearn_rust import _members


NAMES = ["OneVsRestClassifier", "OneVsOneClassifier", "OutputCodeClassifier",
         "MultiOutputRegressor", "MultiOutputClassifier"]


def example(name):
    x = np.random.default_rng(167).integers(-3, 4, size=(72, 5)).astype(float)
    y = np.arange(len(x)) % 3
    if name == "MultiOutputRegressor":
        return rust.Ridge(), x, np.c_[x[:, 1], -x[:, 2], y], {}
    if name == "MultiOutputClassifier":
        y = np.c_[y + 10, y == 1]
    opts = {"random_state": 0} if name == "OutputCodeClassifier" else {}
    return rust.LogisticRegression(max_iter=500), x, y, opts


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("as_sparse", [False, True])
def test_independent_jobs_keep_class_pair_bit_and_column_order(name, as_sparse):
    template, x, y, opts = example(name)
    cls = getattr(rust, name)
    ref = getattr(multioutput if name.startswith("Multi") else multiclass, name)

    def signature(factory):
        return [(p.name, p.kind, p.default) for p in inspect.signature(factory).parameters.values()]

    assert signature(cls) == signature(ref)
    if as_sparse:
        x = sparse.coo_array(x)
    serial = cls(template, **opts).fit(x, y)
    assert serial.n_jobs is None
    for jobs in (1, np.int64(2), -1, -2, 20):
        model = clone(serial).set_params(n_jobs=jobs)
        assert model.get_params(deep=False)["n_jobs"] == jobs
        assert not hasattr(model, "estimators_")
        model.fit(x, y)
        assert_array_equal(model.predict(x), serial.predict(x))
        for actual, expected in zip(model.estimators_, serial.estimators_, strict=True):
            assert actual is not expected
            assert_array_equal(actual.predict(x), expected.predict(x))
        if name == "OutputCodeClassifier":
            assert_array_equal(model.code_book_, serial.code_book_)
            assert np.any(np.ptp(model.code_book_, axis=0) == 0)
        if name == "OneVsOneClassifier":
            assert_array_equal(model.decision_function(x), serial.decision_function(x))
        if name in ("OneVsRestClassifier", "MultiOutputClassifier"):
            for p, q in zip(model.predict_proba(x), serial.predict_proba(x), strict=True):
                assert_array_equal(p, q)
    assert not hasattr(template, "n_features_in_")


def test_multioutput_overlaps_both_fit_and_predict_and_restores_column_order():
    # Require two live workers. Complete the second column first without a
    # timing threshold or a sleep that can fail on a busy machine.
    start = Barrier(2, timeout=10)
    second_fit, second_prediction = Event(), Event()
    caller = get_ident()

    class Column:
        def fit(self, x, y):
            self.value = y[0]
            self.worker = get_ident()
            start.wait()
            if self.value == 1:
                assert second_fit.wait(10)
            else:
                second_fit.set()
            return self

        def predict(self, x):
            assert get_ident() != caller
            start.wait()
            if self.value == 1:
                assert second_prediction.wait(10)
            else:
                second_prediction.set()
            return np.full(len(x), self.value)

    x = np.eye(4)
    y = np.tile([1., 2.], (4, 1))
    model = rust.MultiOutputRegressor(Column(), n_jobs=2).fit(x, y)
    assert len({m.worker for m in model.estimators_} | {caller}) == 3
    assert_array_equal(model.predict(x), y)


def test_job_limits_and_lazy_pairs(monkeypatch):
    monkeypatch.setattr(_members.os, "cpu_count", lambda: 4)
    assert [_members._workers(n) for n in (None, 1, -1, -2, -99, 9)] == [1, 1, 4, 3, 1, 9]
    caller = get_ident()
    assert _members._ordered_map(lambda _: get_ident(), [1], 8) == [caller]
    assert _members._ordered_map(lambda _: get_ident(), [1, 2], 1) == [caller, caller]
    consumed = []

    def pairs():
        for pair in range(1000):
            consumed.append(pair)
            yield pair

    def fail_first(pair):
        if pair == 0:
            raise RuntimeError("pair failed")
        return pair

    with pytest.raises(RuntimeError, match="pair failed"):
        _members._ordered_map(fail_first, pairs(), 2, count=1000)
    assert len(consumed) <= 3


@pytest.mark.parametrize("name", NAMES)
def test_bad_job_count_or_worker_failure_keeps_the_previous_fit(name):
    template, x, y, opts = example(name)
    model = getattr(rust, name)(template, n_jobs=2, **opts).fit(x, y)
    fitted, predicted = model.estimators_, model.predict(x)
    for bad in (0, 2., "2", np.bool_(True)):
        with pytest.raises(ValueError, match="n_jobs"):
            model.set_params(n_jobs=bad).fit(x, y)
    model.set_params(n_jobs=2)

    class Broken:
        def fit(self, X, y):
            raise RuntimeError("failed in worker")

        def decision_function(self, X):
            raise AssertionError("rejected model used for inference")

    with pytest.raises(RuntimeError, match="failed in worker"):
        model.set_params(estimator=Broken()).fit(x, y + 100)
    assert model.estimators_ is fitted
    assert_array_equal(model.predict(x), predicted)


def test_invalid_jobs_do_not_consume_code_book_draws():
    stream, control = np.random.RandomState(8), np.random.RandomState(8)
    inner, x, y, _ = example("OutputCodeClassifier")
    model = rust.OutputCodeClassifier(inner, random_state=stream, n_jobs=0)
    with pytest.raises(ValueError, match="n_jobs"):
        model.fit(x, y)
    model.set_params(n_jobs=2).fit(x, y)
    assert_array_equal(model.code_book_, np.where(control.uniform(size=(3, 4)) > .5, 1., -1.))
    assert stream.uniform() == control.uniform()


def test_one_vs_rest_progress_stream_and_validation(capsys):
    inner, x, y, _ = example("OneVsRestClassifier")
    model = rust.OneVsRestClassifier(inner, n_jobs=2).fit(x, y)
    assert capsys.readouterr() == ("", "")
    for value in (True, np.bool_(True), 49, 50):
        model.set_params(verbose=value).fit(x, y)
        out, err = capsys.readouterr()
        messages, silent = (out, err) if value >= 50 else (err, out)
        assert silent == ""
        for k in (1, 2, 3):
            assert messages.count(f"fitted class {k} of 3") == 1
    for invalid in (-1, .5, "yes", None):
        with pytest.raises(ValueError, match="verbose"):
            model.set_params(verbose=invalid).fit(x, y)
