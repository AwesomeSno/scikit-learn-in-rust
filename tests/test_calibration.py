"""Compare calibrated probabilities with the same base models and held-out rows."""
import inspect
from threading import Barrier, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV as Reference
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import get_tags

import sklearn_rust as rust


def test_sigmoid_on_identical_logistic_folds():
    x = np.array([-3., -2., -1., 1., 2., 3.] * 2)[:, None]
    y = np.array((["no"] * 3 + ["yes"] * 3) * 2)
    q = np.array([[-2.5], [0.], [2.5]])
    model = rust.CalibratedClassifierCV(LogisticRegression(), cv=2).fit(x, y)
    ref = Reference(LogisticRegression(), cv=2).fit(x, y)
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.predict_proba(q), ref.predict_proba(q), rtol=0, atol=1e-6)
    assert_array_equal(model.predict(q), ref.predict(q))


@pytest.mark.parametrize("base", [LogisticRegression(), KNeighborsClassifier(5), RidgeClassifier()])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_multiclass_columns_and_normalization(base, method):
    rng = np.random.default_rng(220)
    x = rng.normal(size=(153, 3))
    y = np.array(["pear", "apple", "lime"])[(x + rng.normal(size=x.shape)).argmax(axis=1)]
    q = rng.normal(size=(37, 3))
    model = rust.CalibratedClassifierCV(base, cv=3, method=method).fit(x, y)
    ref = Reference(base, cv=3, method=method).fit(x, y)
    assert not hasattr(base, "classes_")
    assert_array_equal(model.classes_, ref.classes_)
    p = model.predict_proba(q)
    assert_allclose(p.sum(axis=1), 1., rtol=0, atol=1e-14)
    # Different optimizers: the pin stops at a 1e-6 gradient, Rust at 1e-10.
    # Compare probabilities to the native reference test's absolute tolerance.
    assert_allclose(p, ref.predict_proba(q), rtol=0, atol=1e-6 if method == "sigmoid" else 1e-12)
    assert_array_equal(model.predict(q), ref.predict(q))


class _ReportedProbability(ClassifierMixin, BaseEstimator):
    def __init__(self, reverse=False):
        self.reverse = reverse

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, X):
        p = np.column_stack([1. - X[:, 0], X[:, 0]])
        return p[:, ::-1] if self.reverse else p

    def decision_function(self, X):
        raise AssertionError("1.10 prefers predict_proba when both responses exist")


@pytest.mark.parametrize("reverse", [False, True])
def test_platt_targets_use_only_held_out_counts_and_probability_log_odds(reverse):
    # Two examples per class on the holdout give Platt targets 1/4 and 3/4.
    # Those equal the reported probabilities, so the correct map is the
    # identity even between the two knots. Training counts would change it.
    x = np.array([.9, .1, .25, .75, .25, .75])[:, None]
    y = np.array([11, 37] * 3)
    cv = [([0, 1], [2, 3, 4, 5])]
    q = np.array([[.1], [.35], [.6], [.9]])
    model = rust.CalibratedClassifierCV(_ReportedProbability(reverse), cv=cv).fit(x, y)
    assert_allclose(model.predict_proba(q)[:, 1], q[:, 0], rtol=0, atol=1e-8)
    assert_array_equal(model.predict(q), [11, 11, 37, 37])


def test_invalid_calibration_folds_leave_the_previous_model_usable():
    x = np.arange(8.)[:, None]
    y = np.array(["a", "b"] * 4)
    base = rust.LogisticRegression().fit(x, y[::-1])
    original = base.predict_proba(x)
    model = rust.CalibratedClassifierCV(base, cv=2).fit(x, y)
    before = model.predict_proba(x)
    for cv, message in [
        ([], "at least one"),
        ([([0, 2, 4, 6], [1, 3])], "every class"),
        ([([0, 1, 2, 3], [3, 4])], "disjoint"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.set_params(cv=cv).fit(x, y)
        assert_array_equal(model.predict_proba(x), before)
    assert_array_equal(base.predict_proba(x), original)


@pytest.mark.parametrize("ensemble", [True, False, "auto"])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
@pytest.mark.parametrize("base", [LogisticRegression(), RidgeClassifier(solver="lsqr")])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_sparse_held_out_probabilities_match_reference(ensemble, method, base, n_classes):
    rng = np.random.default_rng(162)
    data = rng.normal(size=(156, 6))
    data[abs(data) < .55] = 0.
    x, q = data[:132], data[132:]
    y = np.array(["b", "a", "d"])[(x[:, :n_classes] + rng.normal(size=(132, n_classes))).argmax(1)]
    folds = list(GroupKFold(3).split(x, y, np.arange(len(y)) // 4))
    options = dict(estimator=base, method=method, cv=folds[::-1], ensemble=ensemble)
    ref = Reference(**options).fit(sparse.csr_matrix(x), y)
    expected = ref.predict_proba(q)
    serial = rust.CalibratedClassifierCV(**options).fit(sparse.coo_array(x), y)
    fitted = clone(serial).set_params(n_jobs=np.int64(2)).fit(sparse.csc_matrix(x), y)
    assert len(fitted.calibrated_classifiers_) == (1 if ensemble is False else 3)
    assert_array_equal(fitted.classes_, ref.classes_)
    for query in (q, sparse.csr_array(q), sparse.coo_matrix(q)):
        p = fitted.predict_proba(query)
        assert_array_equal(p, serial.predict_proba(query))
        assert_allclose(p, expected, rtol=0, atol=1e-6 if method == "sigmoid" else 1e-12)
        assert_allclose(p.sum(1), 1., atol=1e-14, rtol=0)
        assert_array_equal(fitted.predict(query), ref.predict(q))
    assert not hasattr(base, "classes_")


def test_pooled_scores_keep_original_rows_and_exclude_their_entire_group(monkeypatch):
    x = sparse.csr_matrix(np.c_[np.arange(1, 13), [.25, .75] * 6])
    y = np.array(["no", "yes"] * 6)
    groups = np.repeat([9, 7, 4, 11], [2, 4, 2, 4])
    fits, held = [], []
    barrier = Barrier(2, timeout=10)
    caller = get_ident()

    class Check:
        def fit(self, X, y):
            assert X.format == "csr"
            self.classes_ = np.unique(y)
            self.ids = X.data[::2].astype(int) - 1
            if len(y) < 12:
                barrier.wait()
            fits.append((self.ids, get_ident()))
            return self

        def predict_proba(self, X):
            assert X.format == "csr"
            ids = X.data[::2].astype(int) - 1
            if len(self.ids) < 12:
                assert not set(groups[self.ids]).intersection(groups[ids])
                held.extend(ids)
            p = X.data[1::2]
            return np.c_[1 - p, p]

    def fail(*args, **kwargs):
        pytest.fail("expanded calibration features")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail)
    monkeypatch.setattr(sparse.csr_matrix, "todense", fail)
    model = rust.CalibratedClassifierCV(Check(), cv=GroupKFold(2), n_jobs=2, ensemble=False)
    model.fit(x, y, groups=groups)
    assert len(fits) == 3
    assert len({fits[0][1], fits[1][1], caller}) == 3 and fits[2][1] == caller
    assert_array_equal(fits[2][0], np.arange(len(y)))
    assert_array_equal(sorted(held), np.arange(len(y)))
    # Platt targets for six positives and six negatives across both folds.
    assert_allclose(model.predict_proba(x)[:, 1], [.125, .875] * 6, atol=1e-8, rtol=0)


@pytest.mark.parametrize("wrapper", [FrozenEstimator, rust.FrozenEstimator])
def test_auto_pools_fresh_calibration_data_without_retraining_a_frozen_estimator(wrapper):
    rng = np.random.default_rng(167)
    x = rng.normal(size=(120, 4))
    y = np.where(x[:, 1] + rng.normal(size=120) > 0, "b", "a")
    base = LogisticRegression().fit(x[:60], y[:60])
    before = base.coef_.copy()
    held, labels = sparse.csr_matrix(x[60:]), y[60:]
    ref = Reference(FrozenEstimator(base), cv=3).fit(held, labels)
    fixed = wrapper(base)
    model = rust.CalibratedClassifierCV(fixed, cv=3).fit(held, labels)
    assert len(model.calibrated_classifiers_) == 1
    assert model.calibrated_classifiers_[0][0] is fixed
    assert_allclose(model.predict_proba(x), ref.predict_proba(x), atol=1e-6, rtol=0)
    assert len(model.set_params(ensemble=True).fit(held, labels).calibrated_classifiers_) == 3
    assert_array_equal(base.coef_, before)


def test_calibration_parameters_sparse_default_and_invalid_refits():
    def signature(cls):
        return [(p.name, p.default, p.kind) for p in inspect.signature(cls).parameters.values()]

    assert signature(rust.CalibratedClassifierCV) == signature(Reference)
    x = np.arange(12.)[:, None]
    y = np.array(["a", "b"] * 6)
    model = rust.CalibratedClassifierCV(cv=2, ensemble=False)
    assert get_tags(model).input_tags.sparse
    model.fit(sparse.csr_array(x), y)
    state = model.calibrated_classifiers_
    before = model.predict_proba(x)
    assert_allclose(before, clone(model).fit(x, y).predict_proba(sparse.csc_array(x)), atol=1e-10)
    with pytest.raises(ValueError, match="features"):
        model.predict(sparse.csr_matrix((2, 2)))
    for bad in (1, "off", None, [True]):
        with pytest.raises(ValueError, match="ensemble"):
            model.set_params(ensemble=bad).fit(x, y)
    with pytest.raises(ValueError, match="n_jobs"):
        model.set_params(ensemble=False, n_jobs=0).fit(x, y)

    class Broken:
        def fit(self, X, y):
            raise RuntimeError("unexpected fold")

    model.set_params(estimator=Broken(), n_jobs=2)
    a = np.arange(12) < 6
    for splits in [[(a, ~a)], [(a, ~a), (a, ~a)], [(~a, a), (a, ~a), (a, ~a)]]:
        with pytest.raises(ValueError, match="exactly once"):
            model.set_params(cv=splits).fit(x, y)
    with pytest.raises(RuntimeError, match="unexpected fold"):
        model.set_params(cv=[(a, ~a), (~a, a)]).fit(x, y)
    assert model.calibrated_classifiers_ is state
    assert_array_equal(model.predict_proba(x), before)


def test_only_publish_a_compatible_full_refit_after_pooling():
    x = np.array([.3, .9, .1, .7] * 4)[:, None]
    y = np.array(["a", "b"] * 8)
    model = rust.CalibratedClassifierCV(_ReportedProbability(), ensemble=False, cv=2).fit(x, y)
    before = model.predict_proba(x)

    class Shift(_ReportedProbability):
        def fit(self, X, y):
            super().fit(X, y)
            if len(y) == len(x):
                if self.reverse:
                    self.classes_ = self.classes_[:1]
                else:
                    self.classes_ = self.classes_[::-1]
                    self.reverse = True
            return self

    model.set_params(estimator=Shift()).fit(x, y)
    assert_array_equal(model.predict_proba(x), before)
    state = model.calibrated_classifiers_
    with pytest.raises(ValueError, match="every class"):
        model.set_params(estimator=Shift(reverse=True)).fit(x, y)
    assert state is model.calibrated_classifiers_
    assert_array_equal(model.predict_proba(x), before)
