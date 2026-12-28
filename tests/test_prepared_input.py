"""A prepared input owns its values, including when a writable alias survives."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("storage", [np.asarray, np.asfortranarray, sparse.csr_matrix, sparse.csc_array])
def test_repeated_inputs_preserve_weighted_fits_and_predictions(storage):
    rng = np.random.default_rng(749)
    x = storage(rng.integers(0, 8, (113, 11)).astype(float))
    y = np.arange(113) % 3
    w = np.arange(113) % 5
    prepared = rust.prepare_input(x)
    assert prepared.shape == x.shape
    with pytest.raises(AttributeError):
        prepared.shape = (1, 1)
    for base in (rust.LogisticRegression(max_iter=500), rust.MultinomialNB(),
                 rust.BernoulliNB(), rust.ComplementNB()):
        direct = clone(base).fit(x, y, sample_weight=w)
        reused = clone(base).fit(prepared, y, sample_weight=w)
        for method in ("predict", "predict_proba", "predict_log_proba"):
            assert_array_equal(getattr(reused, method)(prepared), getattr(direct, method)(x))
        if isinstance(base, rust.LogisticRegression):
            for attr in ("coef_", "intercept_", "n_iter_", "gradient_norm_", "loss_"):
                assert_array_equal(getattr(reused, attr), getattr(direct, attr))
        else:
            assert_array_equal(reused.feature_count_, direct.feature_count_)
        with pytest.raises(ValueError, match="features"):
            reused.predict(rust.prepare_input(np.ones((2, 3))))
    ridge = rust.Ridge().fit(x, y)
    assert_array_equal(ridge.predict(prepared), ridge.predict(x))


def test_prepared_duplicate_coordinates_are_private_and_stay_sparse():
    x = sparse.csr_matrix((np.array([100, 100, 3, 4], dtype=np.int8),
                           [2, 2, 0, 1], [0, 3, 3, 4]), shape=(3, 4))
    original = x.copy()
    prepared = rust.prepare_input(x)
    for field in ("data", "indices", "indptr"):
        assert_array_equal(getattr(x, field), getattr(original, field))
    x.data[:] = 0
    x.indices[:] = 0
    model = rust.MultinomialNB().fit(prepared, [0, 0, 1])
    assert_array_equal(model.feature_count_, [[3, 0, 200, 0], [0, 4, 0, 0]])
    assert rust.prepare_input(sparse.csr_matrix((2, 2**32))).shape == (2, 2**32)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_sparse_ridge_prediction_preserves_rows_and_rejects_bad_indices(dtype):
    model = rust.Ridge(alpha=1.).fit(np.eye(4), [4., -5., 8., 99.])
    # Repeated column 2, a stored zero, an empty row, and a nonzero intercept.
    q = sparse.csr_matrix(([3., 0., 2., -1., 4.], [2, 0, 2, 1, 3], [0, 4, 4, 5]), shape=(3, 4))
    q.indices, q.indptr = q.indices.astype(dtype), q.indptr.astype(dtype)
    original = q.copy()
    expected = np.array([-4., 26.5, 171.5])
    snapshot = rust.prepare_input(q)
    assert_array_equal(model.predict(q), expected)
    for field in ("data", "indices", "indptr"):
        assert_array_equal(getattr(q, field), getattr(original, field))
    q.data.fill(np.nan)
    assert_array_equal(model.predict(snapshot), expected)
    for call in (rust.prepare_input, model.predict):
        with pytest.raises(ValueError, match="finite"):
            call(q)
        for invalid in (-1, q.shape[1]):
            bad = sparse.csr_matrix(([1.], [0], [0, 1]), shape=(1, 4))
            bad.indices = np.array([invalid], dtype=dtype)
            bad.indptr = bad.indptr.astype(dtype)
            with pytest.raises(ValueError, match="indices"):
                call(bad)


def test_sparse_ridge_sums_in_column_order_before_adding_the_intercept():
    x = np.vstack([np.eye(3), -np.eye(3)])
    model = rust.Ridge(alpha=2.).fit(x, [9.] * 3 + [5.] * 3)
    assert_array_equal(model.coef_, np.ones(3))
    assert model.intercept_ == 7.
    # Column order determines whether the unit survives cancellation.
    # Adding the intercept first would lose it in both nonempty rows.
    large = 2.**56
    q = sparse.csr_matrix([[large, 1., -large], [large, -large, 1.], [0., 0., 0.]])
    for buf in (q.indices, q.indptr, q.data):
        buf.flags.writeable = False
    expected = q @ model.coef_ + model.intercept_
    assert_array_equal(expected, [7., 8., 7.])
    assert_array_equal(model.predict(q), expected)
    owned = rust.prepare_input(q)
    del q
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(model.predict, [owned] * 4):
            assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_short_sparse_ridge_rows_keep_signed_zeros_order_and_owned_values(dtype):
    x = np.vstack([np.eye(3), -np.eye(3)])
    model = rust.Ridge(alpha=2.).fit(x, [9.] * 3 + [5.] * 3)
    large = 2.**56
    # Empty, two- and three-entry cancellation, signed zeros, then an
    # unsorted row with duplicate entries and a stored zero.
    q = sparse.csr_matrix((
        [large, -large, large, 1., -large, large, -large, 1.,
         -0., -0., -0., -0., -0., 3., 0., 2., -1.],
        [0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 2, 2, 0, 2, 1],
        [0, 0, 2, 5, 8, 10, 13, 17],
    ), shape=(7, 3))
    q.indices, q.indptr = q.indices.astype(dtype), q.indptr.astype(dtype)
    before = [a.tobytes() for a in (q.indices, q.indptr, q.data)]
    expected = np.array([7., 7., 7., 8., 7., 7., 11.])
    owned = rust.prepare_input(q)
    assert model.predict(q).tobytes() == expected.tobytes()
    assert [a.tobytes() for a in (q.indices, q.indptr, q.data)] == before
    q.data.fill(np.inf)
    with pytest.raises(ValueError, match="finite"):
        model.predict(q)
    q.indices.fill(-1)
    del q
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(model.predict, [owned] * 16):
            assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("cls", [rust.MultinomialNB, rust.BernoulliNB, rust.ComplementNB])
@pytest.mark.parametrize("n_classes", [2, 20])
def test_sparse_reuse_for_incremental_counts_with_empty_rows(cls, n_classes):
    x = sparse.csr_matrix(([2., 3., 5., 7.], [2, 2, 1, 0], [0, 2, 2, 4] + [4] * (n_classes - 2)),
                          shape=(n_classes + 1, 4))
    y = np.arange(len(x.indptr) - 1) % n_classes
    rows = rust.prepare_input(x)
    direct, retained = cls(), cls()
    for _ in range(2):
        direct.partial_fit(x, y, classes=np.arange(n_classes))
        retained.partial_fit(rows, y, classes=np.arange(n_classes))
        for name in ("classes_", "class_count_", "feature_count_"):
            assert_array_equal(getattr(retained, name), getattr(direct, name))
        assert_array_equal(retained.predict_proba(rows), direct.predict_proba(x))
    with pytest.raises(ValueError, match="features"):
        retained.partial_fit(rust.prepare_input(np.ones((1, 3))), [0])


@pytest.mark.parametrize("n_classes", [2, 10, 40])
def test_prepared_ridge_margins_and_first_maximum(n_classes):
    classes = np.arange(n_classes)[::-1]
    model = rust.RidgeClassifier().fit(np.zeros((n_classes, 6)), classes)
    source = np.arange(492., dtype=float).reshape(-1, 12)
    view = source[::-1, ::2]
    snapshot = rust.prepare_input(view)
    expected = model.decision_function(view)
    source.fill(np.nan)
    assert_array_equal(model.decision_function(snapshot), expected)
    assert_array_equal(model.predict(snapshot), np.zeros(len(view), dtype=int))
    with pytest.raises(ValueError, match="features"):
        model.decision_function(rust.prepare_input(np.ones((3, 7))))


@pytest.mark.parametrize("n_classes", [2, 3, 10, 40])
@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix])
def test_ridge_cancellation_retains_the_decision_for_each_storage_format(n_classes, storage):
    # With an identity design the first two classes tie at [t, t, 0, ...]
    # in exact arithmetic. Dense and sparse products can round differently.
    model = rust.RidgeClassifier(fit_intercept=False).fit(np.eye(n_classes), np.arange(n_classes))
    rows = np.zeros((6, 2 * n_classes))[:, ::2]
    rows[:4, :2] = np.array([0., 1.5, 3., 1e150])[:, None]
    rows[4:, :2] = [[3. + 1e-10, 3.], [3., 3. + 1e-10]]
    q = storage(rows)
    margins = model.decision_function(q)
    scores = np.column_stack((-margins, margins)) if n_classes == 2 else margins
    bound = 16 * np.finfo(float).eps * np.maximum(1., rows[:4, 0])
    assert np.all(np.abs(scores[:4, 0] - scores[:4, 1]) <= bound)
    labels = scores.argmax(axis=1)
    assert_array_equal(labels[[0, 4, 5]], [0, 0, 1])
    assert_array_equal(model.predict(q), labels)
    owned = rust.prepare_input(q)
    if sparse.issparse(q):
        q.data.fill(0.)
    else:
        q.fill(0.)
    assert_array_equal(model.decision_function(owned), margins)
    assert_array_equal(model.predict(owned), labels)
    for call in (rust.prepare_input, model.decision_function, model.predict):
        with pytest.raises(ValueError):
            call(q[:0])


def test_large_strided_prepared_queries_can_be_shared_after_mutation():
    rng = np.random.default_rng(749)
    raw = rng.normal(size=(8197, 130))
    x = raw[::-1, ::2]
    x.flags.writeable = False
    model = rust.LogisticRegression().fit(x[:200], np.arange(200) % 2)
    expected = model.predict_proba(x)
    prepared = rust.prepare_input(x)
    raw.fill(np.nan)
    with ThreadPoolExecutor(2) as pool:
        for actual in pool.map(model.predict_proba, [prepared] * 4):
            assert_array_equal(expected, actual)
    with pytest.raises(ValueError):
        rust.prepare_input(x)


@pytest.mark.parametrize("x", [[], [1], [[]], [[1j]], [[np.nan]], [[np.inf]],
                               sparse.csr_matrix([[np.inf]]), sparse.csc_matrix([[1j]])])
def test_prepared_inputs_reject_invalid_matrices(x):
    with pytest.raises(ValueError):
        rust.prepare_input(x)
