"""Search workers keep fold alignment, deterministic ordering and private inputs."""
from threading import Barrier, Event, Lock, Thread, get_ident

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import kernel_ridge, linear_model, model_selection
from sklearn.base import BaseEstimator, RegressorMixin, clone

import sklearn_rust as rust


@pytest.mark.parametrize("kind", ["grid", "random"])
@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array, sparse.coo_matrix])
@pytest.mark.parametrize("refit", [True, False])
def test_parallel_search_matches_reference_scores_and_candidates(kind, storage, refit):
    rng = np.random.default_rng(167)
    x = rng.normal(size=(48, 4))
    y = x @ np.array([1., -2., .5, 3.]) + rng.normal(size=len(x)) * .1
    weights = rng.uniform(.2, 1.5, len(x))
    grid = {"alpha": [.05, .2, 1., 4.]}
    opts = dict(scoring="neg_mean_squared_error", cv=3, refit=refit, return_train_score=True)
    if kind == "grid":
        actual = rust.GridSearchCV(rust.Ridge(), grid, n_jobs=2, **opts)
        expected = model_selection.GridSearchCV(linear_model.Ridge(solver="lsqr", tol=1e-13), grid, error_score="raise", **opts)
    else:
        actual = rust.RandomizedSearchCV(rust.Ridge(), grid, n_iter=2, random_state=7, n_jobs=2, **opts)
        expected = model_selection.RandomizedSearchCV(linear_model.Ridge(solver="lsqr", tol=1e-13), grid, n_iter=2, random_state=7,
                                                     error_score="raise", **opts)
    actual.fit(storage(x), y, sample_weight=weights)
    expected.fit(storage(x), y, sample_weight=weights)
    assert actual.cv_results_["params"] == expected.cv_results_["params"]
    assert actual.best_index_ == expected.best_index_
    assert actual.best_params_ == expected.best_params_
    for key in ("mean_test_score", "std_test_score", "rank_test_score", "mean_train_score", "std_train_score",
                "split0_test_score", "split1_test_score", "split2_test_score"):
        assert_allclose(actual.cv_results_[key], expected.cv_results_[key], rtol=1e-10, atol=1e-10)
    if refit:
        assert_allclose(actual.predict(storage(x[:7])), expected.predict(storage(x[:7])), rtol=1e-10, atol=1e-10)


def test_different_candidates_overlap_with_one_split_but_results_keep_order():
    start = Barrier(2, timeout=12)
    second_done = Event()
    caller = get_ident()
    workers = set()
    lock = Lock()

    class Probe(RegressorMixin, BaseEstimator):
        def __init__(self, value=0):
            self.value = value

        def fit(self, X, y=None):
            with lock:
                workers.add(get_ident())
            assert get_ident() != caller
            start.wait()
            if self.value == 1:
                assert second_done.wait(10)
            else:
                second_done.set()
            return self

        def predict(self, X):
            return np.full(len(X), self.value)

        def score(self, X, y=None):
            return float(self.value)

    x = np.arange(12.).reshape(6, 2)
    split = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    model = rust.GridSearchCV(Probe(), {"value": [1, 2]}, cv=split, n_jobs=2, refit=False).fit(x, x[:, 0])
    assert len(workers) == 2 and caller not in workers
    assert model.cv_results_["params"] == [{"value": 1}, {"value": 2}]
    assert_array_equal(model.cv_results_["mean_test_score"], [1., 2.])
    assert model.best_params_ == {"value": 2}


def test_worker_limit_bounds_simultaneous_fits():
    entered, release, lock = Barrier(3, timeout=12), Event(), Lock()
    started = active = maximum = 0
    errors = []

    class Gated(RegressorMixin, BaseEstimator):
        def __init__(self, value=0):
            self.value = value

        def fit(self, X, y=None):
            nonlocal started, active, maximum
            with lock:
                started += 1
                position = started
                active += 1
                maximum = max(maximum, active)
            if position <= 2:
                entered.wait()
            assert release.wait(10)
            with lock:
                active -= 1
            return self

        def score(self, X, y=None):
            return float(self.value)

    x = np.arange(12.).reshape(6, 2)
    split = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    model = rust.GridSearchCV(Gated(), {"value": list(range(5))}, cv=split, n_jobs=2, refit=False)

    def fit():
        try:
            model.fit(x, x[:, 0])
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=fit)
    thread.start()
    try:
        entered.wait()
        with lock:
            assert started == active == maximum == 2
    finally:
        release.set()
        thread.join(timeout=12)
    assert not thread.is_alive() and not errors
    assert started == 5 and maximum == 2
    assert_array_equal(model.cv_results_["mean_test_score"], np.arange(5.))


def test_ordered_worker_window_does_not_eagerly_consume_tasks():
    from sklearn_rust.model_selection import _search_ordered

    entered, release = Barrier(3, timeout=12), Event()
    consumed, results, errors = [], [], []

    def tasks():
        for i in range(10):
            consumed.append(i)
            yield i

    def work(i):
        if i < 2:
            entered.wait()
            assert release.wait(10)
        return i

    def run():
        try:
            results.extend(_search_ordered(work, tasks(), 2))
        except BaseException as exc:
            errors.append(exc)

    thread = Thread(target=run)
    thread.start()
    try:
        entered.wait()
        assert consumed == [0, 1]
    finally:
        release.set()
        thread.join(timeout=12)
    assert not thread.is_alive() and not errors
    assert results == consumed == list(range(10))


def test_parallel_fits_do_not_share_mutable_nested_inputs_or_fit_params():
    start = Barrier(2, timeout=12)
    seen = []
    lock = Lock()

    class Mutating(RegressorMixin, BaseEstimator):
        def __init__(self, value=0):
            self.value = value

        def fit(self, X, y=None, *, metadata=None):
            start.wait()
            with lock:
                seen.append((X[0][0], y[0], metadata["values"][:]))
            X[0][0] = -100.
            y[0] = -200.
            metadata["values"].append(self.value)
            return self

        def score(self, X, y=None):
            X[0][0] = -300.
            y[0] = -400.
            return 1.

    x = [[float(i), float(i + 1)] for i in range(6)]
    y = [float(i) for i in range(6)]
    original = [row[:] for row in x], y[:]
    metadata = {"values": [9]}
    split = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    model = rust.GridSearchCV(Mutating(), {"value": [1, 2]}, cv=split, n_jobs=2, refit=False)
    model.fit(x, y, metadata=metadata)
    assert seen == [(0., 0., [9]), (0., 0., [9])]
    assert x == original[0] and y == original[1] and metadata == {"values": [9]}


def test_single_parallel_job_still_gets_private_inputs():
    class Mutating(RegressorMixin, BaseEstimator):
        def fit(self, X, y=None):
            X[0][0] = -100.
            y[0] = -200.
            return self

        def score(self, X, y=None):
            return 1.

    x = [[float(i), float(i + 1)] for i in range(6)]
    y = [float(i) for i in range(6)]
    original = [row[:] for row in x], y[:]
    split = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    rust.GridSearchCV(Mutating(), {}, cv=split, n_jobs=2, refit=False).fit(x, y)
    assert x == original[0] and y == original[1]


@pytest.mark.parametrize("jobs", [0, "two", 1.5])
def test_invalid_worker_count_leaves_previous_fit_unchanged(jobs):
    x = np.arange(24.).reshape(12, 2)
    y = x[:, 0]
    model = rust.GridSearchCV(rust.Ridge(), {"alpha": [.1, 1.]}, cv=2, n_jobs=2).fit(x, y)
    old, saved = model.best_estimator_, model.predict(x)
    with pytest.raises((ValueError, TypeError)):
        model.set_params(n_jobs=jobs).fit(x, y)
    assert model.best_estimator_ is old
    assert_array_equal(model.predict(x), saved)


def test_failed_parallel_fit_does_not_publish_partial_search():
    class FitProbe(RegressorMixin, BaseEstimator):
        def __init__(self, fail=False):
            self.fail = fail

        def fit(self, X, y=None):
            if self.fail:
                raise ValueError("fold failed")
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    x = np.arange(24.).reshape(12, 2)
    y = x[:, 0]
    model = rust.GridSearchCV(FitProbe(), {"fail": [False]}, cv=2, n_jobs=2, error_score="raise").fit(x, y)
    saved, old = model.predict(x), (model.best_estimator_, model.cv_results_)
    model.set_params(param_grid={"fail": [False, True]})
    with pytest.raises(ValueError, match="fold failed"):
        model.fit(x, y)
    assert model.best_estimator_ is old[0] and model.cv_results_ is old[1]
    assert_array_equal(model.predict(x), saved)


def test_uncopyable_parallel_fit_parameter_keeps_the_previous_results():
    class FitProbe(RegressorMixin, BaseEstimator):
        def fit(self, X, y, *, lock):
            with lock:
                self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    x = np.arange(24.).reshape(12, 2)
    y, lock = x[:, 0], Lock()
    model = rust.GridSearchCV(FitProbe(), {}, cv=2).fit(x, y, lock=lock)
    prediction, estimator, results = model.predict(x), model.best_estimator_, model.cv_results_
    model.set_params(n_jobs=2)
    with pytest.raises(TypeError):
        model.fit(x, y, lock=lock)
    assert model.best_estimator_ is estimator and model.cv_results_ is results
    assert_array_equal(model.predict(x), prediction)


@pytest.mark.parametrize("kind", ["grid", "random"])
def test_failed_full_data_refit_preserves_the_previous_results(kind):
    class FitProbe(RegressorMixin, BaseEstimator):
        def __init__(self, fail_full=False):
            self.fail_full = fail_full

        def fit(self, X, y):
            if self.fail_full and len(X) == 12:
                raise ValueError("refit failed")
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    x = np.arange(24.).reshape(12, 2)
    y = x[:, 0]
    if kind == "grid":
        model = rust.GridSearchCV(FitProbe(), {"fail_full": [False]}, cv=2, n_jobs=2)
        change = {"param_grid": {"fail_full": [True]}}
    else:
        model = rust.RandomizedSearchCV(FitProbe(), {"fail_full": [False]},
                                        n_iter=1, cv=2, n_jobs=2)
        change = {"param_distributions": {"fail_full": [True]}}
    model.fit(x, y)
    prediction, estimator, results = model.predict(x), model.best_estimator_, model.cv_results_
    model.set_params(**change)
    with pytest.raises(ValueError, match="refit failed"):
        model.fit(x, y)
    assert model.best_estimator_ is estimator and model.cv_results_ is results
    assert_array_equal(model.predict(x), prediction)


@pytest.mark.parametrize("jobs", [None, 1, 2, -1, -2, np.int64(2)])
def test_worker_count_clones_and_default_legacy_state(jobs):
    x = np.arange(24.).reshape(12, 2)
    y = x[:, 0]
    model = rust.GridSearchCV(rust.Ridge(), {"alpha": [1.]}, cv=2, n_jobs=jobs)
    assert clone(model).get_params(deep=False)["n_jobs"] == jobs
    model.fit(x, y)
    assert model.best_params_ == {"alpha": 1.}
    if jobs is None:
        del model.n_jobs  # Earlier saved instances did not have this attribute.
        assert model.n_jobs is None
        model.fit(x, y)


def test_parallel_search_handles_pairwise_columns():
    rng = np.random.default_rng(167)
    features = rng.normal(size=(24, 5))
    gram = features @ features.T
    y = rng.normal(size=24)
    grid = {"alpha": [.1, 1.]}
    splits = [(np.arange(0, 16), np.arange(16, 24)), (np.arange(8, 24), np.arange(0, 8))]
    actual = rust.GridSearchCV(rust.KernelRidge(kernel="precomputed"), grid, cv=splits,
                               scoring="neg_mean_squared_error", n_jobs=2).fit(gram, y)
    expected = model_selection.GridSearchCV(kernel_ridge.KernelRidge(kernel="precomputed"), grid, cv=splits,
                                            scoring="neg_mean_squared_error", error_score="raise").fit(gram, y)
    assert_allclose(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"],
                    rtol=1e-10, atol=1e-10)
    assert_allclose(actual.predict(gram[:4]), expected.predict(gram[:4]), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", ["grid", "random"])
def test_parallel_search_preserves_group_splits_and_routed_weights(kind):
    class Aligned(RegressorMixin, BaseEstimator):
        def __init__(self, offset=0):
            self.offset = offset

        def fit(self, X, y, *, sample_weight, side_data):
            ids = X[:, 0]
            assert_array_equal(y, ids + 100)
            assert_array_equal(sample_weight, ids + 1000)
            assert_array_equal(side_data, ids + 2000)
            self.training_groups_ = set(X[:, 1])
            self.training_rows_ = len(X)
            return self

        def predict(self, X):
            return X[:, 0] + 100 + self.offset

    def scorer(estimator, X, y, *, sample_weight):
        ids = X[:, 0]
        assert estimator.training_groups_.isdisjoint(set(X[:, 1]))
        assert_array_equal(y, ids + 100)
        assert_array_equal(sample_weight, ids + 1000)
        return -float(np.average((estimator.predict(X) - y) ** 2, weights=sample_weight))

    ids = np.arange(18.)
    groups = np.repeat(np.arange(6), 3)
    x = np.column_stack((ids, groups))
    y, weights, side = ids + 100, ids + 1000, ids + 2000
    options = dict(cv=model_selection.GroupKFold(3), scoring=scorer)
    if kind == "grid":
        serial = rust.GridSearchCV(Aligned(), {"offset": [0, 1]}, **options)
        parallel = rust.GridSearchCV(Aligned(), {"offset": [0, 1]}, n_jobs=2, **options)
    else:
        options.update(n_iter=2, random_state=7)
        serial = rust.RandomizedSearchCV(Aligned(), {"offset": [0, 1]}, **options)
        parallel = rust.RandomizedSearchCV(Aligned(), {"offset": [0, 1]}, n_jobs=2, **options)
    for model in (serial, parallel):
        model.fit(x, y, groups=groups, sample_weight=weights, side_data=side)
        assert model.best_estimator_.training_rows_ == len(x)
        assert model.best_params_ == {"offset": 0}
    assert parallel.cv_results_["params"] == serial.cv_results_["params"]
    for key in ("mean_test_score", "std_test_score", "rank_test_score",
                "split0_test_score", "split1_test_score", "split2_test_score"):
        assert_array_equal(parallel.cv_results_[key], serial.cv_results_[key])
    assert_array_equal(parallel.predict(x), serial.predict(x))


def test_parallel_random_search_preserves_the_caller_random_stream():
    from scipy.stats import uniform

    x = np.arange(48.).reshape(24, 2)
    y = x[:, 0] * 2 + 1
    first, second = np.random.RandomState(167), np.random.RandomState(167)
    options = dict(n_iter=4, cv=3)
    space = {"alpha": uniform(.1, 2.), "fit_intercept": [True, False]}
    serial = rust.RandomizedSearchCV(rust.Ridge(), space, random_state=first, **options).fit(x, y)
    parallel = rust.RandomizedSearchCV(rust.Ridge(), space, random_state=second,
                                      n_jobs=2, **options).fit(x, y)
    assert parallel.cv_results_["params"] == serial.cv_results_["params"]
    assert_array_equal(parallel.cv_results_["mean_test_score"], serial.cv_results_["mean_test_score"])
    assert_array_equal(parallel.predict(x), serial.predict(x))
    assert_array_equal(second.randint(2**31, size=8), first.randint(2**31, size=8))


@pytest.mark.parametrize("kind", ["frame", "series", "frame_subclass", "series_subclass"])
def test_parallel_search_copies_nested_pandas_objects_in_inputs_and_fit_params(kind):
    pd = pytest.importorskip("pandas")
    start = Barrier(2, timeout=12)
    seen = []
    lock = Lock()

    class CustomFrame(pd.DataFrame):
        @property
        def _constructor(self):
            return CustomFrame

    class CustomSeries(pd.Series):
        @property
        def _constructor(self):
            return CustomSeries

    class MutateFrame(RegressorMixin, BaseEstimator):
        def __init__(self, value=0):
            self.value = value

        def fit(self, X, y=None, *, metadata=None):
            start.wait()
            notes = metadata.iat[0, 0] if metadata.ndim == 2 else metadata.iat[0]
            with lock:
                seen.append((X.iat[0, 0][:], notes[:]))
            X.iat[0, 0].append(self.value)
            notes.append(self.value)
            return self

        def score(self, X, y=None):
            return 1.

    frame_type = CustomFrame if kind.endswith("_subclass") else pd.DataFrame
    series_type = CustomSeries if kind.endswith("_subclass") else pd.Series
    x = frame_type({"objects": [[i] for i in range(6)], "value": np.arange(6.)})
    y = np.arange(6.)
    metadata = frame_type({"notes": [[9]]}) if kind.startswith("frame") else series_type([[9]])
    split = [(np.array([0, 1, 2]), np.array([3, 4, 5]))]
    model = rust.GridSearchCV(MutateFrame(), {"value": [1, 2]}, cv=split, n_jobs=2, refit=False)
    model.fit(x, y, metadata=metadata)
    assert seen == [([0], [9]), ([0], [9])]
    notes = metadata.iat[0, 0] if metadata.ndim == 2 else metadata.iat[0]
    assert x.iat[0, 0] == [0] and notes == [9]


def test_private_pandas_copy_preserves_dtype_and_aliases_within_one_job():
    pd = pytest.importorskip("pandas")
    from sklearn_rust.model_selection import _private_search_copy

    shared = ["original"]
    frame = pd.DataFrame({
        "objects": [shared, shared],
        "names": pd.Series(["a", "b"], dtype="string"),
        "categories": pd.Categorical(["one", "two"]),
        "nullable": pd.Series([1, None], dtype="Int64"),
    })
    copied, options = _private_search_copy((frame, {"shared": shared}))
    pd.testing.assert_frame_equal(copied, frame)
    assert copied.iat[0, 0] is copied.iat[1, 0] is options["shared"]
    assert copied.iat[0, 0] is not shared
    copied.iat[0, 0].append("private")
    assert shared == ["original"]


@pytest.mark.parametrize("structured", [False, True])
def test_private_pandas_copy_inside_numpy_object_arrays(structured):
    pd = pytest.importorskip("pandas")
    from sklearn_rust.model_selection import _private_search_copy

    frames = [pd.DataFrame({"objects": [[i]]}) for i in (1, 2)]
    values = np.empty(2, dtype=[("cell", object)] if structured else object)
    for i, frame in enumerate(frames):
        values[i] = (frame,) if structured else frame
    copied = _private_search_copy(values)
    for i, frame in enumerate(frames):
        copied_frame = copied[i]["cell"] if structured else copied[i]
        copied_frame.iat[0, 0].append(3)
        assert frame.iat[0, 0] == [i + 1]
        assert copied_frame.iat[0, 0] == [i + 1, 3]


def test_private_copy_preserves_aliases_and_cycles():
    from sklearn_rust.model_selection import _private_search_copy

    shared = []
    shared.append(shared)
    cloned = _private_search_copy({"first": shared, "second": shared})
    assert cloned["first"] is cloned["second"] and cloned["first"] is not shared
    assert cloned["first"][0] is cloned["first"]
