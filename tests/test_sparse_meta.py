"""Forward sparse feature matrices through wrappers, subsets and chain steps."""
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import feature_selection, linear_model, multiclass, multioutput
from sklearn.utils import get_tags

import sklearn_rust as rust


CLASSIFIERS = ["OneVsRestClassifier", "OneVsOneClassifier", "OutputCodeClassifier"]
OUTPUTS = ["MultiOutputClassifier", "MultiOutputRegressor", "ClassifierChain", "RegressorChain"]
SELECTORS = ["RFE", "RFECV", "SelectFromModel", "SequentialFeatureSelector"]
FORMATS = [sparse.csr_matrix, sparse.csc_array, sparse.coo_matrix]


@pytest.fixture
def data():
    rng = np.random.default_rng(162)
    x = rng.integers(-4, 5, size=(89, 6))
    x[rng.random(x.shape) < .58] = 0
    x[0] = x[-1] = 0
    return x[:72], x[72:], rng.normal(size=72)


def _wrapper(name):
    inner = rust.Ridge() if name in SELECTORS or "Regressor" in name else rust.LogisticRegression()
    opts = dict(random_state=0) if name == "OutputCodeClassifier" else {}
    return getattr(rust, name)(inner, **opts)


@pytest.mark.parametrize("name", CLASSIFIERS + OUTPUTS + SELECTORS)
def test_sparse_support_tracks_the_current_estimator(name):
    model = _wrapper(name)
    tags = get_tags(model)
    assert tags.input_tags.sparse
    if name in OUTPUTS:
        assert tags.target_tags.multi_output and not tags.target_tags.single_output
    key = "base_estimator" if name.endswith("Chain") else "estimator"
    model.set_params(**{key: rust.GaussianNB()})
    assert not get_tags(model).input_tags.sparse
    model.set_params(**{key: linear_model.Ridge()})
    assert get_tags(model).input_tags.sparse


@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("storage", FORMATS)
def test_sparse_class_labels_probabilities_margins_and_constant_bits(data, name, storage):
    x, q, _ = data
    y = np.array(["west", "east", "north"] * 24)
    opts = dict(random_state=0) if name == "OutputCodeClassifier" else {}
    # Use the same binary solver to isolate label coding, row masks and aggregation.
    inner = rust.LogisticRegression(max_iter=500)
    reference = getattr(multiclass, name)(inner, **opts).fit(storage(x), y)
    model = getattr(rust, name)(inner, **opts).fit(storage(x), y)
    assert_array_equal(model.classes_, reference.classes_)
    for query in (storage(q), q):
        assert_array_equal(model.predict(query), reference.predict(query))
        if name == "OneVsRestClassifier":
            assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-12)
        elif name == "OneVsOneClassifier":
            assert_allclose(model.decision_function(query), reference.decision_function(query), atol=1e-12)
        else:
            assert_array_equal(model.code_book_, reference.code_book_)
            assert np.any(np.ptp(model.code_book_, axis=0) == 0)
    with pytest.raises(ValueError, match="features"):
        model.predict(storage(q[:, 1:]))
    dense = getattr(rust, name)(inner, **opts).fit(x, y)
    assert_array_equal(dense.predict(storage(q)), dense.predict(q))


@pytest.mark.parametrize("name", OUTPUTS)
@pytest.mark.parametrize("storage", FORMATS)
def test_sparse_outputs_and_chain_columns_follow_the_fitted_order(data, name, storage):
    x, q, noise = data
    y = np.column_stack((x[:, 0] + noise, x[:, 1] - noise, 2 * noise + x[:, 4]))
    classify = "Classifier" in name
    if classify:
        y = (y > 0).astype(int)
    inner = rust.RidgeClassifier() if classify else rust.Ridge()
    opts = dict(order=[2, 0, 1]) if name.endswith("Chain") else {}
    reference = getattr(multioutput, name)(inner, **opts).fit(storage(x), y)
    model = getattr(rust, name)(inner, **opts).fit(storage(x), y)
    if opts:
        assert_array_equal(model.order_, reference.order_)
        assert [e.n_features_in_ for e in model.estimators_] == [6, 7, 8]
    for query in (storage(q), q):
        assert_allclose(model.predict(query), reference.predict(query), atol=1e-11)
    before = model.predict(storage(q))
    with pytest.raises(ValueError):
        model.fit(storage(x), y[:-1])
    assert_array_equal(model.predict(storage(q)), before)
    dense = getattr(rust, name)(inner, **opts).fit(x, y)
    assert_allclose(dense.predict(storage(q)), dense.predict(q), atol=1e-11)


@pytest.mark.parametrize("storage", FORMATS)
def test_each_output_has_its_own_probability_width(data, storage):
    # The generic sparse estimator check assumes one probability array.
    # MultiOutputClassifier returns a list because class counts can differ.
    x, q, _ = data
    y = np.column_stack((np.arange(72) % 2, np.arange(72) % 3 + 7))
    inner = rust.LogisticRegression(max_iter=500)
    model = rust.MultiOutputClassifier(inner).fit(storage(x), y)
    ref = multioutput.MultiOutputClassifier(inner).fit(storage(x), y)
    result = model.predict_proba(storage(q))
    assert isinstance(result, list) and [p.shape for p in result] == [(17, 2), (17, 3)]
    for p, expected in zip(result, ref.predict_proba(storage(q)), strict=True):
        assert_allclose(p, expected, atol=1e-13)


@pytest.mark.parametrize("name", SELECTORS)
@pytest.mark.parametrize("storage", FORMATS)
def test_sparse_subsets_fold_scores_and_refit_match_dense_reference(data, name, storage):
    x, q, noise = data
    y = x[:, 0] - 4 * x[:, 2] + 2 * x[:, 3] + noise
    opts = dict(cv=3) if name in ("RFECV", "SequentialFeatureSelector") else {}
    ref = getattr(feature_selection, name)(linear_model.Ridge(), **opts).fit(x, y)
    model = getattr(rust, name)(rust.Ridge(), **opts).fit(storage(x), y)
    assert_array_equal(model.get_support(), ref.get_support())
    selected = model.transform(storage(q))
    assert sparse.issparse(selected)
    assert_array_equal(selected.toarray(), ref.transform(q))
    assert_array_equal(model.transform(q), ref.transform(q))
    if name in ("RFE", "RFECV"):
        assert_array_equal(model.ranking_, ref.ranking_)
        assert_allclose(model.predict(storage(q)), ref.predict(q), atol=1e-11)
    if name == "RFECV":
        for key, values in ref.cv_results_.items():
            assert_allclose(model.cv_results_[key], values, atol=1e-11)


@pytest.mark.parametrize("name", ["RFECV", "SequentialFeatureSelector"])
def test_sparse_selector_passes_original_rows_and_groups_to_splitter(data, name):
    x, _, y = data
    features = sparse.coo_array(x)
    groups = np.arange(len(y)) // 6
    calls = []

    class Splitter:
        def split(self, X, target, *, groups):
            assert X is features
            assert_array_equal(target, y)
            calls.append(groups)
            for i in range(3):
                held = groups % 3 == i
                yield ~held, held

    model = getattr(rust, name)(rust.Ridge(), cv=Splitter()).fit(features, y, groups=groups)
    assert len(calls) == 1 and calls[0] is groups
    assert sparse.issparse(model.transform(features))


@pytest.mark.parametrize("storage", [sparse.csr_array, sparse.csc_matrix, sparse.coo_array])
def test_nested_models_keep_sparse_features(data, storage):
    x, q, noise = data
    y = np.c_[x[:, 2] + noise, x[:, 5] - noise]
    inner = rust.RFE(rust.Ridge(), n_features_to_select=3)
    model = rust.RegressorChain(inner, order=[1, 0])
    assert get_tags(model).input_tags.sparse
    model.fit(storage(x), y)
    dense = rust.RegressorChain(inner, order=[1, 0]).fit(x, y)
    assert_allclose(model.predict(storage(q)), dense.predict(q), atol=1e-11)
    model.set_params(base_estimator__estimator=rust.LinearRegression(positive=True))
    assert not get_tags(model).input_tags.sparse


@pytest.mark.parametrize("storage", [np.asarray, sparse.csc_array])
def test_unsupervised_sequential_folds_do_not_index_a_missing_target(data, storage):
    x, q, noise = data
    cluster = rust.KMeans(n_clusters=2, n_init=1, random_state=42)
    ref = feature_selection.SequentialFeatureSelector(cluster, cv=3).fit(storage(x))
    model = rust.SequentialFeatureSelector(cluster, cv=3).fit(storage(x))
    assert_array_equal(model.get_support(), ref.get_support())
    with pytest.raises(ValueError, match="one target"):
        model.fit(storage(x), noise[:-1])
    assert_array_equal(model.transform(q), ref.transform(q))


def test_duplicate_integer_coordinates_are_widened_before_chain_and_row_slicing():
    x = sparse.coo_matrix((np.array([100, 100, -8, 4, 12, -2], dtype=np.int8),
                           ([0, 0, 1, 2, 3, 4], [1, 1, 0, 1, 0, 1])), shape=(6, 2))
    dense = np.array([[0., 200.], [-8., 0.], [0., 4.], [12., 0.], [0., -2.], [0., 0.]])
    original = [buf.copy() for buf in (x.data, x.row, x.col)]
    y = np.arange(6) % 3
    for factory, target in [
        (lambda: rust.RegressorChain(rust.Ridge()), np.c_[y, y[::-1]]),
        (lambda: rust.OneVsOneClassifier(rust.RidgeClassifier()), y),
        (lambda: rust.RFE(rust.Ridge()), y),
    ]:
        model = factory().fit(x, target)
        assert_allclose(model.predict(x), factory().fit(dense, target).predict(dense), atol=1e-11)
    for buf, copy in zip((x.data, x.row, x.col), original, strict=True):
        assert_array_equal(buf, copy)


def test_empty_storage_is_a_valid_matrix_and_stays_sparse(monkeypatch):
    train = sparse.csr_matrix((12, 4))
    test = sparse.csr_array((3, 4))
    labels = np.arange(12) % 3
    targets = np.c_[labels, labels[::-1]]

    def fail(*args, **kwargs):
        pytest.fail("expanded the feature matrix")

    for cls in (sparse.csr_matrix, sparse.csr_array):
        monkeypatch.setattr(cls, "toarray", fail)
        monkeypatch.setattr(cls, "todense", fail)
    for name in CLASSIFIERS:
        opts = dict(random_state=0) if name == "OutputCodeClassifier" else {}
        model = getattr(rust, name)(rust.DummyClassifier(), **opts).fit(train, labels)
        assert model.predict(test).shape == (3,)
    multi = rust.MultiOutputClassifier(rust.DummyClassifier()).fit(train, targets)
    for p in multi.predict_proba(test):
        assert_allclose(p, np.full((3, 3), 1 / 3))
    reg = rust.RegressorChain(rust.Ridge()).fit(train, targets)
    assert_allclose(reg.predict(test), np.ones((3, 2)))
    assert sparse.issparse(rust.RFE(rust.Ridge()).fit(train, labels).transform(test))


def test_upstream_sparse_tags_in_a_clean_process():
    # Importing estimator_checks enables experimental halving searches in
    # scikit-learn 1.10, changing the inventory seen by unrelated tests.
    subprocess.run([sys.executable, __file__], check=True, timeout=90)


if __name__ == "__main__":
    from sklearn.utils.estimator_checks import check_estimator_sparse_tag

    for name in CLASSIFIERS + OUTPUTS + SELECTORS + ["CalibratedClassifierCV"]:
        check_estimator_sparse_tag(name, _wrapper(name))
    check_estimator_sparse_tag("ColumnTransformer", rust.ColumnTransformer(
        [("scale", rust.StandardScaler(with_mean=False), [0])], remainder="passthrough"))
