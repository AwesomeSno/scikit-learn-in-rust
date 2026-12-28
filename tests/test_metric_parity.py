"""Public single-label metrics against the pinned reference and direct counts."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import metrics
from sklearn.exceptions import UndefinedMetricWarning

from sklearn_rust import metrics as rust


@pytest.mark.parametrize("w", [None, [3, .5, 0, 1.5], [1, 1, 1, 1]])
@pytest.mark.parametrize("pred", ["caac", "aaaa", "abcd", "badc"])
@pytest.mark.parametrize("normalize", [True, False])
def test_single_label_counts(w, pred, normalize):
    y = list("abcd")
    for name in ("accuracy_score", "zero_one_loss"):
        opts = dict(normalize=normalize, sample_weight=w)
        expected = getattr(metrics, name)(y, list(pred), **opts)
        assert getattr(rust, name)(y, list(pred), **opts) == pytest.approx(expected)


def test_small_error_mass_survives_and_zero_total_is_rejected():
    a = np.array([2**63, 2**63 + 1], dtype=np.uint64)
    b = [2**63, 2**63]
    assert rust.zero_one_loss(a, b, sample_weight=[2**60, 1], normalize=False) == 1
    assert rust.zero_one_loss(a, b, sample_weight=[2**60, 1]) == 2.**-60
    assert rust.accuracy_score(a, b, normalize=False) == 1
    for fn in (rust.accuracy_score, rust.zero_one_loss):
        with pytest.raises(ValueError):
            fn(a, b, sample_weight=[0, 0], normalize=False)
        with pytest.raises(ValueError):
            fn(a, b, sample_weight=[0, 0])
        with pytest.raises(ValueError):
            fn(a, b, normalize=1)
        with pytest.raises(ValueError):
            fn(a, b[:1])


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("weights", [[3, 0, .5, 1.5], [0, 0, 0, 0]])
def test_binary_counts_match_reference_with_zero_weight_rows(normalize, weights):
    y, pred = [0, 1, 1, 0], [1, 1, 1, 0]
    opts = dict(normalize=normalize, sample_weight=weights)
    for name in ("accuracy_score", "zero_one_loss"):
        if any(weights):
            assert getattr(rust, name)(y, pred, **opts) == getattr(metrics, name)(y, pred, **opts)
        else:
            for api in (metrics, rust):
                with pytest.raises(ValueError):
                    getattr(api, name)(y, pred, **opts)


@pytest.mark.parametrize("fn", [rust.accuracy_score, rust.zero_one_loss])
def test_count_modes_keep_the_vector_contract(fn):
    y = np.array([1, 0, 1])
    for normalize in (True, False):
        for invalid in (y[:0], y[:, None], np.column_stack([y, 1 - y])):
            with pytest.raises(ValueError):
                fn(invalid, invalid, normalize=normalize)
        with pytest.raises(TypeError):
            fn(y, y, normalize)


@pytest.mark.parametrize("w", [None, [2, 3, 5, 7], [1., .25, 0., 1.5], [0] * 4])
@pytest.mark.parametrize("norm", [None, "true", "pred", "all"])
@pytest.mark.parametrize("labels", [None, ["elm", "oak", "fir"]])
def test_confusion_matrix_order_and_normalization(w, norm, labels):
    y = np.array(["oak", "oak", "elm", "ash"])[::-1, None]
    p = np.array(["oak", "elm", "ash", "elm"])[::-1]
    opts = dict(labels=labels, sample_weight=w, normalize=norm)
    if w is not None and not any(w):
        for fn in (metrics.confusion_matrix, rust.confusion_matrix):
            with pytest.raises(ValueError):
                fn(y, p, **opts)
        return
    expected = metrics.confusion_matrix(y, p, **opts)
    got = rust.confusion_matrix(y, p, **opts)
    assert_array_equal(got, expected)
    assert got.dtype == expected.dtype


def test_confusion_matrix_subset_can_have_zero_mass_after_filtering():
    for mode in ("all", "true", "pred"):
        actual = rust.confusion_matrix([0, 2], [2, 1], labels=[0, 1], normalize=mode)
        assert_array_equal(actual, np.zeros((2, 2)))


def test_confusion_matrix_duplicate_positions_single_label_warning_and_integer_limit():
    for api in (metrics, rust):
        with pytest.warns(UserWarning, match="single label"):
            assert_array_equal(api.confusion_matrix([0, 0], [0, 0], labels=[0]), [[2]])
        repeated = api.confusion_matrix([0, 0], [0, 0], labels=[0, 0, 1])
        assert_array_equal(repeated, np.diag([0, 2, 0]))
    upper = np.iinfo(np.int64).max
    table = rust.confusion_matrix([0, 1], [1, 0], sample_weight=[upper - 1, 1])
    assert table.dtype == np.int64 and table[0, 1] == upper - 1
    with pytest.raises(ValueError, match="int64"):
        rust.confusion_matrix([0, 1], [1, 0], sample_weight=[upper, 1])


def test_confusion_matrix_wide_labels_and_small_output():
    y = np.arange(60_000, dtype=np.uint64) + 2**63
    labels = y[:2][::-1]
    assert_array_equal(rust.confusion_matrix(y, y, labels=labels), np.eye(2))
    w = np.array([2**54 + 1, 3], dtype=np.uint64)
    assert_array_equal(rust.confusion_matrix(labels, labels, sample_weight=w), np.diag(w[::-1]))
    with pytest.warns(UserWarning, match="single label"):
        assert_array_equal(rust.confusion_matrix([1], [1]), [[1]])
    for options in (dict(labels=[]), dict(labels=[4]), dict(normalize="x"), dict(labels=[[1]])):
        with pytest.raises(ValueError):
            rust.confusion_matrix([1], [0], **options)


@pytest.mark.parametrize("fn", [rust.accuracy_score, rust.zero_one_loss, rust.confusion_matrix])
@pytest.mark.parametrize("w", [[-1, 2], [1, np.nan], [np.inf, 1], [[1], [1]], [1]])
def test_count_weights(fn, w):
    with pytest.raises(ValueError):
        fn([1, 2], [1, 1], sample_weight=w)


PROB = np.array([[.6, .2, .2], [.4, .5, .1], [.5, .4, .1],
                 [.1, .7, .2], [.1, .1, .8], [.6, .1, .3]])
TRUE = np.array(list("abcbcc"))


@pytest.mark.parametrize("average", [None, "macro", "weighted", "micro"])
@pytest.mark.parametrize("w", [None, [0, 1, 2, .5, 3, 4]])
def test_multiclass_auc_is_binary_one_vs_rest(average, w):
    y, p = TRUE[::-1], PROB[::-1]
    opts = dict(labels=list("abc"), average=average, multi_class="ovr", sample_weight=w)
    got = rust.roc_auc_score(y, p, **opts)
    assert_allclose(got, metrics.roc_auc_score(y, p, **opts), atol=1e-14, rtol=0)
    if average is None:
        assert_allclose(got, [rust.roc_auc_score(y == c, col, sample_weight=w)
                              for c, col in zip("abc", p.T)])


@pytest.mark.parametrize("average", [None, "macro", "weighted"])
@pytest.mark.parametrize("missing", [False, True])
def test_multiclass_auc_zero_support(average, missing):
    mask = TRUE != "a" if missing else np.ones(6, dtype=bool)
    opts = dict(labels=list("abc"), average=average, multi_class="ovr",
                sample_weight=(TRUE[mask] != "a").astype(float))
    with pytest.warns(UndefinedMetricWarning):
        expected = metrics.roc_auc_score(TRUE[mask], PROB[mask], **opts)
    with pytest.warns(UndefinedMetricWarning):
        actual = rust.roc_auc_score(TRUE[mask], PROB[mask], **opts)
    assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("average", [None, "macro", "weighted", "micro"])
def test_multiclass_auc_when_only_one_class_has_mass(average):
    opts = dict(labels=list("abc"), average=average, multi_class="ovr",
                sample_weight=[1, 0, 0, 0, 0, 0])
    for api in (metrics, rust):
        if average == "micro":
            # Pooling columns still gives a positive and two negatives.
            assert api.roc_auc_score(TRUE, PROB, **opts) == 1.
        else:
            with pytest.warns(UndefinedMetricWarning) as warnings:
                score = api.roc_auc_score(TRUE, PROB, **opts)
            assert len(warnings) == 3 and np.isnan(score).all()
        empty = dict(opts, sample_weight=[0] * len(TRUE))
        if average == "weighted":
            assert api.roc_auc_score(TRUE, PROB, **empty) == 0.
        else:
            with pytest.raises(ValueError):
                api.roc_auc_score(TRUE, PROB, **empty)


def test_multiclass_auc_errors_and_zero_weight():
    with pytest.raises(ValueError):
        rust.roc_auc_score(TRUE, PROB)
    for opts in (dict(average="samples"), dict(labels=list("cba")), dict(labels=list("abb")),
                 dict(max_fpr=.4), dict(labels=list("abx")), dict(sample_weight=[0] * 6)):
        with pytest.raises(ValueError):
            rust.roc_auc_score(TRUE, PROB, multi_class="ovr", **opts)
    with pytest.raises(ValueError):
        rust.roc_auc_score(TRUE, PROB * 2, multi_class="ovr")
    assert rust.roc_auc_score(TRUE, PROB, multi_class="ovr", average="weighted",
                              sample_weight=[0] * 6) == 0.
