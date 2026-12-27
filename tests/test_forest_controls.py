"""Offline invariants for the fixed-split forest diagnostics."""
import importlib
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.ensemble import ExtraTreesClassifier

import sklearn_rust as rust


@pytest.fixture
def controls(monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    # The study sets thread limits at import time, before NumPy on a real run.
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    return importlib.import_module("benchatlas_forest_controls")


def test_anomaly_split_is_fixed_and_control_failure_stops_before_sweep(controls):
    from atlas.case import Case

    x, q = np.arange(24.).reshape(12, 2), np.arange(8.).reshape(4, 2)
    truth = np.array([0, 0, 1, 1])
    case = Case("thyroid", "isolation", "anomaly_ap", x, None, q, truth, {})
    scores = np.array([.1, .3, .2, .4])
    fits = []

    class Spy:
        max_samples_ = len(x)
        offset_ = -.5

        def __init__(self, **kw):
            self.options = kw

        def fit(self, features):
            assert features is x
            fits.append((self.options["random_state"], self.options["bootstrap"]))
            return self

        def score_samples(self, features):
            assert features is q
            return -scores

    target = dict(controls.quality(case, scores), sha256=controls.digest(scores))
    frozen = dict(sha256=sha256(controls.worker.pack(case)[0]).hexdigest(),
                  truth_sha256=controls.digest(truth), options=controls.settings(case, 1e-4)[-1],
                  source={}, quality=dict(rust=target.copy(), sklearn=target.copy()))
    engines = dict(rust=Spy, sklearn=Spy)
    result = controls.isolate(case, frozen, engines)
    assert len(result["trials"]) == 24
    assert fits == [(42, True)] * 2 + [(i, b) for i in range(12) for b in (True, False) for _ in engines]
    fits.clear()
    frozen["quality"]["sklearn"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="control changed"):
        controls.isolate(case, frozen, engines)
    assert fits == [(42, True)] * 2
    case.truth = truth[::-1]
    with pytest.raises(ValueError, match="changed split"):
        controls.isolate(case, frozen, engines)
    assert len(fits) == 2


def test_anomaly_partitions_keep_duplicates_together_and_ignore_labels(controls):
    pytest.importorskip("pandas")
    from atlas.tabular import anomalies

    # Every feature vector has two labels. Changing even the held-out
    # prevalence must leave training membership and query order unchanged.
    x = np.repeat(np.arange(60.).reshape(20, 3), 2, axis=0)

    def splits(y):
        data = BytesIO()
        np.savez(data, X=x, y=y)
        data.seek(0)
        return list(anomalies("shuttle", data, {}))

    original = splits(np.arange(len(x)) % 2)
    relabelled = splits(np.zeros(len(x)))
    assert [case.seed for case in original] == [42, 43, 44]
    for case, other in zip(original, relabelled, strict=True):
        assert case.y is other.y is None
        assert case.naive == .5 and other.naive == 0.
        assert case.x.shape == (32, 3) and case.q.shape == (8, 3)
        assert not set(map(tuple, case.x)).intersection(map(tuple, case.q))
        assert_array_equal(case.x, other.x)
        assert_array_equal(case.q, other.q)


def test_leaf_counts_include_conflicting_training_labels(controls):
    ids = np.array([[1, 2], [1, 1], [2, 1]])
    p, counts = controls.count_leaves(ids, np.array([0, 1, 1]), 2, 2)
    assert_array_equal(counts[0], [2, 1])
    assert_allclose(p, [[.75, .25], [.25, .75], [0, 1]])
    with pytest.raises(ValueError, match="leaf IDs"):
        controls.count_leaves(ids - 2, np.array([0, 1, 1]), 2, 2)


@pytest.mark.parametrize("engine,cls", [("rust", rust.ExtraTreesClassifier),
                                        ("sklearn", ExtraTreesClassifier)])
def test_native_and_reference_tree_diagnostics(controls, engine, cls):
    from atlas.case import Case

    x = np.arange(48.).reshape(12, 4) % 7
    y = np.arange(12) % 2
    case = Case("bank", "extra", "average_precision", x, y, x, y, {})
    params = dict(n_estimators=5, max_depth=3, random_state=42)
    stats = controls.training_summary(case, cls(**params).fit(x, y), engine, params)
    json.dumps(stats, allow_nan=False)
    assert len(stats["depths"]) == 5 and max(stats["depths"]) <= 3
    assert sum(stats["feature_counts"]) == sum(stats["leaves"]) - 5
    assert .5 <= stats["mean_confidence"] <= 1.


def test_distinct_thresholds_can_yield_the_same_partition(controls):
    from benchatlas_roots import compare_roots

    x = np.array([[0., 0.], [1., .2], [0., .6], [1., 1.]])
    trial = dict(seed=58, results=dict(rust=dict(roots=[[0, .2], [1, .3], [0, .4]]),
                                       sklearn=dict(roots=[[0, .9], [1, .8], [1, .4]])))
    assert compare_roots(x, [trial]) == dict(trees=3, same_feature=2, same_partition=1,
                                             example=dict(seed=58, tree=1, feature=1, left=[2, 3], changes=1))
