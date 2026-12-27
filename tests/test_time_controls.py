"""Training-only controls for sequential and pickup-time validation."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal
import pytest


@pytest.fixture
def controls(monkeypatch):
    pytest.importorskip("psutil")
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    return importlib.import_module("benchatlas_time_controls")


def test_current_label_is_hidden_until_after_each_response(controls):
    events = []

    class Spy:
        def partial_fit(self, x, y, **kwargs):
            events.append(("update", x[:, 0].tolist(), list(y)))

        def predict(self, x):
            events.append(("predict", x[:, 0].tolist()))
            return [0]

    rows = np.arange(4).reshape(-1, 1)
    controls.replay(SimpleNamespace(x=rows[:2], q=rows[2:], y=[0, 1, 1, 0]), Spy())
    assert events == [("update", [0, 1], [0, 1]), ("predict", [2]), ("update", [2], [1]),
                      ("predict", [3]), ("update", [3], [0])]
    assert controls.window(np.r_[1, np.zeros(1000), 1]) == dict(
        accuracy=2 / 1002, worst_start=1, worst=0, last=1)


def test_dropoff_at_cutoff_is_embargoed(controls):
    pd = controls.pd
    t = pd.Timestamp("2024-01-11")
    day = pd.Timedelta(days=1)
    a = pd.Series([t - day, t - day, t, t, t + day])
    b = pd.Series([t - day / 2, t, t + day / 2, t + day, t])
    train, test, _, excluded = controls.split(a, b, pd.Series([1] * 5), t, t + day)
    assert_array_equal(train, [True, False, False, False, False])
    assert_array_equal(test, [False, False, True, False, False])
    assert excluded == 1


def test_taxi_thirty_trip_boundary_and_unseen_zone(controls):
    a = np.array([[1, 1, 5]] * 30 + [[1, 1, 6]] * 29 + [[2, 1, 5]] * 40)
    y = np.repeat([4., 9., 12.], [30, 29, 40])
    b = np.array([[1, 0, 5], [1, 2, 6], [1, 6, 5], [3, 0, 5]])
    values, count = controls.predict("cell", a, y, b)
    assert count == 3
    assert_array_equal(values, [4., 4., 4., 9.])
