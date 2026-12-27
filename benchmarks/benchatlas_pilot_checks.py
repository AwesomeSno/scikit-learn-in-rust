"""Check the serial-gradient and wide-histogram pilots against an installed control."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import warnings

from benchatlas_iteration import digest
from benchatlas_press import load
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits


def histogram(api, n, width, classification, weighted):
    # Duplicate the useful column across blocks and disagree at prediction
    # time. This exposes which equal-gain split won and where NaNs went.
    i = np.arange(n)
    x = np.zeros((n, width))
    feature = (i % 3).astype(float)
    feature[feature == 2] = np.nan
    x[:, 0] = x[:, -1] = feature
    y = (i % 3 != 0).astype(int)
    weights = (i % 7).astype(float) if weighted else None
    ctor = api.HistGradientBoostingClassifier if classification else api.HistGradientBoostingRegressor
    model = ctor(max_iter=1, learning_rate=1., max_leaf_nodes=2, early_stopping=False,
                 random_state=42).fit(x, y, sample_weight=weights)
    q = np.zeros((4, width))
    q[:, 0] = [0., 1., np.nan, 0.]
    q[:, -1] = [1., 0., 0., np.nan]
    expected = np.array([0., 1., 1., 0.])
    if classification:
        p = np.average(y, weights=weights)
        expected = np.log(p / (1 - p)) + (expected - p) / (p * (1 - p))
        actual = model.decision_function(q)
    else:
        actual = model.predict(q)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-11)
    return digest(actual)


def stages(api):
    rng = np.random.default_rng(747)
    x = rng.normal(size=(1025, 135))
    x[:, :12] = (x[:, :12] > 1.5).astype(float)
    x[::17, 16::3] = np.nan
    w = rng.uniform(.01, 2., len(x))
    w[::13] = 0.
    y = np.where(x[:, 0] == 1, 2, (x[:, 16] > 0).astype(int))
    model = api.HistGradientBoostingClassifier(
        max_iter=5, max_leaf_nodes=7, max_bins=31, early_stopping=False, random_state=42
    ).fit(x, y, sample_weight=w)
    q = x[::-3]
    result = []
    for method in ("decision_function", "predict_proba"):
        steps = list(getattr(model, "staged_" + method)(q))
        if len(steps) != 5:
            raise ValueError("incomplete stage sequence")
        np.testing.assert_array_equal(steps[-1], getattr(model, method)(q))
        result.extend(map(digest, steps))
    np.testing.assert_allclose(steps[-1].sum(axis=1), 1., rtol=0., atol=1e-14)
    return result


def logistic(api, n, p, intercept):
    rng = np.random.default_rng(725)
    x = rng.normal(size=(n, p))
    y = (x[:, 0] + rng.normal(size=n) > 0).astype(int)
    w = rng.uniform(.01, 2., n)
    w[::19] = 0.
    model = api.LogisticRegression(max_iter=500, tol=1e-7, fit_intercept=intercept).fit(
        x, y, sample_weight=w)
    beta = model.coef_.ravel()
    z = x @ beta + model.intercept_[0]
    residual = w * (expit(z) - y)
    grad = x.T @ residual + beta
    if intercept:
        grad = np.r_[grad, residual.sum()]
    loss = w @ np.logaddexp(0., (1 - 2 * y) * z) + beta @ beta / 2
    np.testing.assert_allclose([model.loss_, model.gradient_norm_],
                               [loss / w.sum(), abs(grad).max() / w.sum()], rtol=0., atol=1e-12)
    prob = model.predict_proba(x)
    np.testing.assert_allclose(prob[:, 1], expit(z), rtol=0., atol=1e-14)
    return [int(model.n_iter_[0]), model.loss_, model.gradient_norm_,
            digest(beta), digest(model.intercept_), digest(prob)]


def worker(install):
    api, identity = load(install)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        hist = [histogram(api, n, p, cls, weighted)
                for n, p in ((255, 128), (256, 127), (256, 128), (8192, 131), (8193, 128))
                for cls in (True, False) for weighted in (True, False)]
        binary = [logistic(api, n, p, bias) for n, p in ((4096, 30), (4097, 30), (8195, 35))
                  for bias in (True, False)]
        return identity, dict(histograms=hist, stages=stages(api), logistic=binary)


def main():
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(sys.argv[2]), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    (old, expected), (new, observed) = [
        json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--worker", str(path.resolve())],
                                           timeout=300))
        for path in (args.baseline, args.candidate)]
    if old[0] == new[0] or old[1] != new[1]:
        raise ValueError("need different native builds and identical wrappers")
    if expected != observed:
        raise ValueError("pilot changed fit or response")
    print("extensions:", old[0], new[0])
    print("identical controls:", {k: len(v) for k, v in observed.items()})


if __name__ == "__main__":
    main()
