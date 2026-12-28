"""Check default Ridge search and prediction timings in longer, paired batches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

from benchatlas_press import (GRIDS, SHORT, atlas_digits, cpu_name, data, digest, engine_orders,
                              load, measure, runner_hash)
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits


SEARCHES, PREDICTIONS, REPEATS = 10, 100, 9


def run(cfg):
    api, identity = load(cfg["install"])
    with np.load(cfg["source"]) as archive:
        x, y, q, truth = archive.values()
    if list(map(digest, (x, y, q, truth))) != cfg["hashes"]:
        raise ValueError("different worker inputs")
    cls = api.RidgeCV if cfg["name"] == "regression" else api.RidgeClassifierCV

    def search():
        for _ in range(SEARCHES):
            model = cls(alphas=GRIDS["default"]).fit(x, y)
            result = model.predict(q)
        return model, result

    total, (model, result) = measure(search, REPEATS, record_cpu=True)

    def predict():
        for _ in range(PREDICTIONS):
            prediction = model.predict(q)
        return prediction

    response, prediction = measure(predict, REPEATS, record_cpu=True)
    np.testing.assert_array_equal(prediction, result)
    return dict(identity=identity, total=total, response=response, alpha=float(model.alpha_),
                scores_sha256=digest(model.scores_.ravel()), prediction_sha256=digest(prediction))


def compare(args, directory, out):
    raw = args.paired.read_bytes()
    h, *rows = map(json.loads, raw.splitlines())
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__)
    if (h["runner_sha256"] != runner_hash() or h["cpu"] != cpu_name() or h["host"] != platform.platform()
            or any(h[key] != value for key, value in versions.items())
            or [(r["name"], r["round"]) for r in rows] != [(n, i) for n in SHORT for i in range(1, 7)]
            or h["grids"]["default"] != GRIDS["default"] or h["threads"] != 1 or h["rounds"] != 6):
        raise ValueError("paired recording does not match the current setup")
    header = dict(paired_sha256=sha256(raw).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  runner_sha256=runner_hash(), cpu=h["cpu"], host=h["host"], hashes=h["hashes"],
                  threads=1, rounds=6, repeats=REPEATS, grid="default", searches=SEARCHES,
                  predictions=PREDICTIONS, **versions)
    print(json.dumps(header), file=out, flush=True)
    engines = {"baseline": args.baseline.resolve(), "rust": args.rust.resolve()}
    for name in SHORT:
        arrays = atlas_digits(args.atlas)[0] if name == "digits" else data(name, None)
        path = directory / f"{name}.npz"
        np.savez(path, *arrays)
        group = [r for r in rows if r["name"] == name]
        for i, order in enumerate(engine_orders(engines, 6, random.Random(42), True), 1):
            results = {}
            for engine in order:
                cfg = dict(name=name, install=str(engines[engine]), source=str(path), hashes=h["hashes"][name])
                cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(cfg)]
                r = results[engine] = json.loads(subprocess.check_output(cmd, timeout=180))
                control = group[i - 1]["results"][engine]
                expected = control["grids"]["default"]
                if r["identity"] != control["identity"] or any(
                        r[k] != expected[k] for k in ("alpha", "scores_sha256", "prediction_sha256")):
                    raise ValueError("wheel, penalty, scores or predictions changed")
            print(json.dumps(dict(name=name, round=i, results=results), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        if sys.argv[1:2] == ["--worker"]:
            print(json.dumps(run(json.loads(sys.argv[2])), allow_nan=False))
            sys.exit()
        parser = argparse.ArgumentParser(description=__doc__)
        for option in ("--atlas", "--baseline", "--rust", "--paired", "--output"):
            parser.add_argument(option, type=Path, required=True)
        args = parser.parse_args()
        with TemporaryDirectory() as work, args.output.open("x") as out:
            compare(args, Path(work), out)
