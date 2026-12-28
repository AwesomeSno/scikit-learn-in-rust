"""Separate sparse Ridge conversion and response costs at the v7 query sizes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
import warnings

from benchatlas_parity_report import (
    FROZEN, check_builds, check_case, check_digest, paired, recorder, recording, reference,
    report, require, validate_pairs, validate_phase,
)
from benchatlas_resume import records, same


V7 = "39450da4bf8f742f85f2cbf0dcecd4ea42b88089f5279a9919825c67cb185b85"
FIELDS = {"taxi": 3, "rossmann": 8}
PHASES = ("public", "conversion", "native", "prepared")


def controls():
    path = FROZEN.parent.parent / "benchatlas-v7/screen.jsonl"
    require(sha256(path.read_bytes()).hexdigest() == V7, "changed v7 screen")
    historical = {r["name"]: r for r in report.load([path])[1] if r["model"] == "ridge"}
    host, rows = reference()
    refs = {r["name"]: r for r in rows if r["name"] in ("movies", *FIELDS)}
    for name, ref in refs.items():
        for field in ("sha256", "truth_sha256", "source", "shape", "nnz", "options", "sklearn_options"):
            require(same(historical[name][field], ref[field]), f"changed v7 control: {field}")
    return host, refs


def check_public(path):
    prior, refs = controls()
    host, rows = recording(path)
    expected = dict(prior, runner_sha256=recorder(), screen_sha256=V7, profile_csr=True, rounds=6, repeats=3,
                    baseline_revision=host["baseline_revision"], candidate_revision=host["candidate_revision"])
    require(same(host, expected) and host["candidate_revision"] and host["baseline_revision"]
            and host["candidate_revision"] != host["baseline_revision"], "unexpected CSR protocol")
    require([r["name"] for r in rows] == ["movies", "rossmann", "taxi"], "incomplete CSR study")
    rng, builds = Random(42), {}
    for row in rows:
        check_case(row, refs[row["name"]])
        require(row["quality"]["baseline"] == row["quality"]["rust"], "changed CSR predictions")
        trials = row["trials"]
        validate_pairs(trials, ("rust", "baseline", "sklearn"), rng)
        for trial in trials:
            check_builds(trial, builds, False)
            for e in ("baseline", "rust"):
                require("csr_conversion" in trial[e], "missing CSR measurements")
        for phase in ("fit", "predict"):
            for other in ("baseline", "sklearn"):
                print(row["name"], phase, other, *paired(trials, phase, "rust", other), sep=" | ")
    return builds


def design(ref):
    _, width, count = ref["shape"]
    fields = FIELDS[ref["name"]]
    require(count * fields == ref["nnz"][1], "unexpected number of stored values")
    return dict(name=ref["name"], width=width, fields=fields, train=8192,
                batches=[[1, 1024], [512, 256], [count, 4]])


def synthetic(cfg):
    from workload_curve import measure
    from atlas.builds import wrapper_digest
    import numpy as np
    from scipy.sparse import csr_matrix
    import sklearn_rust as api
    from sklearn_rust._base import _features
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(700)
    width, fields = cfg["width"], cfg["fields"]

    def indicators(n):
        bounds = np.linspace(0, width, fields + 1, dtype=np.int32)
        cols = rng.integers(bounds[:-1], bounds[1:], size=(n, fields), dtype=np.int32)
        offsets = np.arange(n + 1, dtype=np.int32) * fields
        return csr_matrix((np.ones(n * fields), cols.ravel(), offsets), shape=(n, width))

    def batch(fn, count):
        for _ in range(count):
            result = fn()
        return result

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        x = indicators(cfg["train"])
        y = 3. + x @ rng.normal(size=width)
        model = api.Ridge(alpha=1.).fit(x, y)
        native = model._fitted()
        full = indicators(cfg["batches"][-1][0])
        samples = []
        for n, calls in cfg["batches"]:
            q = full[:n]
            require(q.has_canonical_format and q.indices.dtype == np.int32, "unexpected CSR layout")
            expected = q @ model.coef_ + model.intercept_
            owned = api.prepare_input(q)
            phases = {}
            for name, fn in (("public", lambda: model.predict(q)), ("conversion", lambda: _features(q)),
                             ("native", lambda: native.predict(owned)), ("prepared", lambda: model.predict(owned))):
                phases[name], result = measure(lambda: batch(fn, calls), 3, record_cpu=True)
                if name == "conversion":
                    result = native.predict(result)
                np.testing.assert_array_equal(result, expected)
                del result
            samples.append(dict(rows=n, calls=calls, phases=phases,
                                indices=sha256(q.indices).hexdigest(), output=sha256(expected).hexdigest()))
        return dict(config=cfg, samples=samples, extension_sha256=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                    wrapper_sha256=wrapper_digest(api, check_bytecode=True))


def protocol():
    host, refs = controls()
    head = {k: host[k] for k in ("host", "cpu", "threads", "python", "numpy", "psutil", "scipy")}
    head.update(seed=700, screen=V7, worker=recorder(), script=sha256(Path(__file__).read_bytes()).hexdigest(),
                alpha=1., repeats=3)
    return head, [design(refs[name]) for name in FIELDS]


def check(path):
    expected, configs = protocol()
    head, *rows = records(path.read_bytes())
    require(same(head, expected) and len(rows) == len(configs), "changed synthetic protocol")
    builds = {}
    for row, cfg in zip(rows, configs, strict=True):
        check_builds({"rust": row}, builds, False)
        require(same(row["config"], cfg) and len(row["samples"]) == len(cfg["batches"]), "changed query sizes")
        for result, batch in zip(row["samples"], cfg["batches"], strict=True):
            phases = result["phases"]
            require(same([result["rows"], result["calls"]], batch) and set(phases) == set(PHASES),
                    "changed query batch")
            for k in ("indices", "output"):
                check_digest(result[k])
            for phase in phases.values():
                validate_phase(phase)
            for clock in ("cpu_median_ms", "median_ms"):
                print(cfg["name"], batch[0], clock, "microseconds per call", *[
                    round(1000 * phases[k][clock] / batch[1], 3) for k in PHASES])
    return builds


def record(path):
    from workload_curve import cpu_name
    import numpy
    import psutil
    import scipy

    head, configs = protocol()
    host = dict(cpu=cpu_name(), python=platform.python_version(), host=platform.platform(),
                numpy=numpy.__version__, scipy=scipy.__version__, psutil=psutil.__version__)
    require(all(head[k] == v for k, v in host.items()), "unexpected synthetic host")
    with path.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for cfg in configs:
            cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(cfg)]
            row = json.loads(subprocess.check_output(cmd, timeout=600))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(synthetic(json.loads(sys.argv[2])), allow_nan=False))
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--public", type=Path, help="also check a three-way --profile-csr recording")
    args = parser.parse_args()
    if args.record:
        record(args.synthetic)
    identity = check(args.synthetic)
    if args.public:
        require(check_public(args.public)["rust"] == identity["rust"], "different candidate builds")
