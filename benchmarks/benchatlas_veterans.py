"""Retest the five short logistic folds in batches, without changing the split."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
import warnings

from benchatlas_parity_report import (
    V9, check_builds, paired, recorder, reference, require, validate_pairs, validate_phase,
)
from benchatlas_resume import records, same


ENGINES = ("baseline", "rust", "sklearn")
COUNTS = {"fit": 8, "predict": 512, "train_input": 8, "query_input": 512, "owned": 512}


def protocol():
    host, rows = reference()
    refs = {r["tag"]: r for r in rows if r["name"] == "veterans"}
    head = {k: host[k] for k in ("cpu", "host", "threads", "python", "numpy", "scipy", "sklearn",
                                 "pandas", "psutil")}
    head.update(rounds=6, repeats=3, seed=725, screen=V9, counts=COUNTS, worker=recorder(),
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    return head, refs


def check(path):
    expected, refs = protocol()
    head, *trials = records(path.read_bytes())
    require(same(head, expected), "changed logistic batch protocol")
    validate_pairs(trials, ENGINES, Random(head["seed"]))
    builds = {}
    for trial in trials:
        check_builds(trial, builds, False)
        require(builds["rust"][1] == builds["baseline"][1], "changed logistic wrappers")
        for engine, run in trial.items():
            sk = engine == "sklearn"
            key = "sklearn" if sk else "rust"
            require(list(run["folds"]) == list(refs), "missing or reordered folds")
            for tag, result in run["folds"].items():
                ref = refs[tag]
                require(result["inputs"] == ref["sha256"] and result["truth"] == ref["truth_sha256"]
                        and result["prediction"] == ref["quality"][key]["sha256"]
                        and result["steps"] == ref["trials"][0][key]["iterations"], "changed fold control")
                require(set(result["phases"]) == ({"fit", "predict"} if sk else set(COUNTS)),
                        "missing logistic phase")
                for phase in result["phases"].values():
                    validate_phase(phase)
    for tag in refs:
        calls = [{e: t[e]["folds"][tag]["phases"] for e in ENGINES} for t in trials]
        for phase in ("fit", "predict"):
            for other in ("baseline", "sklearn"):
                print(tag, phase, other, *paired(calls, phase, "rust", other), sep=" | ")
    return builds


def run(install):
    from benchatlas import worker
    from benchatlas_iteration import digest
    from benchatlas_press import load
    from workload_curve import measure
    import numpy as np
    from threadpoolctl import threadpool_limits

    api, identity = load(install)
    result = dict(folds={})
    if install:
        from sklearn_rust._base import _features
        result.update(extension_sha256=identity[0], wrapper_sha256=identity[1])
    head, refs = protocol()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        for tag, ref in refs.items():
            n, p, q = ref["shape"]
            raw = sys.stdin.buffer.read(8 * (n * p + n + q * p))
            inputs = sha256(raw).hexdigest()
            require(inputs == ref["sha256"], "changed fold data")
            x, y, query = worker.unpack(BytesIO(raw), dict(ref, targets=ref["target_shape"]))
            labels = y.astype(np.int64)
            phases = {}

            def time(name, call):
                def batch():
                    for _ in range(COUNTS[name]):
                        value = call()
                    return value

                phases[name], value = measure(batch, head["repeats"], record_cpu=True)
                return value

            model = time("fit", lambda: api.LogisticRegression(**ref["options"]).fit(x, labels))
            output = time("predict", lambda: model.predict_proba(query))
            require(output.shape == (q, 2) and list(model.classes_) == [0, 1], "invalid class probabilities")
            if install:
                time("train_input", lambda: _features(x))
                owned = time("query_input", lambda: _features(query))
                native = model._fitted()
                np.testing.assert_array_equal(time("owned", lambda: native.scores(owned, "probability")), output)
            result["folds"][tag] = dict(inputs=inputs, truth=ref["truth_sha256"], prediction=digest(output),
                                        steps=int(model.n_iter_[0]), phases=phases)
        require(not sys.stdin.buffer.read(1), "unexpected extra fold")
    return result


def record(args):
    from benchatlas import cases, cpu_name, engine_orders, settings, worker
    from benchatlas_iteration import digest
    import numpy
    import pandas
    import psutil
    import scipy
    import sklearn

    head, refs = protocol()
    host = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                pandas=pandas.__version__, psutil=psutil.__version__)
    require(all(head[k] == v for k, v in host.items()), "unexpected logistic batch host")
    data = bytearray()
    for case, ref in zip(cases(args.atlas, "veterans", None), refs.values(), strict=True):
        buf, nnz = worker.pack(case)
        require(not nnz and case.tag == ref["tag"] and case.source == ref["source"]
                and settings(case, 1e-4)[3] == ref["options"] == ref["sklearn_options"]
                and sha256(buf).hexdigest() == ref["sha256"] and digest(case.truth) == ref["truth_sha256"],
                "unexpected Veterans split")
        data.extend(buf)
    with args.output.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for order in engine_orders(ENGINES, head["rounds"], Random(head["seed"]), True):
            trial = {}
            for engine in order:
                install = "" if engine == "sklearn" else str(getattr(args, engine).resolve())
                cmd = [sys.executable, "-B", __file__, "--worker", install]
                trial[engine] = json.loads(subprocess.check_output(cmd, input=data, timeout=600))
            print(json.dumps(trial, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(run(sys.argv[2]), allow_nan=False))
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for name in ("atlas", "baseline", "rust"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.atlas or args.baseline or args.rust:
        if not (args.atlas and args.baseline and args.rust):
            parser.error("recording requires --atlas, --baseline and --rust")
        record(args)
    check(args.output)
