"""Retest the two Rust wheels on ordinary CSR calls, with longer query batches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
import warnings

from benchatlas_parity_report import V9, check_builds, paired, recorder, require, validate_pairs, validate_phase
from benchatlas_resume import records, same
from benchatlas_sparse_queries import V7, controls


COUNTS = dict(movies=128, rossmann=32, taxi=8)
ENGINES = ("baseline", "rust")
PHASES = ("fit", "predict", "conversion", "native")


def protocol():
    host, refs = controls()
    head = {k: host[k] for k in ("cpu", "host", "threads", "python", "numpy", "scipy",
                                 "pandas", "pyarrow", "psutil", "sklearn")}
    scripts = [Path(__file__), Path(__file__).with_name("benchatlas_press.py")]
    head.update(counts=COUNTS, seed=700, rounds=6, repeats=3, v7=V7, v9=V9, worker=recorder(),
                script=sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest())
    return head, refs


def check(path):
    head, *rows = records(path.read_bytes())
    expected, refs = protocol()
    require(same(head, expected) and [r["name"] for r in rows] == list(COUNTS), "changed CSR batches")
    builds, rng = {}, Random(head["seed"])
    for row in rows:
        name = row["name"]
        ref = refs[name]
        require(all(same(row[k], ref[k]) for k in ("sha256", "truth_sha256", "options", "shape", "nnz")),
                "changed sparse batch inputs")
        trials = row["trials"]
        validate_pairs(trials, ENGINES, rng)
        for trial in trials:
            check_builds(trial, builds, False)
            for run in trial.values():
                require(run["prediction"] == ref["quality"]["rust"]["sha256"], "changed batch prediction")
                for phase in PHASES:
                    require(phase in run, "missing sparse phase")
                    validate_phase(run[phase])
        for phase in PHASES:
            count = 1 if phase == "fit" else COUNTS[name]
            print(name, phase, count, *paired(trials, phase, "rust", "baseline"), sep=" | ")
            for e in ENGINES:
                print(e, "per call CPU / elapsed ms", *[
                    round(median(t[e][phase][k] for t in trials) / count, 5)
                    for k in ("cpu_median_ms", "median_ms")])
    return builds


def run(install, name):
    from benchatlas import worker
    from benchatlas_press import load
    from workload_curve import measure
    from threadpoolctl import threadpool_limits

    head, refs = protocol()
    ref = refs[name]
    api, identity = load(install)
    from sklearn_rust._base import _features

    x, y, q = worker.unpack(sys.stdin.buffer, dict(ref, targets=ref["target_shape"]))
    stats = dict(extension_sha256=identity[0], wrapper_sha256=identity[1])

    def time(phase, call):
        def batch():
            for _ in range(COUNTS[name] - 1):
                call()
            return call()

        stats[phase], result = measure(batch, head["repeats"], record_cpu=True)
        return result

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        stats["fit"], model = measure(lambda: api.Ridge(**ref["options"]).fit(x, y),
                                      head["repeats"], record_cpu=True)
        result = time("predict", lambda: model.predict(q))
        stats["prediction"] = sha256(result).hexdigest()
        require(result.shape == (q.shape[0],) and stats["prediction"] == ref["quality"]["rust"]["sha256"],
                "unexpected public predictions")
        del result
        owned = time("conversion", lambda: _features(q))
        predict = model._fitted().predict
        native = time("native", lambda: predict(owned))
        require(native.shape == (q.shape[0],) and sha256(native).hexdigest() == stats["prediction"],
                "unexpected native predictions")
    return stats


def record(args):
    from benchatlas import cases, cpu_name, engine_orders, settings, worker
    from benchatlas_iteration import digest
    import numpy
    import pandas
    import psutil
    import pyarrow
    import scipy
    import sklearn

    head, refs = protocol()
    host = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                pyarrow=pyarrow.__version__, psutil=psutil.__version__, sklearn=sklearn.__version__)
    require(all(head[k] == v for k, v in host.items()), "changed batch host")
    builds, rng = {}, Random(head["seed"])
    with args.output.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for name in COUNTS:
            case, = cases(args.atlas, name, None)
            ref = refs[name]
            data, nnz = worker.pack(case)
            row = dict(name=name, nnz=nnz, shape=[*case.x.shape, case.q.shape[0]],
                       options=settings(case, 1e-4)[3], sha256=sha256(data).hexdigest(),
                       truth_sha256=digest(case.truth))
            require(case.source == ref["source"] and all(same(v, ref[k]) for k, v in row.items()),
                    "unexpected sparse inputs")
            del case
            row["trials"] = []
            for order in engine_orders(ENGINES, head["rounds"], rng, True):
                trial = {}
                for e in order:
                    cmd = [sys.executable, "-B", __file__, "--worker", str(getattr(args, e).resolve()), name]
                    trial[e] = json.loads(subprocess.check_output(cmd, input=data, timeout=600))
                check_builds(trial, builds, False)
                row["trials"].append(trial)
            del data
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(name, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(run(*sys.argv[2:]), allow_nan=False))
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public", type=Path, help="check both wheels against the three-engine study")
    for name in ("atlas", *ENGINES):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.atlas or args.baseline or args.rust:
        if not (args.atlas and args.baseline and args.rust):
            parser.error("recording requires --atlas, --baseline and --rust")
        record(args)
    identity = check(args.output)
    if args.public:
        from benchatlas_sparse_queries import check_public
        require(identity == check_public(args.public), "different sparse comparison wheels")
