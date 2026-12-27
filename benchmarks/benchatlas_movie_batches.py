"""Retest the short Ridge phases with the same builds and outputs as the pair study."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys
import warnings

import benchatlas_movie_pairs as pairs
from benchatlas_parity_report import check_builds, paired, require, validate_pairs, validate_phase
from benchatlas_resume import records, same


# MovieLens already takes >100 ms per baseline fit. Only batch the short fits.
COUNTS = {"movies": (1, 128), "repeated": (8, 512), "eight": (16, 512)}
ENGINES = ("baseline", "rust")


def protocol(path):
    with redirect_stdout(io.StringIO()):
        builds = pairs.check(path)
    raw = path.read_bytes()
    head, *rows = records(raw)
    head.update(pairs_sha256=sha256(raw).hexdigest(), counts=COUNTS, seed=730,
                batch_script=sha256(Path(__file__).read_bytes()).hexdigest())
    return head, rows, builds


def check(path, original):
    header, refs, builds = protocol(original)
    head, *rows = records(path.read_bytes())
    require(same(head, header), "changed batch protocol")
    require([r["name"] for r in rows] == list(COUNTS), "missing batch workload")
    rng = Random(head["seed"])
    for row, ref in zip(rows, refs, strict=True):
        trials = row["trials"]
        validate_pairs(trials, ENGINES, rng)
        for trial in trials:
            check_builds(trial, builds, False)
            for e, run in trial.items():
                require(run["prediction"] == ref["quality"][e]["sha256"], "changed batch output")
                for phase in ("fit", "predict"):
                    validate_phase(run[phase])
        for phase, size in zip(("fit", "predict"), COUNTS[row["name"]]):
            print(row["name"], phase, size, *paired(trials, phase, "rust", "baseline"), sep=" | ")
            for e in ENGINES:
                print(e, "per call CPU / elapsed ms", *[
                    round(median(t[e][phase][k] for t in trials) / size, 5)
                    for k in ("cpu_median_ms", "median_ms")])
    return builds


def run(install, cfg):
    from benchatlas import worker
    from benchatlas_iteration import digest
    from benchatlas_press import load
    from workload_curve import measure
    from threadpoolctl import threadpool_limits

    api, identity = load(install)
    x, y, q = worker.unpack(sys.stdin.buffer, cfg)
    fits, queries = COUNTS[cfg["name"]]

    def batch(fn, count):
        for _ in range(count):
            result = fn()
        return result

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        fit, model = measure(lambda: batch(lambda: api.Ridge(**pairs.OPTIONS).fit(x, y), fits),
                             3, record_cpu=True)
        query, result = measure(lambda: batch(lambda: model.predict(q), queries), 3, record_cpu=True)
        require(result.shape == (q.shape[0],), "wrong batch response shape")
        return dict(fit=fit, predict=query, extension_sha256=identity[0], wrapper_sha256=identity[1],
                    prediction=digest(result))


def record(args):
    from benchatlas import cpu_name, engine_orders, worker
    from benchatlas_iteration import digest
    import numpy
    import psutil
    import scipy
    import sklearn

    head, refs, builds = protocol(args.original)
    host = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                psutil=psutil.__version__)
    require(all(head[k] == v for k, v in host.items()), "changed batch host")
    rng = Random(head["seed"])
    with args.output.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for case, ref in zip(pairs.designs(args.atlas), refs, strict=True):
            data, sizes = worker.pack(case)
            shape = [*case.x.shape, case.q.shape[0]]
            require(case.name == ref["name"] and case.source == ref["source"] and shape == ref["shape"]
                    and sizes == ref["nnz"] and sha256(data).hexdigest() == ref["sha256"]
                    and digest(case.truth) == ref["truth_sha256"], "changed batch inputs")
            cfg = dict(name=case.name, nnz=sizes, shape=shape, targets=case.y.shape)
            trials = []
            for order in engine_orders(ENGINES, 6, rng, True):
                trial = {}
                for e in order:
                    cmd = [sys.executable, "-B", __file__, "--worker", str(getattr(args, e).resolve()),
                           json.dumps(cfg)]
                    trial[e] = json.loads(subprocess.check_output(cmd, input=data, timeout=600))
                    require(trial[e]["prediction"] == ref["quality"][e]["sha256"], "changed batch output")
                check_builds(trial, builds, False)
                trials.append(trial)
            print(json.dumps(dict(name=case.name, trials=trials), allow_nan=False), file=out, flush=True)


def main():
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(run(sys.argv[2], json.loads(sys.argv[3])), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    for name in ("atlas", *ENGINES):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.atlas or args.baseline or args.rust:
        if not (args.atlas and args.baseline and args.rust):
            parser.error("recording requires --atlas, --baseline and --rust")
        record(args)
    check(args.output, args.original)


if __name__ == "__main__":
    main()
