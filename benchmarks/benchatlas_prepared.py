"""Compare one and ten public queries with and without a retained Rust input."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import warnings

from benchatlas import cases, cpu_name, engine_orders, settings, worker
from benchatlas_iteration import FROZEN, digest
from atlas.builds import wrapper_digest
from workload_curve import measure
import numpy as np
import scipy
from threadpoolctl import threadpool_limits


TASKS = ("fraud", "har", "santander", "ieee", "news", "imdb", "movies", "rossmann", "taxi")


def query(call, rows, prepare, count):
    features = prepare(rows) if prepare else rows
    for _ in range(count):
        result = call(features)
    return result


def run(config, mode):
    import sklearn_rust as api
    x, y, q = worker.unpack(sys.stdin.buffer, config)
    if config["method"] == "predict_proba":
        y = y.astype(np.int64)
    model = getattr(api, config["estimator"])(**config["options"]).fit(x, y)
    call = getattr(model, config["method"])
    prepare = api.prepare_input if mode == "prepared" else None
    stats = dict(extension=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                 wrappers=wrapper_digest(api, check_bytecode=True))
    for count, key in ((1, "one"), (10, "ten")):
        stats[key], result = measure(lambda: query(call, q, prepare, count), 3, record_cpu=True)
        if digest(result) != config["prediction"]:
            raise ValueError("changed query output")
        del result
    if prepare:
        stats["conversion"], q = measure(lambda: prepare(q), 3, record_cpu=True)
        stats["retained"], result = measure(lambda: call(q), 3, record_cpu=True)
        if digest(result) != config["prediction"]:
            raise ValueError("changed retained output")
    return stats


def compare(case, row, rng, build):
    data, nnz = worker.pack(case)
    _, name, method, options = settings(case, 1e-4)
    if (sha256(data).hexdigest() != row["sha256"] or digest(case.truth) != row["truth_sha256"]
            or options != row["options"] or row["estimator"] != name
            or any(case.source.get(k) != row["source"].get(k)
                   for k in ("revision", "hashes", "split"))):
        raise ValueError("unexpected input, recipe or split")
    config = dict(estimator=name, options=options, method=method, targets=case.y.shape,
                  shape=[*case.x.shape, case.q.shape[0]], nnz=nnz, prediction=row["quality"]["rust"]["sha256"])
    trials = []
    for order in engine_orders(("array", "prepared"), 6, rng, True):
        trial = {}
        for mode in order:
            cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(config), mode]
            stats = json.loads(subprocess.check_output(cmd, input=data, timeout=600))
            for key in ("extension", "wrappers"):
                value = stats.pop(key)
                if build.setdefault(key, value) != value:
                    raise ValueError("inconsistent wheel")
            trial[mode] = stats
        trials.append(trial)
    return dict(name=case.name, sha256=row["sha256"], truth_sha256=row["truth_sha256"],
                config=config, build=build, trials=trials)


def main():
    if sys.argv[1:2] == ["--worker"]:
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error")
            print(json.dumps(run(json.loads(sys.argv[2]), sys.argv[3]), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = FROZEN.read_bytes()
    frozen = {(r["name"], r["model"]): r for r in map(json.loads, raw.splitlines()[1:])}
    with args.output.open("x") as out:
        header = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                      numpy=np.__version__, scipy=scipy.__version__, threads=1, rounds=6, repeats=3,
                      screen=sha256(raw).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest(),
                      tasks=args.datasets)
        print(json.dumps(header), file=out, flush=True)
        rng, build = random.Random(749), {}
        for name in args.datasets:
            case, = cases(args.atlas, name, ["linear"] if name in TASKS[:4] else None)
            result = compare(case, frozen[name, case.model], rng, build)
            print(json.dumps(result, allow_nan=False), file=out, flush=True)
            print(name, len(result["trials"]), flush=True)


if __name__ == "__main__":
    main()
