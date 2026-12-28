"""Repeat short one- and ten-query workflows, paying for every new snapshot."""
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
    V9, check_builds, paired, recorder, reference, require, validate_pairs, validate_phase,
)
from benchatlas_resume import records, same


TASKS = ("movies", "rossmann")
MODES = ("array", "prepared")
BATCHES = {"one": 64, "ten": 8}


def protocol():
    host, frozen = reference()
    refs = {r["name"]: r for r in frozen if r["name"] in TASKS and r["estimator"] == "Ridge"}
    head = {k: host[k] for k in ("cpu", "host", "threads", "python", "numpy", "scipy", "pandas", "psutil")}
    scripts = [Path(__file__), Path(__file__).with_name("benchatlas_prepared.py")]
    head.update(seed=749, repeats=3, rounds=6, sizes=BATCHES, screen=V9, worker=recorder(),
                script=sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest())
    return head, refs


def check(path):
    head, *rows = records(path.read_bytes())
    expected, refs = protocol()
    require(same(head, expected) and [r["name"] for r in rows] == list(TASKS), "changed snapshot batches")
    rng, builds = Random(head["seed"]), {}
    for row in rows:
        ref = refs[row["name"]]
        require(all(same(row[k], ref[k]) for k in ("shape", "nnz", "options", "sha256", "truth_sha256")),
                "changed batch control")
        validate_pairs(row["trials"], MODES, rng)
        for trial in row["trials"]:
            for run in trial.values():
                check_builds({"rust": run}, builds, False)
                for key in BATCHES:
                    require(run[key]["prediction"] == ref["quality"]["rust"]["sha256"], "wrong prediction")
                    validate_phase(run[key])
        for key in BATCHES:
            print(row["name"], key, *paired(row["trials"], key, "prepared", "array"), sep=" | ")
    return builds


def run(config, mode):
    from benchatlas import worker
    from benchatlas_iteration import digest
    from benchatlas_prepared import query
    from workload_curve import measure
    from atlas.builds import wrapper_digest
    import sklearn_rust as api
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        x, y, q = worker.unpack(sys.stdin.buffer, config)
        predict = api.Ridge(**config["options"]).fit(x, y).predict
        prepare = api.prepare_input if mode == "prepared" else None
        stats = dict(extension_sha256=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                     wrapper_sha256=wrapper_digest(api, check_bytecode=True))

        def batch(count, workflows):
            for _ in range(workflows):
                result = query(predict, q, prepare, count)
            return result

        for key, count in (("one", 1), ("ten", 10)):
            timing, values = measure(lambda: batch(count, BATCHES[key]), 3, record_cpu=True)
            require(values.shape == (q.shape[0],), "wrong prediction shape")
            stats[key] = dict(timing, prediction=digest(values))
            del values
        return stats


def record(atlas, path):
    from benchatlas import cases, cpu_name, engine_orders, settings, worker
    from benchatlas_iteration import digest
    import numpy
    import pandas
    import psutil
    import scipy

    head, refs = protocol()
    host = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                psutil=psutil.__version__)
    require(all(head[k] == v for k, v in host.items()), "changed batch host")
    rng = Random(head["seed"])
    with path.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for name in TASKS:
            case, = cases(atlas, name, None)
            ref = refs[name]
            data, nnz = worker.pack(case)
            row = dict(name=name, nnz=nnz, shape=[*case.x.shape, case.q.shape[0]],
                       options=settings(case, 1e-4)[3], sha256=sha256(data).hexdigest(),
                       truth_sha256=digest(case.truth))
            require(case.source == ref["source"] and all(same(v, ref[k]) for k, v in row.items()),
                    "unexpected snapshot data")
            config = json.dumps(dict(row, targets=case.y.shape))
            row["trials"] = []
            for order in engine_orders(MODES, 6, rng, True):
                trial = {}
                for mode in order:
                    command = [sys.executable, "-B", __file__, "--worker", config, mode]
                    trial[mode] = json.loads(subprocess.check_output(command, input=data, timeout=600))
                row["trials"].append(trial)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


def main():
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(run(json.loads(sys.argv[2]), sys.argv[3]), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path)
    args = parser.parse_args()
    if args.atlas:
        record(args.atlas, args.output)
    check(args.output)


if __name__ == "__main__":
    main()
