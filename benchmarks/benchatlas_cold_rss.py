"""Measure the MolHIV fit and Amazon query with fresh workers at each size."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys

from benchatlas_parity_report import (
    V9, check_builds, check_digest, recorder, reference, require, validate_pairs, validate_phase,
)
from benchatlas_resume import records, same


PHASE = {"mol": "fit", "amazon": "predict"}
DIVISORS = (8, 2, 1)
ENGINES = ("rust", "sklearn", "control")


def design(ref, divisor):
    n, p, q = ref["shape"]
    train = PHASE[ref["name"]] == "fit"
    if train:
        n //= divisor
    else:
        q //= divisor
    return dict(name=ref["name"], divisor=divisor, shape=[n, p, q], options=ref["options"],
                source_sha256=ref["sha256"], truth_sha256=ref["truth_sha256"],
                copy_bytes=8 * p * (n if train else q), output_bytes=8 * q * (2 if train else 1))


def protocol():
    host, frozen = reference()
    refs = {r["name"]: r for r in frozen if r["name"] in PHASE}
    require(len(refs) == len(PHASE), "missing memory controls")
    head = {k: host[k] for k in ("host", "cpu", "python", "numpy", "scipy", "sklearn", "psutil",
                                "pandas", "threads")}
    head.update(seed=735, repeats=3, rounds=6, screen=V9, worker=recorder(),
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    return head, refs


def check(path):
    head, *rows = records(path.read_bytes())
    expected, refs = protocol()
    require(same(head, expected), "changed memory protocol")
    rng, builds = Random(head["seed"]), {}
    designs = [design(refs[k], d) for k in PHASE for d in DIVISORS]
    require(len(rows) == len(designs), "incomplete size sweep")
    for row, cfg in zip(rows, designs, strict=True):
        name = cfg["name"]
        require(same(row["design"], cfg), "changed size or payload")
        check_digest(row["inputs"])
        require(set(row["outputs"]) == {"rust", "sklearn"}, "missing outputs")
        for e, digest in row["outputs"].items():
            check_digest(digest)
            if cfg["divisor"] == 1:
                require(row["inputs"] == refs[name]["sha256"]
                        and digest == refs[name]["quality"][e]["sha256"], "changed full case")
        trials = row["trials"]
        validate_pairs(trials, ENGINES, rng)
        for trial in trials:
            check_builds(trial, builds, False)
            check_builds({"rust": trial["control"]}, builds, False)
            for e, run in trial.items():
                if e == "control":
                    validate_phase(run["noop"], noop=True)
                    validate_phase(run["copy"])
                else:
                    require(run["warnings"] == [] and run["output"] == row["outputs"][e],
                            "inconsistent worker outputs")
                    for phase in ("fit", "predict"):
                        validate_phase(run[phase])
        print(name, cfg["shape"], "copy / output MiB",
              *[round(cfg[k] / 2**20, 3) for k in ("copy_bytes", "output_bytes")])
        for e, phase in (("control", "noop"), ("control", "copy"),
                         ("rust", PHASE[name]), ("sklearn", PHASE[name])):
            runs = [t[e][phase] for t in trials]
            delta = [r["extra_mib"] for r in runs]
            print(e, phase, "baseline, peak, increase [min, max] MiB; CPU, elapsed ms",
                  *[round(median(r[k] for r in runs), 4) for k in ("baseline_mib", "peak_mib", "extra_mib")],
                  [round(fn(delta), 4) for fn in (min, max)],
                  *[round(median(r[k] for r in runs), 4) for k in ("cpu_median_ms", "median_ms")])
    return builds


def control(config):
    from benchatlas import worker
    from atlas.builds import wrapper_digest
    from workload_curve import measure
    import sklearn_rust as api
    from threadpoolctl import threadpool_limits

    x, y, q = worker.unpack(sys.stdin.buffer, config)
    train = config["method"] == "predict_proba"
    rows = x if train else q
    # Separate the layout control from the cold public call. Nothing here
    # primes the allocator of either estimator worker.
    copy = (lambda: x.copy(order="F")) if train else (lambda: api.prepare_input(q))
    with threadpool_limits(limits=1):
        noop, _ = measure(lambda: rows, 3, record_cpu=True)
        stats, value = measure(copy, 3, record_cpu=True)
    require(value.shape == rows.shape, "incorrect copy")
    return dict(noop=noop, copy=stats, extension_sha256=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                wrapper_sha256=wrapper_digest(api, check_bytecode=True))


def compare(case, ref, divisor, rng):
    from benchatlas import __file__ as runner, engine_orders, settings, worker

    cfg = design(ref, divisor)
    n, _, q = cfg["shape"]
    sample = replace(case, x=case.x[:n], y=case.y[:n], q=case.q[:q])
    data, nnz = worker.pack(sample)
    module, estimator, method, options = settings(case, 1e-4)
    require(not nnz and options == ref["options"] == ref["sklearn_options"] and estimator == ref["estimator"],
            "changed estimator or settings")
    params = json.dumps(dict(module=module, estimator=estimator, method=method, options=options, nnz=nnz,
                             targets=[n], shape=cfg["shape"], repeats=3, check_bytecode=True, record_cpu=True))
    outputs, trials = {}, []
    for order in engine_orders(ENGINES, 6, rng, True):
        trial = {}
        for engine in order:
            if engine == "control":
                cmd = [sys.executable, "-B", __file__, "--control", params]
                trial[engine] = json.loads(subprocess.check_output(cmd, input=data, timeout=300))
                continue
            cmd = [sys.executable, "-B", runner, "--worker", engine, params]
            header, buffer = subprocess.check_output(cmd, input=data, timeout=900).split(b"\n", 1)
            run = json.loads(header)
            require(run.pop("output_shape") == ([q, 2] if method == "predict_proba" else [q])
                    and len(buffer) == cfg["output_bytes"] and not run["warnings"], "unexpected response")
            digest = sha256(buffer).hexdigest()
            require(outputs.setdefault(engine, digest) == digest, "unstable response")
            trial[engine] = dict(run, output=digest)
        trials.append(trial)
    return dict(design=cfg, inputs=sha256(data).hexdigest(), outputs=outputs, trials=trials)


def record(atlas, path):
    from benchatlas import cases, cpu_name, worker
    from benchatlas_iteration import digest
    import numpy
    import pandas
    import psutil
    import scipy
    import sklearn

    head, refs = protocol()
    host = dict(host=platform.platform(), cpu=cpu_name(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                psutil=psutil.__version__, pandas=pandas.__version__)
    require(all(head[k] == v for k, v in host.items()), "unexpected memory study host")
    rng = Random(head["seed"])
    with path.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for name in PHASE:
            ref = refs[name]
            case, = cases(atlas, name, None)
            require(sha256(worker.pack(case)[0]).hexdigest() == ref["sha256"]
                    and digest(case.truth) == ref["truth_sha256"] and case.source == ref["source"]
                    and [*case.x.shape, len(case.q)] == ref["shape"], "changed full split")
            for divisor in DIVISORS:
                row = compare(case, ref, divisor, rng)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(name, divisor, flush=True)


def main():
    if sys.argv[1:2] == ["--control"]:
        print(json.dumps(control(json.loads(sys.argv[2])), allow_nan=False))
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
