"""Compare the two-indicator Ridge pilot to v9 and an independent sparse solve."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
import sys

from benchatlas_parity_report import (
    FROZEN, check_builds, check_digest, paired, recorder, report, require, validate_pairs, validate_phase,
)
from benchatlas_resume import records


ENGINES = ("baseline", "rust", "sklearn", "tight")
OPTIONS = dict(alpha=1.)
TIGHT = dict(OPTIONS, solver="sparse_cg", tol=1e-12, max_iter=2000)
CASES = {"movies": [80000, 2593, 20000], "repeated": [24000, 1200, 2000], "eight": [12000, 248, 563]}
# Freeze the synthetic controls as well as the measured MovieLens split.
# Hash the packed inputs, held-out targets and independent predictions in order.
SYNTHETIC = {
    "repeated": ({"seed": 729},
                 "dbe24ff1b646dc7611980cd84d1487d8821296132371534bab8bfa3b636405a0",
                 "94b2618a4de09fbd9d22580b6d5e4d75156dc96f451f4e5f13c0581ce9e42076",
                 "6b1cdf99b3a800cdb8c09266a8f5eb77323fcc982a8dcc46ceb9a20a2b9a4655"),
    "eight": ({"revision": "synthetic", "split": "first n rows; seed 594"},
              "bab00e6eb1d4724c90909d59dbde17fe33c3293821f541b6fee42deab3090604",
              "ada12c967b1c1729ba4e06d241a6d8060200ca26f3c854a62acc8f1e44894ec4",
              "79a34e139964c94d9195bb266134092ee2ab06d30ebd7ccc33952e627bea7946"),
}


def check(path):
    head, *rows = records(path.read_bytes())
    host, frozen = report.load([FROZEN])
    ref, = [r for r in frozen if r["name"] == "movies"]
    require(head["screen"] == sha256(FROZEN.read_bytes()).hexdigest() and head["worker"] == recorder()
            and head["script"] == script_hash(), "wrong sparse pilot source")
    require(all(head[k] == host[k] for k in ("host", "python", "cpu", "threads", "sklearn", "numpy",
                                              "scipy", "psutil")) and head["options"] == OPTIONS
            and head["tight"] == TIGHT and (head["rounds"], head["repeats"]) == (6, 3),
            "changed sparse pilot protocol")
    require([r["name"] for r in rows] == list(CASES), "incomplete sparse pilot")
    builds, rng = {}, Random(729)
    for row in rows:
        name, scores = row["name"], row["quality"]
        n, p, queries = row["shape"]
        require(row["shape"] == CASES[name] and row["nnz"] == (
            ref["nnz"] if name == "movies" else [s * (8 if name == "eight" else 2) for s in (n, queries)]),
            "unexpected sparse design")
        for key in ("sha256", "truth_sha256", "reference"):
            check_digest(row[key])
        if name == "movies":
            require(all(row[k] == ref[k] for k in ("sha256", "truth_sha256", "source"))
                    and scores["baseline"] == ref["quality"]["rust"]
                    and scores["sklearn"] == ref["quality"]["sklearn"], "changed MovieLens controls")
        else:
            require(tuple(row[k] for k in ("source", "sha256", "truth_sha256", "reference"))
                    == SYNTHETIC[name], "changed synthetic control")
        if name == "eight":
            require(scores["baseline"] == scores["rust"], "changed dense count-table path")
        require(0 <= row["residual"] <= 1e-7 and 0 < row["steps"] <= 4000
                and 0 < row["gram_nnz"] <= p * p, "invalid reference solve")
        errors = row["errors"]
        require(set(errors) == set(scores) == set(ENGINES)
                and all(0 <= d < float("inf") for d in errors.values())
                and max(errors["rust"], errors["tight"]) <= 1e-8, "invalid sparse precision")
        for score in scores.values():
            check_digest(score["sha256"])
            require(isfinite(score["score"]) and score["score"] >= 0, "invalid RMSE")
        validate_pairs(row["trials"], ENGINES, rng)
        for trial in row["trials"]:
            check_builds(trial, builds, False)
            require(builds["rust"][1] == builds["baseline"][1], "different Python wrappers")
            for run in trial.values():
                require(run["output_shape"] == [queries] and run["warnings"] == [], "invalid response")
                for phase in ("fit", "predict"):
                    validate_phase(run[phase])
        print(name, "reference steps / residual / Gram entries:", row["steps"], row["residual"], row["gram_nnz"])
        for engine in ENGINES:
            results = [t[engine] for t in row["trials"]]
            print(engine, "RMSE / max error:", scores[engine]["score"], errors[engine],
                  "fit and prediction CPU / elapsed ms:",
                  *[round(median(r[p][clock] for r in results), 4) for p in ("fit", "predict")
                    for clock in ("cpu_median_ms", "median_ms")],
                  "peak MiB:", round(median(max(r[p]["peak_mib"] for p in ("fit", "predict"))
                                            for r in results), 2))
            if engine != "rust":
                for phase in ("fit", "predict"):
                    print(phase, engine, *paired(row["trials"], phase, "rust", engine), sep=" | ")
    return builds


def script_hash():
    return sha256(Path(__file__).read_bytes() +
                  Path(__file__).with_name("benchatlas_sparse_ridge.py").read_bytes()).hexdigest()


def designs(atlas):
    from benchatlas import cases
    from benchatlas_sparse_ridge import synthetic
    from atlas.case import Case
    import numpy as np
    from scipy.sparse import csr_matrix

    yield from cases(atlas, "movies", None)
    n, p, q = CASES["repeated"]
    rng = np.random.default_rng(729)
    # Repeated edges and unused columns; hold out fresh draws from the same pool.
    pool = rng.integers(0, [400, 790], size=(6000, 2)) + [0, 400]
    cols = pool[rng.integers(len(pool), size=n + q)]
    x = csr_matrix((np.ones(cols.size), cols.ravel(), np.arange(0, cols.size + 1, 2)), shape=(n + q, p))
    y = 4 + x @ rng.normal(size=p) + rng.normal(scale=.3, size=n + q)
    yield Case("repeated", "ridge", "rmse", x[:n], y[:n], x[n:], y[n:], {"seed": 729})
    control = synthetic(12000, 248)
    control.name = "eight"
    yield control


def measure(case, baseline, rng):
    from benchatlas import __file__ as runner, engine_orders, quality, worker
    from atlas.ridge import sparse_reference
    from benchatlas_iteration import digest
    import numpy as np
    expected, residual, steps, nnz = sparse_reference(case)
    data, sizes = worker.pack(case)
    shape = [*case.x.shape, case.q.shape[0]]
    config = dict(shape=shape, nnz=sizes, targets=case.y.shape, module="linear_model", estimator="Ridge",
                  method="predict", check_bytecode=True, record_cpu=True, repeats=3)
    inputs, truth = sha256(data).hexdigest(), digest(case.truth)
    if case.name == "movies":
        ref, = [r for r in report.load([FROZEN])[1] if r["name"] == "movies"]
        require(inputs == ref["sha256"] and truth == ref["truth_sha256"] and case.source == ref["source"],
                "wrong MovieLens split")
    else:
        require((case.source, inputs, truth, digest(expected)) == SYNTHETIC[case.name],
                "changed synthetic control")
    scores, trials, errors, builds = {}, [], {}, {}
    for order in engine_orders(ENGINES, 6, rng, True):
        trial = {}
        for engine in order:
            cfg = dict(config, options=TIGHT if engine == "tight" else OPTIONS)
            name = "sklearn" if engine == "tight" else engine
            cmd = [sys.executable, "-B", runner, "--worker", name, json.dumps(cfg)]
            if engine == "baseline":
                cmd.append(str(baseline.resolve()))
            header, output = subprocess.check_output(cmd, input=data, timeout=600).split(b"\n", 1)
            trial[engine] = json.loads(header)
            values = np.frombuffer(output, "<f8")
            require(trial[engine]["output_shape"] == [shape[2]] and values.shape == expected.shape
                    and not trial[engine]["warnings"], "invalid response")
            score = dict(quality(case, values), sha256=digest(values))
            require(scores.setdefault(engine, score) == score, "changed output between rounds")
            errors[engine] = float(np.max(abs(values - expected)))
            if engine in ("rust", "tight"):
                require(errors[engine] <= 1e-8, "failed independent sparse comparison")
        check_builds(trial, builds, False)
        require(builds["rust"][1] == builds["baseline"][1], "different Python wrappers")
        trials.append(trial)
    return dict(name=case.name, source=case.source, sha256=inputs, truth_sha256=truth, shape=shape, nnz=sizes,
                quality=scores, errors=errors, residual=float(residual), steps=steps, gram_nnz=nnz,
                reference=digest(expected), trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if bool(args.atlas) != bool(args.baseline):
        parser.error("supply both --atlas and --baseline to record a new comparison")
    if args.atlas:
        from benchatlas import cpu_name
        import numpy
        import psutil
        import scipy
        import sklearn
        head = dict(screen=sha256(FROZEN.read_bytes()).hexdigest(), script=script_hash(), worker=recorder(),
                    cpu=cpu_name(), host=platform.platform(), python=platform.python_version(), threads=1,
                    sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=numpy.__version__,
                    psutil=psutil.__version__, options=OPTIONS, tight=TIGHT, rounds=6, repeats=3)
        with args.output.open("x") as f:
            print(json.dumps(head), file=f, flush=True)
            rng = Random(729)
            for case in designs(args.atlas):
                result = measure(case, args.baseline, rng)
                print(json.dumps(result, allow_nan=False), file=f, flush=True)
                print(case.name, result["errors"], flush=True)
    check(args.output)


if __name__ == "__main__":
    main()
