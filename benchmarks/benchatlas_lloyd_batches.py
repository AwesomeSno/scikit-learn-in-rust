"""Check short Digits calls in batches across each of the three initializations."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import warnings

from benchatlas import cases, cpu_name, engine_orders, worker
from benchatlas_iteration import FROZEN, digest
from benchatlas_press import load
from workload_curve import measure
import numpy as np
from threadpoolctl import threadpool_limits


FITS, QUERIES = 8, 128


def repeat(f, n):
    for _ in range(n):
        result = f()
    return result


def run(install, refs):
    api, identity = load(install)
    data = sys.stdin.buffer.read()
    ref = refs[0]
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("changed Digits inputs")
    x, _, q = worker.unpack(BytesIO(data), dict(ref, targets=None))
    results = {}
    for row in refs:
        opts = row["options"]
        ids = np.random.default_rng(row["seed"]).choice(len(x), opts["n_clusters"], replace=False)
        start = x[ids].copy()
        fit, model = measure(lambda: repeat(lambda: api.KMeans(init=start, **opts).fit(x), FITS),
                             3, record_cpu=True)
        query, values = measure(lambda: repeat(lambda: model.predict(q), QUERIES), 3, record_cpu=True)
        control = row["trials"][0]["rust"]
        if (digest(values) != row["quality"]["rust"]["sha256"] or not np.array_equal(values, model.labels_)
                or digest(model.cluster_centers_) != control["centers_sha256"]
                or model.n_iter_ != control["iterations"] or model.inertia_ != control["inertia"]
                or not np.array_equal(start, x[ids])):
            raise ValueError("changed Lloyd fit or prediction")
        results[row["tag"]] = dict(fit=fit, predict=query, warnings=[], extension_sha256=identity[0],
                                   wrapper_sha256=identity[1])
    return results


def main():
    raw = FROZEN.read_bytes()
    refs = [r for r in map(json.loads, raw.splitlines()[1:]) if r["name"] == "digits"]
    if sys.argv[1:2] == ["--worker"]:
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error")
            print(json.dumps(run(sys.argv[2], refs), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample = next(cases(args.atlas, "digits", None))
    data, _ = worker.pack(sample)
    if len(refs) != 3 or any(r["sha256"] != sha256(data).hexdigest() or r["truth_sha256"] != digest(sample.truth)
                             or r["source"] != sample.source for r in refs):
        raise ValueError("unmatched Digits case")
    header = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, threads=1, rounds=6, repeats=3, fits=FITS, queries=QUERIES,
                  screen=sha256(raw).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as out:
        print(json.dumps(header), file=out, flush=True)
        for order in engine_orders(("baseline", "rust"), 6, random.Random(731), True):
            trial = {}
            for engine in order:
                cmd = [sys.executable, "-B", __file__, "--worker", str(getattr(args, engine).resolve())]
                trial[engine] = json.loads(subprocess.check_output(cmd, input=data, timeout=600))
            print(json.dumps(trial, allow_nan=False), file=out, flush=True)
            print(*order, flush=True)


if __name__ == "__main__":
    main()
