"""Replay each short v9 Lloyd fit on the release test binary. Keep only timings and hashes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

from benchatlas_parity_report import V9, controls, reference, require


TEST = "cluster::centroid::profile::short_rows"
SOURCE = Path(__file__).resolve().parents[1] / "src/cluster/centroid/profile.rs"


def short_cases():
    return [r for r in controls("cluster", reference()[1]) if r["tag"] != "pixels"]


def measure(atlas, test, scratch):
    from benchatlas import cases, cpu_name, worker
    from benchatlas_iteration import digest
    import numpy as np
    from threadpoolctl import threadpool_limits

    refs = short_cases()
    binary = sha256(test.read_bytes()).hexdigest()
    head = dict(screen=V9, test=binary, threads=1, cpu=cpu_name(), python=platform.python_version(),
                numpy=np.__version__, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                source=sha256(SOURCE.read_bytes()).hexdigest(), clocks=["process_cpu_ns", "elapsed_ns"])
    rows = []
    with threadpool_limits(limits=1):
        for name in dict.fromkeys(r["name"] for r in refs):
            selected = (case for case in cases(atlas, name, ["cluster"]) if case.tag != "pixels")
            for case, ref in zip(selected, (r for r in refs if r["name"] == name), strict=True):
                data, nnz = worker.pack(case)
                require(case.tag == ref["tag"] and case.seed == ref["seed"]
                        and [*case.x.shape, len(case.q)] == ref["shape"] and not nnz
                        and all(case.source[k] == ref["source"][k] for k in ("revision", "hashes", "split"))
                        and sha256(data).hexdigest() == ref["sha256"]
                        and digest(case.truth) == ref["truth_sha256"], "changed v9 inputs")
                n, p, m = ref["shape"]
                ids = np.random.default_rng(case.seed).choice(n, 10, replace=False)
                start = case.x[ids].astype("<f8", copy=False).tobytes()
                with TemporaryDirectory(dir=scratch) as folder:
                    path = Path(folder) / "comparison"
                    env = dict(os.environ, RAYON_NUM_THREADS="1", BENCHATLAS_OUTPUT=str(path),
                               BENCHATLAS_SHAPE=json.dumps(ref["shape"]))
                    log = subprocess.check_output([test.resolve(), "--ignored", "--exact", "--nocapture", TEST],
                                                  env=env, input=data + start, timeout=300)
                    raw = path.read_bytes()
                trials = [json.loads(line[6:]) for line in log.splitlines() if line.startswith(b"trial=")]
                prediction = sha256(raw[:8*m]).hexdigest()
                centers = sha256(raw[8*m:]).hexdigest()
                control = ref["trials"][0]["rust"]
                require(len(raw) == 8 * (m + p * 10) and centers == control["centers_sha256"]
                        and prediction == ref["quality"]["rust"]["sha256"]
                        and len(trials) == 3 and all(t["steps"] == control["iterations"]
                                                   and t["inertia"] == control["inertia"] for t in trials),
                        f"{case.tag}: changed Lloyd state or response")
                rows.append(dict(tag=case.tag, inputs=ref["sha256"], prediction=prediction,
                                 centers=centers, trials=trials))
    require(sha256(test.read_bytes()).hexdigest() == binary, "changed test executable")
    return [head, *rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    results = measure(args.atlas, args.test, args.scratch.resolve(strict=True))
    with args.output.open("x") as out:
        for result in results:
            print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=out)
