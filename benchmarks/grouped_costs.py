"""Compare grouped_costs modes in fresh Linux or macOS processes, one thread each."""
import argparse
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


def measure(binary, mode):
    # The child prints only three short lines. wait4 attributes peak RSS
    # and CPU to this process alone, including input construction and exit.
    with subprocess.Popen([binary, mode], stdout=subprocess.PIPE, text=True,
                          env=dict(os.environ, RAYON_NUM_THREADS="1",
                                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                   VECLIB_MAXIMUM_THREADS="1")) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise RuntimeError(f"{mode}: failed with status {child.returncode}")
        rows = [list(map(float, line.split())) for line in child.stdout]
    if (len(rows) != 3 or any(len(r) != 2 or not all(map(isfinite, r)) or r[0] <= 0 for r in rows)
            or len({v for _, v in rows}) != 1):
        raise ValueError(f"{mode}: invalid times or changed output")
    return dict(mode=mode, elapsed_ms=[t for t, _ in rows], result=rows[0][1],
                process_cpu_ms=1000 * (usage.ru_utime + usage.ru_stime),
                peak_mib=usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("expected macOS or Linux peak RSS units")
    modes = ["small", "medium", "large", "long", "lazy", "copy",
             "ties", "ties-weighted", "continuous", "continuous-weighted"]
    runs = {mode: [] for mode in modes}
    with args.output.open("x") as out:
        for index in range(6):
            for mode in modes if index % 2 == 0 else reversed(modes):
                sample = measure(args.binary.resolve(), mode)
                runs[mode].append(sample)
                print(json.dumps(dict(round=index, **sample), allow_nan=False), file=out, flush=True)
        for key in modes:
            if len({r["result"] for r in runs[key]}) != 1:
                raise ValueError(f"{key}: output changed across processes")
        for a, b in [("lazy", "copy"), ("ties", "ties-weighted"),
                     ("continuous", "continuous-weighted")]:
            if abs(runs[a][0]["result"] - runs[b][0]["result"]) > 1e-12:
                raise ValueError(f"unequal checksums for {a} and {b}")
    print("mode,elapsed_ms,process_cpu_ms,peak_mib,result")
    for mode, samples in runs.items():
        wall = median(median(s["elapsed_ms"]) for s in samples)
        cpu = median(s["process_cpu_ms"] for s in samples)
        peak = median(s["peak_mib"] for s in samples)
        print(f"{mode},{wall:.3f},{cpu:.3f},{peak:.3f},{samples[0]['result']:.12g}")


if __name__ == "__main__":
    main()
