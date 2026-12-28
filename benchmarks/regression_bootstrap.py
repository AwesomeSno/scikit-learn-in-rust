"""Measure whole-item resampling on unequal groups, or check a published run."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from grouped_costs import measure


SIZES = {"few": (16384, 16), "medium": (16384, 128), "many": (16384, 1024), "long": (65536, 128)}
# RandomState(42).randint(G, size=(2000, G)), summing integer per-item
# reductions in absolute and squared residuals (the two signs suffice).
JOINT_WINS = {"few": 890, "medium": 901, "many": 968, "long": 872}


def order():
    for i in range(6):
        for mode in SIZES if i % 2 == 0 else reversed(SIZES):
            yield i, mode


def record(path, binary):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("expected macOS or Linux peak RSS units")
    with path.open("x") as out:
        for i, mode in order():
            n, groups = SIZES[mode]
            row = dict(round=i, rows=n, items=groups, draws=2000, seed=42, threads=1,
                       **measure(binary.resolve(), mode))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


def check(path):
    runs = {mode: [] for mode in SIZES}
    with path.open() as stream:
        for (i, mode), line in zip(order(), stream, strict=True):
            r = json.loads(line)
            if ((r["round"], r["mode"], r["rows"], r["items"], r["draws"], r["seed"], r["threads"])
                    != (i, mode, *SIZES[mode], 2000, 42, 1)
                    or len(r["elapsed_ms"]) != 3
                    or not all(isfinite(v) and v > 0 for v in
                               [*r["elapsed_ms"], r["process_cpu_ms"], r["peak_mib"]])
                    or r["result"] != JOINT_WINS[mode]):
                raise ValueError(f"invalid {mode} record")
            runs[mode].append(r)
    print("rows items both_better elapsed_ms [min, max] process_cpu_ms peak_mib")
    for mode, samples in runs.items():
        wins, = {int(s["result"]) for s in samples}
        wall = [median(s["elapsed_ms"]) for s in samples]
        cpu = median(s["process_cpu_ms"] for s in samples)
        peak = median(s["peak_mib"] for s in samples)
        print(*SIZES[mode], wins, f"{median(wall):.3f} [{min(wall):.3f}, {max(wall):.3f}] {cpu:.3f} {peak:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--binary", type=Path, help="measure a release executable into a new file")
    args = parser.parse_args()
    if args.binary:
        record(args.path, args.binary)
    check(args.path)
