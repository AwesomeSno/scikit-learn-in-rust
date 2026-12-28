"""Compare cached paired AP with independent Fraction arithmetic in memory.

Build `cargo build --example paired_ap_probe` and pass the compiled binary.
No external packages or saved datasets are required.
"""
from fractions import Fraction
from itertools import groupby
import json
import random
import subprocess
import sys


def ap(rows):
    seen = hits = 0
    total = Fraction()
    for _, block in groupby(sorted(rows, key=lambda row: -row[1]), key=lambda row: row[1]):
        block = list(block)
        added = sum(row[0] for row in block)
        seen += len(block)
        hits += added
        total += added * Fraction(hits, seen)
    return total / hits if hits else None


def difference(case, counts):
    ordered = sorted(set(case["groups"]))
    multiplicity = dict(zip(ordered, counts))
    first, second = [], []
    for y, a, b, group in zip(case["y"], case["first"], case["second"], case["groups"]):
        for _ in range(multiplicity[group]):
            first.append((y, a))
            second.append((y, b))
    left, right = ap(first), ap(second)
    assert (left is None) == (right is None)
    return None if left is None else left - right


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_paired_ap.py path/to/paired_ap_probe")
    rng = random.Random(802)
    cases = []
    for _ in range(1_024):
        n = rng.randint(1, 16)
        groups = [rng.choice([3, 100, 4_294_967_295]) for _ in range(n)]
        keys = sorted(set(groups))
        counts = [0] * len(keys)
        for _ in keys:
            counts[rng.randrange(len(keys))] += 1
        cases.append({
            "y": [rng.randrange(2) for _ in range(n)],
            "first": [rng.choice([-0., 0., 1., 2., 3.]) for _ in range(n)],
            "second": [rng.choice([-0., 0., 1., 2., 3.]) for _ in range(n)],
            "groups": groups,
            "counts": counts,
        })
    payload = "".join(json.dumps(case, separators=(",", ":")) + "\n" for case in cases)
    completed = subprocess.run([sys.argv[1]], input=payload, text=True, capture_output=True,
                               timeout=120, check=True)
    results = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(results) == len(cases)
    supported = tied = undefined = 0
    for trial, (case, result) in enumerate(zip(cases, results)):
        keys = sorted(set(case["groups"]))
        assert result["groups"] == keys
        expected = difference(case, case["counts"])
        observed = difference(case, [1] * len(keys))
        if observed is None:
            assert result["observed"] is None
        else:
            assert abs(result["observed"] - float(observed)) < 1e-12
        if expected is None:
            assert result["difference"] is None and result["undefined"] == 1
            undefined += 1
        else:
            assert abs(result["difference"] - float(expected)) < 1e-12, trial
            assert (result["wins"], result["ties"], result["losses"]) == (
                int(expected > 0), int(expected == 0), int(expected < 0)), trial
            supported += 1
            tied += int(expected == 0)
    print(f"{len(cases)} rational cases, {supported} supported, {tied} exact ties, {undefined} undefined")


if __name__ == "__main__":
    main()
