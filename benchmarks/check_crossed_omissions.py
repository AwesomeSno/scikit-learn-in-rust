"""Compare crossed omissions with independent filtering of invented rows."""
import argparse
from fractions import Fraction
import json
import math
import random
import struct
import subprocess


def losses(rows):
    if not rows:
        return None
    count = len(rows)
    first = [abs(Fraction(a) - Fraction(y)) for _, _, y, a, _ in rows]
    second = [abs(Fraction(b) - Fraction(y)) for _, _, y, _, b in rows]
    mae = float((sum(first) - sum(second)) / count)
    rmse = math.sqrt(float(sum(x * x for x in first) / count))
    rmse -= math.sqrt(float(sum(x * x for x in second) / count))
    return [mae, rmse]


def reference(case):
    y, first, second, left, right = case
    rows = list(zip(left, right, y, first, second))
    cells = []
    for l, r in sorted(set(zip(left, right))):
        retained = [row for row in rows if row[:2] != (l, r)]
        cells.append([l, r, len(rows) - len(retained), len(retained), losses(retained)])

    def axis(index):
        result = []
        for key in sorted({row[index] for row in rows}):
            retained = [row for row in rows if row[index] != key]
            result.append([key, len(rows) - len(retained), len(retained), losses(retained)])
        return result

    return {"observed": losses(rows), "cells": cells, "left": axis(0), "right": axis(1)}


def generate(rng, maximum):
    n = rng.randint(1, 28)
    y = [rng.randint(-30, 30) for _ in range(n)]
    first = [y[i] + rng.randint(-20, 20) for i in range(n)]
    second = [y[i] + rng.randint(-20, 20) for i in range(n)]
    if rng.randrange(8) == 0:
        second = first.copy()
    left = [rng.choice((0, 9, 70, maximum)) for _ in range(n)]
    right = [rng.choice((1, 7, 81, maximum)) for _ in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    return [[values[i] for i in order] for values in (y, first, second, left, right)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    maximum = (1 << (8 * struct.calcsize("P"))) - 1
    rows = [
        (0, 0, 30, 37, 32), (0, 1, 30, 32, 36), (1, 0, 30, 32, 36),
        (1, 1, 30, 37, 32), (1, 2, 30, 32, 32), (2, 1, 30, 32, 32),
        (0, 0, 30, 37, 32),
    ]
    issue = [[row[i] for row in rows] for i in (2, 3, 4, 0, 1)]
    swapped = [issue[0], issue[2], issue[1], issue[3], issue[4]]
    sparse = [issue[0][::-1], issue[1][::-1], issue[2][::-1],
              [[9, 70, maximum][i] for i in issue[3][::-1]],
              [[7, 81, maximum][i] for i in issue[4][::-1]]]
    cases = [issue, swapped, sparse, [[0.], [3.], [3.], [maximum], [maximum]]]
    rng = random.Random(824)
    cases.extend(generate(rng, maximum) for _ in range(400))
    invalid = [
        [[], [], [], [], []],
        [[0., 1.], [0.], [0., 1.], [0, 1], [0, 1]],
        [[0., 1.], [0., 1.], [0., 1.], [0], [0, 1]],
        [[0., 1.], [0., 1.], [0., 1.], [0, 1], [0]],
        [[0.], [0.], [0.], [-1], [0]],
    ]
    request = "".join(json.dumps(case, allow_nan=False) + "\n" for case in cases + invalid)
    result = subprocess.run([args.exe], input=request, capture_output=True, text=True,
                            check=True, timeout=120)
    lines = result.stdout.splitlines()
    assert len(lines) == len(cases) + len(invalid)
    max_error, checked = 0., 0

    def compare(got, want, context):
        nonlocal max_error
        if want is None:
            assert got is None, context
            return
        assert got is not None, context
        for actual, expected in zip(got, want, strict=True):
            error = abs(actual - expected)
            max_error = max(max_error, error)
            assert error <= 3e-14, (context, actual, expected)

    for index, (case, line) in enumerate(zip(cases, lines)):
        actual, expected = json.loads(line), reference(case)
        compare(actual["observed"], expected["observed"], (index, "observed"))
        for name in ("cells", "left", "right"):
            assert len(actual[name]) == len(expected[name]), (index, name)
            for got, want in zip(actual[name], expected[name], strict=True):
                checked += 1
                assert got[:-1] == want[:-1], (index, name)
                compare(got[-1], want[-1], (index, name, got[:-1]))
    assert all("error" in json.loads(line) for line in lines[len(cases):])
    first = reference(issue)
    assert first["observed"][0] == 1.
    assert first["cells"][0][:4] == [0, 0, 2, 5]
    assert first["cells"][0][4][0] == -3 / 5
    assert all(entry[-1][0] > 0 for entry in first["left"] + first["right"])
    print(f"Matched {len(cases)} cases and {checked} omissions; "
          f"max absolute error {max_error:.3e}; {len(invalid)} invalid cases rejected.")


if __name__ == "__main__":
    main()
