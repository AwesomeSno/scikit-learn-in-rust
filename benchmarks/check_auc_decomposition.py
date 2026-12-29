"""Independently enumerate positive-negative pairs for fixed AUC comparisons."""
import argparse
from fractions import Fraction
import json
import random
import struct
import subprocess


def reference(case):
    y, first, second, groups = case
    keys = sorted(set(groups))
    cells = {(positive, negative): [0, 0] for positive in keys for negative in keys}
    high = max(y)
    for i, label in enumerate(y):
        if label != high:
            continue
        for j, other in enumerate(y):
            if other == high:
                continue
            cell = cells[groups[i], groups[j]]
            cell[0] += 1
            cell[1] += (2 * (first[i] > first[j]) + (first[i] == first[j])
                        - 2 * (second[i] > second[j]) - (second[i] == second[j]))
    within = [0, 0]
    between = [0, 0]
    for (positive, negative), (pairs, change) in cells.items():
        part = within if positive == negative else between
        part[0] += pairs
        part[1] += change
    total = [within[0] + between[0], within[1] + between[1]]

    def fraction(part):
        pairs, change = part
        return [pairs, change, float(Fraction(change, 2 * pairs)) if pairs else None,
                float(Fraction(change, 2 * total[0]))]

    return {
        "groups": keys,
        "within": fraction(within),
        "between": fraction(between),
        "total": fraction(total),
        "cells": [[a, b, *cells[a, b]] for a in keys for b in keys],
    }


def generate(rng, limit):
    count = rng.randint(2, 37)
    y = [2, 7] + [rng.choice((2, 7)) for _ in range(count - 2)]
    keys = [0, 9, 70, 10**6, limit]
    groups = [rng.choice(keys) for _ in y]
    first = [rng.choice((-3., -1., -0., 0., 1., 2., 4.)) for _ in y]
    second = [rng.choice((-3., -1., -0., 0., 1., 2., 4.)) for _ in y]
    if rng.randrange(8) == 0:
        second = first.copy()
    order = list(range(count))
    rng.shuffle(order)
    return [[values[i] for i in order] for values in (y, first, second, groups)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    limit = (1 << (8 * struct.calcsize("P"))) - 1
    y = [1, 1, 0, 0] * 3
    groups = [0] * 4 + [1] * 4 + [2] * 4
    old = [4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9]
    new = [4, 3, 2, 1, 4, 2, 3, 1, 4, 2, 3, 1]
    reversal = [y, new, old, groups]
    cases = [
        reversal,
        [y, old, new, groups],
        [y, [v / 16 for v in new], [v / 16 for v in old],
         [[9, 70, limit][g] for g in groups]],
        [[0, 0, 1, 1], [-0., 0., 1., 2.], [2., 1., 0., -0.], [3, 3, 9, 9]],
        [[0, 1], [-0., 0.], [0., -0.], [limit, limit]],
    ]
    rng = random.Random(821)
    cases.extend(generate(rng, limit) for _ in range(500))
    # This must remain available without preparing a quadratic table.
    y = [i % 2 for i in range(129)]
    cases.append([y, y.copy(), [1 - v for v in y], list(range(129))])
    invalid = [
        [[], [], [], []],
        [[0, 1], [1.], [1., 0.], [0, 1]],
        [[0, 0], [1., 0.], [1., 0.], [0, 1]],
        [[0, 1, 2], [1., 0., 2.], [1., 0., 2.], [0, 1, 2]],
        [[0, 1], [1., 0.], [1., 0.], [0]],
    ]
    request = "".join(json.dumps(case, allow_nan=False) + "\n" for case in cases + invalid)
    result = subprocess.run([args.exe], input=request, capture_output=True, text=True,
                            check=True, timeout=120)
    lines = result.stdout.splitlines()
    assert len(lines) == len(cases) + len(invalid)
    largest = 0.
    checked_cells = 0
    for index, (case, line) in enumerate(zip(cases, lines)):
        actual, expected = json.loads(line), reference(case)
        assert actual["groups"] == expected["groups"], index
        if len(expected["groups"]) <= 128:
            assert actual["cells"] == expected["cells"], index
            checked_cells += len(expected["cells"])
        else:
            assert actual["cells"] is None, index
        for name in ("within", "between", "total"):
            assert actual[name][:2] == expected[name][:2], (index, name)
            for got, want in zip(actual[name][2:], expected[name][2:]):
                if want is None:
                    assert got is None, (index, name)
                else:
                    error = abs(got - want)
                    largest = max(largest, error)
                    assert error <= 2e-15, (index, name, got, want)
    assert all("error" in json.loads(line) for line in lines[len(cases):])
    original = reference(reversal)
    assert original["within"] == [12, -4, -1 / 6, -1 / 18]
    assert original["between"] == [24, 16, 1 / 3, 2 / 9]
    assert original["total"] == [36, 12, 1 / 6, 1 / 6]
    assert original["within"][2] != original["within"][3]  # Wrong denominator control.
    swapped = reference(cases[1])
    assert original["cells"][1][3] == -swapped["cells"][1][3] != 0
    print(f"Matched {len(cases)} cases and {checked_cells} cells; "
          f"max absolute error {largest:.3e}; {len(invalid)} invalid cases rejected.")


if __name__ == "__main__":
    main()
