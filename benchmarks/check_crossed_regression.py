"""Check crossed regression against literal Python session repetition."""
import argparse
from fractions import Fraction
from itertools import product
import json
import math
import random
import subprocess


def expected(case, draw):
    y, first, second, left, right, _ = case
    left_keys, right_keys = sorted(set(left)), sorted(set(right))
    left_counts, right_counts = draw
    rows = []
    for i in range(len(y)):
        count = left_counts[left_keys.index(left[i])] * right_counts[right_keys.index(right[i])]
        rows.extend([i] * count)
    if not rows:
        return None
    absolute = [sum(abs(pred[i] - y[i]) for i in rows) for pred in (first, second)]
    squared = [sum((pred[i] - y[i]) ** 2 for i in rows) for pred in (first, second)]
    n = len(rows)
    return [float(Fraction(absolute[0] - absolute[1], n)),
            math.sqrt(squared[0] / n) - math.sqrt(squared[1] / n)]


def counts(draw):
    return [draw.count(i) for i in range(3)]


def generated_case(rng):
    n = rng.randint(1, 14)
    y = [rng.randint(-20, 20) for _ in range(n)]
    first = [rng.randint(-20, 20) for _ in range(n)]
    second = [rng.randint(-20, 20) for _ in range(n)]
    left = [rng.choice((2, 5, 9, 13)) for _ in range(n)]
    right = [rng.choice((2, 6, 10, 13)) for _ in range(n)]
    left_size, right_size = len(set(left)), len(set(right))

    def multiplicities(size):
        selected = [rng.randrange(size) for _ in range(size)]
        return [selected.count(i) for i in range(size)]

    draws = [(multiplicities(left_size), multiplicities(right_size)) for _ in range(32)]
    return y, first, second, left, right, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    y = [30] * 9
    incumbent = [35, 35, 34, 31, 31, 33, 31, 31, 31]
    candidate = [32] * 9
    left = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    right = [0, 0, 1, 0, 1, 2, 1, 2, 2]
    draws = [(counts(a), counts(b)) for a in product(range(3), repeat=3)
             for b in product(range(3), repeat=3)]
    order = [8, 3, 0, 6, 2, 7, 1, 5, 4]
    permute = lambda values: [values[i] for i in order]
    cases = [
        (y, incumbent, candidate, left, right, draws),
        (y, incumbent, candidate, right, left, [(b, a) for a, b in draws]),
        (y, candidate, incumbent, left, right, draws),
        (permute(y), permute(incumbent), permute(candidate),
         permute(left), permute(right), draws),
    ]
    rng = random.Random(814)
    cases.extend(generated_case(rng) for _ in range(50))
    invalid = [
        ([], [], [], [], [], []),
        (y, incumbent, candidate, left[:-1], right, []),
        (y, incumbent, candidate, left, right, [([1, 1], [1, 1, 1])]),
        (y, incumbent, candidate, left, right, [([1, 1, 0], [1, 1, 1])]),
        ([float("nan")], [1], [1], [0], [0], []),
    ]
    payload = "".join(json.dumps(case) + "\n" for case in cases + invalid)
    result = subprocess.run([args.exe], input=payload, text=True, capture_output=True,
                            check=True, timeout=60)
    output = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(output) == len(cases) + len(invalid)
    maximum = 0.
    for case_number, (case, actual) in enumerate(zip(cases, output)):
        assert "error" not in actual, actual
        assert actual["left"] == sorted(set(case[3]))
        assert actual["right"] == sorted(set(case[4]))
        assert actual["intersections"] == len(set(zip(case[3], case[4])))
        assert len(actual["draws"]) == len(case[5])
        assert len(actual["observed"]) == 2 and all(math.isfinite(v) for v in actual["observed"])
        observed = expected(case, ([1] * len(set(case[3])), [1] * len(set(case[4]))))
        maximum = max(maximum, *(abs(a - b) for a, b in zip(observed, actual["observed"])))
        joint = [[0, 0, 0] for _ in range(3)]
        empty = 0
        for draw, got in zip(case[5], actual["draws"]):
            want = expected(case, draw)
            assert (want is None) == (got is None)
            if want is not None:
                assert len(got) == 2 and all(math.isfinite(v) for v in got)
                maximum = max(maximum, *(abs(a - b) for a, b in zip(want, got)))
                if case_number == 0:
                    index = lambda value: 0 if value < 0 else 2 if value > 0 else 1
                    joint[index(want[0])][index(want[1])] += 1
            else:
                empty += 1
        if case_number == 0:
            assert joint == [[217, 9, 63], [0, 0, 15], [0, 0, 423]]
            assert empty == 2
    assert maximum < 1e-12, maximum
    assert all("error" in item for item in output[len(cases):])
    count = sum(len(case[5]) for case in cases)
    print(f"crossed datasets={len(cases)} draws={count} rejection_controls={len(invalid)} max_error={maximum:.3e}")


if __name__ == "__main__":
    main()
