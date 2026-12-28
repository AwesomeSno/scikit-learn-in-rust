"""Compare replayed native paired-rate draws with Python exact fractions."""
import argparse
from fractions import Fraction
import json
import random
import subprocess


PROBABILITIES = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)


def contrast(groups, indices):
    a, n, b, m = (sum(groups[index][j] for index in indices) for j in range(4))
    return Fraction(a, n) - Fraction(b, m) if n and m else None


def reference(groups, draws):
    observed = contrast(groups, range(len(groups)))
    values = [contrast(groups, draw) for draw in draws]
    valid = sorted(value for value in values if value is not None)
    quantiles = []
    for p in PROBABILITIES:
        if not valid:
            quantiles.append(None)
            continue
        rank = Fraction(str(p)) * (len(valid) - 1)
        low = rank.numerator // rank.denominator
        high = -(-rank.numerator // rank.denominator)
        quantiles.append(float(valid[low] + (rank - low) * (valid[high] - valid[low])))
    return {
        "observed": float(observed), "attempted": len(values), "valid": len(valid),
        "undefined": sum(value is None for value in values),
        "wins": sum(value is not None and value > 0 for value in values),
        "ties": sum(value is not None and value == 0 for value in values),
        "losses": sum(value is not None and value < 0 for value in values),
        "quantiles": quantiles,
    }


def make_case(rng, large=False):
    size = rng.randint(1, 9)
    while True:
        groups = []
        for _ in range(size):
            if large:
                n = rng.randrange(1 << 50, 1 << 55) if rng.random() > 0.15 else 0
                m = rng.randrange(1 << 50, 1 << 55) if rng.random() > 0.15 else 0
            else:
                n, m = rng.randrange(14), rng.randrange(14)
            groups.append([rng.randrange(n + 1), n, rng.randrange(m + 1), m])
        if sum(group[1] for group in groups) and sum(group[3] for group in groups):
            break
    strata = [rng.randrange(4) for _ in groups]
    members = {key: [i for i, group in enumerate(strata) if group == key]
               for key in dict.fromkeys(strata)}
    draws = []
    for _ in range(64):
        selected = [rng.choice(indices) for indices in members.values() for _ in indices]
        rng.shuffle(selected)
        draws.append(selected)
    return groups, strata, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    rng = random.Random(811)
    cases = [make_case(rng) for _ in range(120)]
    cases.extend(make_case(rng, large=True) for _ in range(40))
    p = 1 << 54
    cases.append(([[p, p + 1, p - 1, p]], [7], [[0]]))
    maximum_u64 = (1 << 64) - 1
    invalid = [
        ([[2, 1, 0, 1]], [1], [[0]]),
        ([[0, 0, 0, 1]], [1], [[0]]),
        ([[0, 1, 0, 1]], [], [[0]]),
        ([[0, 1, 0, 1]], [1], [[1]]),
        ([[0, 1, 0, 1], [0, 1, 0, 1]], [1, 2], [[0, 0]]),
        ([[maximum_u64] * 4, [maximum_u64] * 4], [1, 1], [[0, 1]]),
        ([[maximum_u64] * 4, [0, 1, 0, 1]], [1, 1], [[0, 0]]),
    ]
    payload = "".join(json.dumps(case) + "\n" for case in cases + invalid)
    result = subprocess.run([args.exe], input=payload, text=True, capture_output=True,
                            check=True, timeout=60)
    output = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(output) == len(cases) + len(invalid)
    maximum = 0.
    for (groups, _, draws), actual in zip(cases, output):
        assert "error" not in actual, actual
        expected = reference(groups, draws)
        for key in ("attempted", "valid", "undefined", "wins", "ties", "losses"):
            assert actual[key] == expected[key], (key, actual, expected)
        maximum = max(maximum, abs(actual["observed"] - expected["observed"]))
        for a, b in zip(actual["quantiles"], expected["quantiles"]):
            assert (a is None) == (b is None)
            if a is not None:
                maximum = max(maximum, abs(a - b))
    assert maximum < 1e-12, maximum
    assert all("error" in item for item in output[len(cases):])
    print(f"exact-fraction cases={len(cases)} rejection_controls={len(invalid)} max_error={maximum:.3e}")


if __name__ == "__main__":
    main()
