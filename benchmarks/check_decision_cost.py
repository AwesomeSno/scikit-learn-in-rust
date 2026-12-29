"""Check shortlist cost and regret against exact fractions and direct sorting."""
import argparse
from fractions import Fraction
import json
import math
import random
import subprocess
import sys


def reference(case):
    costs, scores, cutoffs, higher, supplied = case
    weights = [1.] * len(costs) if supplied is None else supplied
    exact_weight = sum((Fraction.from_float(float(w)) for w in weights), Fraction())
    oracle = [min(row) for row in costs]

    def weighted(values):
        return sum((Fraction.from_float(float(v)) * Fraction.from_float(float(w))
                    for v, w in zip(values, weights)), Fraction())

    result = []
    for k in cutoffs:
        chosen = []
        for cost, score in zip(costs, scores):
            order = sorted(range(len(cost)),
                           key=lambda j: ((-score[j] if higher else score[j]), -j))
            chosen.append(min(order[:k], key=lambda j: cost[j]))
        selected = [row[j] for row, j in zip(costs, chosen)]
        excess = [0. if actual == minimum else actual - minimum
                  for actual, minimum in zip(selected, oracle)]
        optimal = [actual == minimum for actual, minimum in zip(selected, oracle)]
        total_excess = weighted(excess)
        result.append({
            "cutoff": k,
            "evaluated_actions": len(costs) * k,
            "realized_cost": float(weighted(selected)),
            "oracle_cost": float(weighted(oracle)),
            "excess_cost": float(total_excess),
            "weighted_mean_excess": float(total_excess / exact_weight),
            "optimal_rows": sum(optimal),
            "weighted_optimal_rows": float(sum((Fraction.from_float(float(w))
                                                for hit, w in zip(optimal, weights) if hit),
                                               Fraction())),
            "chosen_actions": chosen,
            "chosen_costs": selected,
            "row_excesses": excess,
        })
    return {"total_weight": float(exact_weight), "oracle_costs": oracle, "cutoffs": result}


def generate(rng):
    rows, actions = rng.randint(1, 14), rng.randint(1, 8)
    costs = [[float(rng.randint(-8, 25)) for _ in range(actions)] for _ in range(rows)]
    scores = [[rng.choice((-2., -0., 0., 1., 2.)) for _ in range(actions)]
              for _ in range(rows)]
    weights = [rng.choice((0., 0.25, 1., 2., 5.)) for _ in range(rows)]
    if not any(weights):
        weights[0] = 1.
    if rng.randrange(4) == 0:
        weights = None
    cuts = [1, actions, rng.randint(1, actions), rng.randint(1, actions)]
    return [costs, scores, cuts, bool(rng.randrange(2)), weights]


def generate_wide(rng):
    rows, actions = rng.randint(2, 6), rng.randint(1, 5)

    def value(exponents):
        magnitude = math.ldexp(rng.randint(1, 1023) / 512., rng.choice(exponents))
        return -magnitude if rng.randrange(2) else magnitude

    costs = [[value((-800, -400, -100, 0, 100, 400, 700))
              for _ in range(actions)] for _ in range(rows)]
    scores = [[rng.choice((-2., -0., 0., 1., 2.)) for _ in range(actions)]
              for _ in range(rows)]
    weights = [abs(value((-400, -100, 0, 100, 200))) for _ in range(rows)]
    return [costs, scores, [1, actions, rng.randint(1, actions)], bool(rng.randrange(2)), weights]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    args = parser.parse_args()
    cost = [[10, 11, 17], [6, 5, 12], [8, 9, 3], [4, 4, 8], [20, 100, 19]]
    ranked = [[3, 1, 2], [1, 3, 2], [1, 2, 3], [2, 2, 1], [1, 3, 2]]
    fixed = [[3, 2, 1]] * 5
    cases = [
        [cost, fixed, [1, 2, 3], True, None],
        [cost, ranked, [1, 2, 3], True, None],
        [[[0., 2., 7.]], [[-0., 0., 0.]], [1, 2, 3], True, None],
        [[[1e16], [1.], [-1e16]], [[0.], [0.], [0.]], [1], True, None],
        [[[0., 1e-200]], [[0., 1.]], [1, 2], True, [1e-200]],
        [[[4., 4.], [7., 7.]], [[2., 1.], [0., 0.]], [2, 1], False, [0., 3.]],
        [[[1e308], [1e308], [-1e308]], [[0.], [0.], [0.]], [1], True, None],
        [[[sys.float_info.max], [-sys.float_info.max]], [[0.], [0.]], [1], True, [2., 2.]],
        [[[sys.float_info.max], [math.ulp(0.)], [-math.ulp(0.)]],
         [[0.], [0.], [0.]], [1], True, None],
    ]
    rng = random.Random(822)
    cases.extend(generate(rng) for _ in range(400))
    cases.extend(generate_wide(rng) for _ in range(120))
    invalid = [
        [[], [], [1], True, None],
        [[[1., 2.]], [[0., 1.]], [], True, None],
        [[[1., 2.]], [[0., 1.]], [0], True, None],
        [[[1., 2.]], [[0., 1.]], [3], True, None],
        [[[1., 2.]], [[0.]], [1], True, None],
        [[[1., 2.]], [[0., 1.]], [1], True, [0.]],
        [[[1., 2.]], [[0., 1.]], [1], True, [-1.]],
        [[[1., 2.]], [[0., 1.]], [1], True, [1., 2.]],
        [[[sys.float_info.max], [math.ulp(0.)]], [[0.], [0.]], [1], True, None],
        [[[0.], [0.]], [[0.], [0.]], [1], True, [sys.float_info.max, math.ulp(0.)]],
    ]
    request = "".join(json.dumps(case, allow_nan=False) + "\n" for case in cases + invalid)
    result = subprocess.run([args.exe], input=request, capture_output=True, text=True,
                            check=True, timeout=120)
    lines = result.stdout.splitlines()
    assert len(lines) == len(cases) + len(invalid)
    max_error, max_ulps, checked = 0., 0., 0

    def compare(got, want, context):
        nonlocal max_error, max_ulps
        assert math.isfinite(got), (context, got)
        error = abs(got - want)
        max_error = max(max_error, error)
        max_ulps = max(max_ulps, error / math.ulp(want))
        assert error <= max(4 * math.ulp(want), abs(want) * 4e-15), (context, got, want)

    for index, (case, line) in enumerate(zip(cases, lines)):
        actual, expected = json.loads(line), reference(case)
        compare(actual["total_weight"], expected["total_weight"], (index, "weight"))
        assert actual["oracle_costs"] == expected["oracle_costs"], index
        for got, want in zip(actual["cutoffs"], expected["cutoffs"], strict=True):
            checked += 1
            for key in ("cutoff", "evaluated_actions", "optimal_rows", "chosen_actions",
                        "chosen_costs", "row_excesses"):
                assert got[key] == want[key], (index, key)
            for key in ("realized_cost", "oracle_cost", "excess_cost",
                        "weighted_mean_excess", "weighted_optimal_rows"):
                compare(got[key], want[key], (index, key))
        by_k = sorted((part["cutoff"], part["excess_cost"]) for part in actual["cutoffs"])
        assert all(a[1] >= b[1] for a, b in zip(by_k, by_k[1:])), index
        assert next(part["excess_cost"] for part in actual["cutoffs"]
                    if part["cutoff"] == len(case[0][0])) == 0., index
    assert all("error" in json.loads(line) for line in lines[len(cases):])
    original = reference(cases[0])["cutoffs"]
    improved = reference(cases[1])["cutoffs"]
    assert [(v["realized_cost"], v["excess_cost"], v["optimal_rows"]) for v in original] == [
        (48., 7., 2), (47., 6., 3), (41., 0., 5)]
    assert [(v["realized_cost"], v["excess_cost"], v["optimal_rows"]) for v in improved] == [
        (122., 81., 4), (41., 0., 5), (41., 0., 5)]
    assert reference(cases[2])["cutoffs"][0]["chosen_actions"] == [2]  # Higher-column tie control.
    print(f"Matched {len(cases)} cases and {checked} cutoffs; "
          f"max absolute error {max_error:.3e}, max error {max_ulps:.1f} ulps; "
          f"{len(invalid)} invalid cases rejected.")


if __name__ == "__main__":
    main()
