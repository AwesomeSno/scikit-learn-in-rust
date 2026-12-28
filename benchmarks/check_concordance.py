"""Compare the Rust count sweep to direct pairs and lifelines 0.30.

Build `cargo build --example concordance_probe`, install lifelines 0.30 in a
separate environment, then pass the path to the compiled example.
All inputs are generated in memory.
"""
from fractions import Fraction
import json
import random
import subprocess
import sys

import lifelines
from lifelines.utils import concordance_index


def pairs(case, rows):
    comparable = concordant = discordant = tied = 0
    for i in rows:
        for j in rows:
            if (i == j or not case["event"][i] or
                    not (case["time"][i] < case["time"][j] or
                         case["time"][i] == case["time"][j] and not case["event"][j])):
                continue
            comparable += 1
            a, b = case["risk"][i], case["risk"][j]
            if a == b:
                tied += 1
            elif (a > b) != case["lower"]:
                concordant += 1
            else:
                discordant += 1
    return [comparable, concordant, discordant, tied]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_concordance.py path/to/concordance_probe")
    if lifelines.__version__ != "0.30.0":
        raise SystemExit("this reference check requires lifelines 0.30.0")
    rng = random.Random(803)
    cases = []
    for trial in range(2_000):
        n = rng.randint(1, 24)
        cases.append({
            "time": [rng.randrange(5) for _ in range(n)],
            "event": [rng.randrange(3) != 0 for _ in range(n)],
            "risk": [rng.choice([-2., -0., 0., 1e-300, 1., 2.]) for _ in range(n)],
            "group": [rng.choice([0, 41, 4_294_967_295]) for _ in range(n)],
            "lower": bool(trial % 2),
        })
    payload = "".join(json.dumps(case, separators=(",", ":")) + "\n" for case in cases)
    completed = subprocess.run([sys.argv[1]], input=payload, text=True, capture_output=True,
                               timeout=120, check=True)
    results = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(results) == len(cases)
    supported = comparisons = 0
    for trial, (case, result) in enumerate(zip(cases, results)):
        expected_groups = sorted(set(case["group"]))
        assert [g["group"] for g in result["groups"]] == expected_groups
        scores = []
        totals = [0, 0, 0, 0]
        for group in result["groups"]:
            rows = [i for i, value in enumerate(case["group"]) if value == group["group"]]
            expected = pairs(case, rows)
            assert group["counts"] == expected, (trial, group["group"], group["counts"], expected)
            totals = [a + b for a, b in zip(totals, expected)]
            if expected[0] == 0:
                assert group["score"] is None
                continue
            exact = Fraction(2 * expected[1] + expected[3], 2 * expected[0])
            times = [case["time"][i] for i in rows]
            predicted = [case["risk"][i] * (1 if case["lower"] else -1) for i in rows]
            events = [case["event"][i] for i in rows]
            reference = concordance_index(times, predicted, events)
            assert abs(reference - float(exact)) < 1e-12
            assert abs(group["score"] - reference) < 1e-12
            scores.append(exact)
            comparisons += 1
        assert result["supported"] == len(scores)
        assert result["unsupported"] == len(expected_groups) - len(scores)
        if scores:
            macro = sum(scores, Fraction()) / len(scores)
            pooled = Fraction(2 * totals[1] + totals[3], 2 * totals[0])
            assert abs(result["macro"] - float(macro)) < 1e-12
            assert abs(result["pair_weighted"] - float(pooled)) < 1e-12
            supported += 1
        else:
            assert result["macro"] is None and result["pair_weighted"] is None
    print(f"{len(cases)} cases, {comparisons} supported strata, {supported} supported reports")
    print(f"Direct pairs and lifelines {lifelines.__version__} agree within 1e-12")


if __name__ == "__main__":
    main()
