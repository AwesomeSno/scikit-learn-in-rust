"""Compare native covariance log coordinates with independent NumPy eigensolves."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def prepare(matrix, floor):
    matrix = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(matrix)
    if floor is None:
        assert np.all(values > 0)
        return matrix
    if np.any(values < floor):
        matrix = (vectors * np.maximum(values, floor)) @ vectors.T
    return (matrix + matrix.T) / 2


def oracle(calibration, reference, queries, floor):
    if reference is None:
        reference = np.mean([prepare(a, floor) for a in calibration], axis=0)
    else:
        reference = prepare(reference, floor)
    values, vectors = np.linalg.eigh(reference)
    whitening = (vectors / np.sqrt(values)) @ vectors.T
    rows = []
    for query in queries:
        whitened = whitening @ prepare(query, floor) @ whitening.T
        values, vectors = np.linalg.eigh((whitened + whitened.T) / 2)
        log = (vectors * np.log(values)) @ vectors.T
        rows.append([
            float(log[i, j] * (np.sqrt(2.) if i != j else 1.))
            for i in range(len(log)) for j in range(i, len(log))
        ])
    return reference, np.asarray(rows)


def symmetric_matrix(rng, dim, *, singular=False):
    basis, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    values = rng.uniform(.3, 3., size=dim)
    if singular:
        values[0] = 0.
    matrix = (basis * values) @ basis.T
    return (matrix + matrix.T) / 2


def matrix_log(matrix):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.log(values)) @ vectors.T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path, help="built covariance_log_probe executable")
    args = parser.parse_args()
    rng = np.random.default_rng(810)
    reference = np.array([[2., 1.], [1., 2.]])
    noncommuting = np.diag([4., 1.])
    _, correct = oracle([], reference, [noncommuting], None)
    shortcut = matrix_log(noncommuting) - matrix_log(reference)
    wrong = np.array([shortcut[0, 0], np.sqrt(2.) * shortcut[0, 1], shortcut[1, 1]])
    shortcut_gap = float(np.max(np.abs(correct[0] - wrong)))
    assert shortcut_gap > .01
    requests = []
    expected = []
    for dim in (1, 2, 3, 5, 7):
        for index in range(12):
            floor = .1 if index % 3 == 0 else None
            train = [symmetric_matrix(rng, dim, singular=floor is not None and k == 0) for k in range(4)]
            query = [symmetric_matrix(rng, dim, singular=floor is not None and k == 0) for k in range(4)]
            reference, coordinates = oracle(train, None, query, floor)
            request = {"calibration": [a.tolist() for a in train], "query": [a.tolist() for a in query]}
            if floor is not None:
                request["floor"] = floor
            requests.append(request)
            expected.append((reference, coordinates))
            # A supplied effective reference must give the same query coordinates.
            requests.append({"reference": reference.tolist(), "query": request["query"], "floor": floor})
            expected.append(oracle([], reference, query, floor))
    invalid = [
        {"reference": [[1., 0.], [0., 0.]], "query": [[[1., 0.], [0., 1.]]]},
        {"reference": [[1., .3], [.1, 1.]], "query": [[[1., 0.], [0., 1.]]]},
        {"reference": [[1., 0.], [0., 1.]], "query": [[[1., 0.], [0., -1.]]]},
        {"reference": [[1.]], "query": [[[1.]]], "floor": 0.},
    ]
    payload = "".join(json.dumps(case, allow_nan=False) + "\n" for case in requests + invalid)
    run = subprocess.run([str(args.exe.resolve(strict=True))], input=payload, text=True,
                         capture_output=True, timeout=120, check=True)
    results = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(results) == len(requests) + len(invalid)
    worst_reference = worst_coordinate = 0.
    for result, (reference, coordinates) in zip(results, expected):
        assert "error" not in result, result
        actual_ref = np.asarray(result["reference"])
        actual = np.asarray(result["coordinates"])
        assert actual_ref.shape == reference.shape and actual.shape == coordinates.shape
        worst_reference = max(worst_reference, float(np.max(np.abs(actual_ref - reference))))
        worst_coordinate = max(worst_coordinate, float(np.max(np.abs(actual - coordinates))))
    assert worst_reference <= 1e-10 and worst_coordinate <= 1e-10
    assert all(set(result) == {"error"} for result in results[len(requests):])
    print(f"{len(requests)} NumPy comparisons, {len(invalid)} rejection controls; "
          f"max reference error {worst_reference:.3g}, coordinate error {worst_coordinate:.3g}; "
          f"log-difference shortcut gap {shortcut_gap:.3g}")


if __name__ == "__main__":
    main()
