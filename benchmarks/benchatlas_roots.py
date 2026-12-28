"""Compare Extra Trees root partitions and isolate constant-column effects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchatlas_forest_controls import (
    FROZEN, cases, ensemble, rust, threadpool_limits, tree_stats, verified, wrapper_digest,
)
import numpy as np
import sklearn


def compare_roots(x, trials):
    """Apply thresholds at the feature precision used by both splitters."""
    matches = identical = total = 0
    example = None
    for trial in trials:
        a, b = (trial["results"][e]["roots"] for e in ("rust", "sklearn"))
        for i, (r, s) in enumerate(zip(a, b, strict=True)):
            total += 1
            if r is None or s is None or r[0] != s[0]:
                continue
            matches += 1
            column = x[:, r[0]].astype(np.float32).astype(np.float64)
            if not np.isfinite(column).all():
                raise ValueError("root comparison requires finite features")
            first, second = column <= r[1], column <= s[1]
            changes = int(np.count_nonzero(first != second))
            if not changes:
                identical += 1
            elif example is None:
                example = dict(seed=trial["seed"], tree=i, feature=r[0],
                               left=[int(first.sum()), int(second.sum())], changes=changes)
    return dict(trees=total, same_feature=matches, same_partition=identical, example=example)


def constant_probe(padding, ctor, engine):
    """One perfect and one irrelevant binary column. Both thresholds are immaterial."""
    x = np.zeros((64, 2 + padding))
    y = np.arange(len(x)) % 2
    x[:, 0], x[:, 1] = y, np.arange(len(x)) // 2 % 2
    counts = []
    for seed in range(42, 62):
        model = ctor(n_estimators=32, max_depth=1, max_features=2, bootstrap=False,
                     random_state=seed).fit(x, y)
        roots = [root for _, _, _, root in tree_stats(model, x.shape[1], engine)]
        if len(roots) != 32 or any(r is None or r[0] not in (0, 1) or not 0 <= r[1] < 1 for r in roots):
            raise ValueError("expected a split separating all zeros from all ones")
        counts.append(sum(r[0] == 0 for r in roots))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("extra", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = args.extra.read_bytes()
    header, bank, cancer = map(json.loads, data.splitlines())
    screen = FROZEN.read_bytes()
    frozen = {r["name"]: r for r in map(json.loads, screen.splitlines()[1:]) if r["model"] == "extra"}
    if (header["study"] != "extra" or header["screen"] != sha256(screen).hexdigest()
            or header["extension"] != sha256(Path(rust._native.__file__).read_bytes()).hexdigest()
            or header["wrappers"] != wrapper_digest(rust, check_bytecode=True)
            or header["sklearn"] != sklearn.__version__ or header["numpy"] != np.__version__):
        raise ValueError("need the original forest study environment")
    engines = dict(rust=rust.ExtraTreesClassifier, sklearn=ensemble.ExtraTreesClassifier)
    result = dict(extra=sha256(data).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest())
    with threadpool_limits(limits=1):
        for row in (bank, cancer):
            name = row["name"]
            case, = cases(args.atlas, name, ["extra"])
            verified(case, frozen[name])
            if row["sha256"] != frozen[name]["sha256"]:
                raise ValueError("changed training partition")
            result[name] = compare_roots(case.x, row["trials"])
            print(name, result[name])
        for padding in (0, 30):
            label = f"constant_{padding}"
            result[label] = {e: constant_probe(padding, ctor, e) for e, ctor in engines.items()}
            print(label, {e: sum(v) for e, v in result[label].items()})
    with args.output.open("x") as out:
        print(json.dumps(result, allow_nan=False, indent=2), file=out)


if __name__ == "__main__":
    main()
