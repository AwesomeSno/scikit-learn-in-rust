"""Cross fixed Isolation Forest splits with seeds and audit Extra Trees leaves."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import warnings

from benchatlas import cases, cpu_name, settings, worker
from benchatlas_iteration import FROZEN, digest
from atlas.builds import wrapper_digest
from atlas.case import quality
import numpy as np
import sklearn
from sklearn import ensemble
from sklearn.base import clone
import sklearn_rust as rust
from threadpoolctl import threadpool_limits


def verified(case, frozen):
    options = settings(case, 1e-4)[-1]
    if (sha256(worker.pack(case)[0]).hexdigest() != frozen["sha256"]
            or digest(case.truth) != frozen["truth_sha256"]
            or options != frozen["options"]
            or any(case.source.get(k) != frozen["source"].get(k)
                   for k in ("revision", "hashes", "split"))):
        raise ValueError("changed split, source or options")
    return options


def control(case, reference, scores):
    observed = dict(quality(case, scores), sha256=digest(scores))
    if observed != reference:
        raise ValueError(f"{case.name} {case.tag}: v9 control changed")
    return observed


def anomaly(case, options, ctor):
    model = ctor(**options).fit(case.x)
    scores = -model.score_samples(case.q)
    if (model.max_samples_ != min(256, len(case.x)) or model.offset_ != -.5
            or scores.shape != (len(case.q),) or not np.isfinite(scores).all()):
        raise ValueError("invalid isolation fit")
    return scores


def isolate(case, frozen, engines):
    options = verified(case, frozen)
    if case.y is not None or not options["bootstrap"]:
        raise ValueError("expected the unlabelled historical sampling recipe")
    # Check the old control for both engines before running any new seeds.
    controls = {key: control(case, frozen["quality"][key], anomaly(case, options, ctor))
                for key, ctor in engines.items()}
    runs = []
    for seed in range(12):
        for replace in (True, False):
            params = dict(options, random_state=seed, bootstrap=replace)
            results = {}
            for key, ctor in engines.items():
                scores = anomaly(case, params, ctor)
                results[key] = dict(ap=quality(case, scores)["score"], sha256=digest(scores))
            runs.append(dict(seed=seed, bootstrap=replace, results=results))
    return dict(controls=controls, trials=runs)


def count_leaves(ids, y, cols, trees):
    """Reconstruct mean training probabilities, including conflicting labels."""
    if ids.shape != (len(y), trees) or ids.min() < 0 or ids.max() >= 2 * len(y):
        raise ValueError("invalid training leaf IDs")
    total = np.zeros((len(y), cols))
    occupancy = []
    for tree in ids.T:
        leaves, inv, counts = np.unique(tree, return_inverse=True, return_counts=True)
        table = np.bincount(inv * cols + y, minlength=len(leaves) * cols).reshape(-1, cols)
        total += (table / counts[:, None])[inv]
        occupancy.append(counts)
    return total / trees, occupancy


def tree_stats(model, width, engine):
    if engine == "rust":
        return model._model.split_stats()
    rows = []
    for tree in model.estimators_:
        features = tree.tree_.feature
        counts = np.bincount(features[features >= 0], minlength=width)
        root = None if features[0] < 0 else (int(features[0]), float(tree.tree_.threshold[0]))
        rows.append((tree.get_depth(), tree.get_n_leaves(), counts, root))
    return rows


def training_summary(case, model, engine, options):
    classes, y = np.unique(case.y, return_inverse=True)
    np.testing.assert_array_equal(model.classes_, classes)
    if model.bootstrap or len(classes) != 2:
        raise ValueError("expected unweighted full-sample binary trees")
    p, occupancy = count_leaves(model.apply(case.x), y, len(classes), options["n_estimators"])
    np.testing.assert_allclose(p, model.predict_proba(case.x), rtol=0, atol=2e-15)
    stats = tree_stats(model, case.x.shape[1], engine)
    depths, leaf_counts, features, roots = zip(*stats)
    np.testing.assert_array_equal(leaf_counts, list(map(len, occupancy)))
    np.testing.assert_array_equal(np.sum(features, axis=1), np.asarray(leaf_counts) - 1)
    used = np.sum(features, axis=0)
    sizes = np.concatenate(occupancy)
    return dict(depths=list(map(int, depths)), leaves=list(map(int, leaf_counts)), feature_counts=used.tolist(),
                roots=roots, singleton_fraction=float(np.mean(sizes == 1)),
                mean_support=float(sizes @ sizes / sizes.sum()),
                mean_confidence=float(p.max(axis=1).mean()),
                training_brier=float(np.mean((p[:, 1] - y) ** 2)))


def extra(case, frozen, engines):
    options = verified(case, frozen)
    controls, trials = {}, []
    y = case.y.astype(np.int64)
    for seed in range(42, 62):
        params = dict(options, random_state=seed)
        results = {}
        for name, ctor in engines.items():
            model = ctor(**params).fit(case.x, y)
            if seed == case.seed:
                controls[name] = control(case, frozen["quality"][name], model.predict_proba(case.q))
            results[name] = training_summary(case, model, name, params)
        trials.append(dict(seed=seed, results=results))
    return dict(controls=controls, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=("isolation", "extra"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    isolation = args.study == "isolation"
    names = ("thyroid", "shuttle") if isolation else ("bank", "cancer")
    kind = "IsolationForest" if isolation else "ExtraTreesClassifier"
    engines = {"rust": getattr(rust, kind), "sklearn": getattr(ensemble, kind)}
    if isolation:
        for key, ctor in engines.items():
            for mode in (None, False, True):
                prototype = ctor(**({} if mode is None else {"bootstrap": mode}))
                if clone(prototype).bootstrap != ((key == "rust") if mode is None else mode):
                    raise ValueError("isolation constructor or clone changed")
    screen = FROZEN.read_bytes()
    frozen = {(r["name"], r["tag"]): r for r in map(json.loads, screen.splitlines()[1:])
              if r["model"] == args.study and r["name"] in names}
    header = dict(study=args.study, screen=sha256(screen).hexdigest(),
                  script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=platform.python_version(), sklearn=sklearn.__version__,
                  numpy=np.__version__, threads=1, cpu=cpu_name(),
                  extension=sha256(Path(rust._native.__file__).read_bytes()).hexdigest(),
                  wrappers=wrapper_digest(rust, check_bytecode=True))
    with args.output.open("x") as out, threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        print(json.dumps(header), file=out)
        for name in names:
            for case in cases(args.atlas, name, ["extra"] if not isolation else None):
                row = frozen.pop((name, case.tag))
                result = (isolate if isolation else extra)(case, row, engines)
                record = {k: row[k] for k in ("name", "tag", "sha256", "truth_sha256", "options", "shape")}
                print(json.dumps(dict(**record, **result), allow_nan=False), file=out, flush=True)
                print(name, case.tag, len(result["trials"]))
        if frozen:
            raise ValueError("missing cases")


if __name__ == "__main__":
    main()
