"""Locate copy and solver costs without changing the v9 measurement path."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
import warnings

from benchatlas import cases, cpu_name, settings, worker
from benchatlas_iteration import FROZEN, digest
from atlas.builds import wrapper_digest
from atlas.ridge import sparse_reference
from workload_curve import measure
import numpy as np
import psutil
import scipy
from scipy import sparse
from scipy.special import softmax
import sklearn_rust as rust
from sklearn_rust._base import _features
from threadpoolctl import threadpool_limits


# One case per worker. The cost of preparing a split stays with the coordinator.
STUDIES = {
    "ridge": (("bike", "linear"), ("bike", "calendar"), ("ames", "ridge"), ("movies", "ridge")),
    "trees": tuple((name, "extra") for name in ("bike", "housing", "bank", "mol")),
    "labels": tuple((name, "ridge_class") for name in ("cifar", "fashion", "arxiv", "esc")),
    "text": (("news", "nb"), ("imdb", "nb")),
}


def ridge(x, y, q, model, output, time):
    """Check the public solution independently; never build a dense sparse design."""
    if sparse.issparse(x):
        owned = time("train_input", lambda: _features(x))
        fitted = time("owned_solve", lambda: rust._native.ridge(owned, y[:, None], True, 1., True, None))
        expected, residual, steps, nnz = sparse_reference(SimpleNamespace(x=x, y=y, q=q))
        extra = dict(reference_residual=residual, reference_steps=steps, gram_nnz=nnz)
    else:
        stats = time("products", lambda: rust._native.NormalEquations(x, y))
        fitted = time("factor_solve", lambda: stats.solve(1.))
        # Augment the centered training problem with the unit penalty.
        center, target = x.mean(axis=0), y.mean()
        p = x.shape[1]
        a, b = np.vstack((x - center, np.eye(p))), np.r_[y - target, np.zeros(p)]
        weights, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank != p:
            raise ValueError("rank deficient reference")
        expected = (q - center) @ weights + target
        extra = dict(reference_rank=int(rank))
    rows = time("query_input", lambda: _features(q))
    np.testing.assert_array_equal(time("owned_response", lambda: fitted.predict(rows)), output)
    np.testing.assert_array_equal(fitted.parameters()[0], model.coef_)
    residual = x @ model.coef_ + model.intercept_ - y
    error = float(np.max(np.abs(expected - output)))
    if not error <= (1e-5 if sparse.issparse(x) else 1e-8):
        raise ValueError(f"independent Ridge error {error}")
    return dict(output_error=error, slope_residual=float(np.abs(x.T @ residual + model.coef_).max()),
                intercept_residual=float(abs(residual.sum())), **extra)


def trees(x, model, time):
    # A layout-matched copy control, separate from the actual PyO3 constructor.
    time("column_copy", lambda: x.copy(order="F"))
    stats = model._model.split_stats()
    leaves = [v[1] for v in stats]
    splits = [sum(v[2]) for v in stats]
    if any(n != s + 1 for n, s in zip(leaves, splits, strict=True)):
        raise ValueError("inconsistent tree topology")
    ids = model.apply(x)
    np.testing.assert_array_equal([len(np.unique(col)) for col in ids.T], leaves)
    return dict(nodes=sum(leaves) + sum(splits), depths=[v[0] for v in stats],
                leaves=leaves, training_partitions=digest(ids))


def labels(q, model, output, time):
    owned = time("query_input", lambda: _features(q))
    margins = time("owned_margins", lambda: model.decision_function(owned))
    np.testing.assert_allclose(margins, q @ model.coef_.T + model.intercept_, atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(time("first_maximum", lambda: model.classes_[margins.argmax(axis=1)]),
                                  output)
    np.testing.assert_array_equal(time("owned_response", lambda: model.predict(owned)), output)
    # A block can dispatch to a different product kernel. Verify both labels
    # and real-valued margins, including the final short block.
    errors = {}
    for size in (512, 2048):
        def blocked():
            return np.concatenate([model.predict(q[i:i + size]) for i in range(0, len(q), size)])

        np.testing.assert_array_equal(time(f"block_{size}", blocked), output)
        score = np.concatenate([model.decision_function(q[i:i + size]) for i in range(0, len(q), size)])
        np.testing.assert_allclose(score, margins, atol=1e-9, rtol=1e-9)
        errors[str(size)] = float(np.max(np.abs(score - margins)))
    return dict(classes=len(model.classes_), margins=digest(margins), block_errors=errors)


def text(x, y, q, model, output, time):
    if not (x.has_canonical_format and q.has_canonical_format):
        raise ValueError("expected the packed canonical CSR representation")
    train = time("train_input", lambda: rust.prepare_input(x))
    other = time("owned_fit", lambda: rust.MultinomialNB(alpha=.1).fit(train, y))
    for field in ("classes_", "feature_count_", "class_count_", "feature_log_prob_", "class_log_prior_"):
        np.testing.assert_array_equal(getattr(model, field), getattr(other, field))
    query = time("query_input", lambda: rust.prepare_input(q))
    np.testing.assert_array_equal(time("owned_response", lambda: model.predict_proba(query)), output)
    # Independent reference stages. These are not sub-intervals of the Rust call.
    weights, prior = model.feature_log_prob_.T, model.class_log_prior_
    scores = time("reference_scores", lambda: q @ weights + prior)
    np.testing.assert_allclose(time("reference_softmax", lambda: softmax(scores, axis=1)), output,
                               rtol=1e-11, atol=1e-13)
    return dict(classes=len(model.classes_), counts=digest(model.feature_count_),
                empty_rows=int(np.count_nonzero(np.diff(q.indptr) == 0)))


def run(config, stream):
    x, y, q = worker.unpack(stream, config)
    if config["method"] == "predict_proba" or config["study"] == "labels":
        y = y.astype(np.int64)
    phases = {}

    def time(name, call):
        phases[name], value = measure(call, 3, record_cpu=True)
        return value

    ctor = getattr(rust, config["estimator"])
    # A control for the sampler itself. A reference to the input allocates no array.
    time("noop", lambda: x)
    model = time("fit", lambda: ctor(**config["options"]).fit(x, y))
    output = time("predict", lambda: getattr(model, config["method"])(q))
    if digest(output) != config["prediction"]:
        raise ValueError("changed v9 predictions")
    if hasattr(model, "classes_"):
        np.testing.assert_array_equal(model.classes_, np.unique(y))
    study = config["study"]
    if study == "ridge":
        checks = ridge(x, y, q, model, output, time)
    elif study == "trees":
        checks = trees(x, model, time)
    elif study == "labels":
        checks = labels(q, model, output, time)
    else:
        checks = text(x, y, q, model, output, time)
    # Use the real width and row order. These controls run after the public
    # calls; RSS can reuse allocator pages. Include a no-copy control at
    # every size. The full query input is timed above where applicable.
    for divisor in (8, 2, 1):
        rows = q[:max(1, q.shape[0] // divisor)]
        time(f"noop_{divisor}", lambda: rows)
        time(f"copy_{divisor}", lambda: _features(rows))
    return dict(phases=phases, checks=checks, output_bytes=output.nbytes,
                extension=sha256(Path(rust._native.__file__).read_bytes()).hexdigest(),
                wrappers=wrapper_digest(rust, check_bytecode=True))


def main():
    if sys.argv[1:2] == ["--worker"]:
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error")
            print(json.dumps(run(json.loads(sys.argv[2]), sys.stdin.buffer), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = FROZEN.read_bytes()
    rows = {(r["name"], r["model"], r["tag"]): r for r in map(json.loads, frozen.splitlines()[1:])}
    head = dict(study=args.study, repeats=3, threads=1, cpu=cpu_name(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, psutil=psutil.__version__,
                screen=sha256(frozen).hexdigest(),
                script=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as file:
        print(json.dumps(head), file=file, flush=True)
        for name in dict.fromkeys(n for n, _ in STUDIES[args.study]):
            models = ["extra"] if args.study == "trees" else ["linear"] if name == "bike" else None
            for case in cases(args.atlas, name, models):
                if (name, case.model) not in STUDIES[args.study]:
                    continue
                row = rows[name, case.model, case.tag]
                data, nnz = worker.pack(case)
                _, estimator, method, options = settings(case, 1e-4)
                if (sha256(data).hexdigest() != row["sha256"] or digest(case.truth) != row["truth_sha256"]
                        or nnz != row["nnz"] or options != row["options"] or estimator != row["estimator"]
                        or case.source != row["source"] or case.seed != row["seed"]
                        or [*case.x.shape, case.q.shape[0]] != row["shape"]):
                    raise ValueError(f"changed {name} case")
                config = dict(study=args.study, estimator=estimator, method=method, options=options,
                              nnz=nnz, shape=row["shape"], targets=row["target_shape"],
                              prediction=row["quality"]["rust"]["sha256"])
                cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(config)]
                result = json.loads(subprocess.check_output(cmd, input=data, timeout=1500))
                del data
                print(json.dumps(dict(name=name, model=case.model, tag=case.tag, inputs=row["sha256"],
                                      truth=row["truth_sha256"], config=config, **result), allow_nan=False),
                      file=file, flush=True)
                print(name, case.model, case.tag, flush=True)


if __name__ == "__main__":
    main()
