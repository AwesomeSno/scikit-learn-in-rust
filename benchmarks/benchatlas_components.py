"""Time public calls and input preparation on the frozen logistic, tree and text splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import warnings

from benchatlas import cases, cpu_name, settings, worker
from benchatlas_iteration import FROZEN, digest
from atlas.builds import wrapper_digest
from workload_curve import measure
import numpy as np
import psutil
import scipy
from scipy.sparse import csr_matrix, vstack
from threadpoolctl import threadpool_limits


def splits(atlas, study):
    frozen = list(map(json.loads, FROZEN.read_bytes().splitlines()[1:]))
    refs = [r for r in frozen if r["model"] == study and r["estimator"] != "Ridge"]
    for name in dict.fromkeys(r["name"] for r in refs):
        group = [r for r in refs if r["name"] == name]
        for case, ref in zip(cases(atlas, name, [study]), group, strict=True):
            data, nnz = worker.pack(case)
            _, estimator, method, options = settings(case, 1e-4)
            if (case.tag != ref["tag"] or case.model != study or case.seed != ref["seed"]
                    or case.source != ref["source"] or sha256(data).hexdigest() != ref["sha256"]
                    or digest(case.truth) != ref["truth_sha256"] or case.metric != ref["metric"]
                    or [*case.x.shape, case.q.shape[0]] != ref["shape"] or nnz != ref["nnz"]
                    or list(case.y.shape) != ref["target_shape"] or estimator != ref["estimator"]
                    or options != ref["options"]):
                raise ValueError(f"{name} {case.tag}: changed v9 input or recipe")
            yield ref, method, data
            del data


def metadata(study, script):
    return dict(study=study, cpu=cpu_name(), threads=1, warmup=1, repeats=3,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                psutil=psutil.__version__, screen=sha256(FROZEN.read_bytes()).hexdigest(),
                script=sha256(Path(script).read_bytes()).hexdigest())


def identity(ref):
    return dict(name=ref["name"], tag=ref["tag"], inputs=ref["sha256"],
                truth=ref["truth_sha256"], prediction=ref["quality"]["rust"]["sha256"])


def text_controls(api, x, y, q, model, output, time):
    def canonical(a):
        b = model._checked_matrix(a).astype(np.float64, copy=False).tocsr()
        if not b.has_canonical_format:
            b = b.copy()
            b.sum_duplicates()
        return b

    def transfer(a, name):
        b = time(name + "_canonical", lambda: canonical(a))

        def stage():
            if b.indptr.size + b.indices.size < 1 << 21:
                return b.indptr.astype(np.uintp), b.indices.astype(np.uintp)
            return b.indptr, b.indices

        offsets, indices = time(name + "_indices", stage)
        return time(name + "_transfer", lambda: api._native.Input.csr(
            b.shape, offsets, indices, b.data))

    train = transfer(x, "train")
    query = transfer(q, "query")
    other = time("owned_fit", lambda: api.MultinomialNB(alpha=.1).fit(train, y))
    np.testing.assert_array_equal(time("owned_predict", lambda: other.predict_proba(query)), output)
    # Two halves per stored entry and a deliberately empty final document.
    def duplicate(a):
        return csr_matrix((np.repeat(a.data / 2, 2), np.repeat(a.indices, 2),
                           2 * a.indptr), shape=a.shape)

    prefix = vstack((q[:512], csr_matrix((1, q.shape[1]))), format="csr")
    dup = duplicate(prefix)
    before = [a.copy() for a in (dup.indptr, dup.indices, dup.data)]
    folded = time("duplicate_canonical", lambda: canonical(dup))
    assert_same = np.testing.assert_array_equal
    assert_same(folded.indptr, prefix.indptr)
    assert_same(folded.indices, prefix.indices)
    assert_same(folded.data, prefix.data)
    assert_same(model.predict_proba(dup), model.predict_proba(prefix))
    assert_same(model.predict(dup), model.predict(prefix))
    for a, b in zip(before, (dup.indptr, dup.indices, dup.data), strict=True):
        assert_same(a, b)
    # Include an empty row and all classes in the training control as well.
    labels = np.r_[y[:512], model.classes_, y[0]]
    rows = np.r_[np.arange(512), np.unique(y, return_index=True)[1]]
    sample = vstack((x[rows], csr_matrix((1, x.shape[1]))), format="csr")
    left = api.MultinomialNB(alpha=.1).fit(sample, labels)
    right = api.MultinomialNB(alpha=.1).fit(duplicate(sample), labels)
    for field in ("classes_", "class_count_", "feature_count_", "feature_log_prob_", "class_log_prior_"):
        assert_same(getattr(left, field), getattr(right, field))
        assert_same(getattr(model, field), getattr(other, field))
    assert_same(left.predict_proba(prefix), right.predict_proba(dup))
    assert_same(model.predict(q), model.classes_[output.argmax(axis=1)])
    return dict(counts=digest(model.feature_count_), duplicate_entries=dup.nnz,
                empty_queries=int((np.diff(q.indptr) == 0).sum()))


def run(config):
    import sklearn_rust as api
    from sklearn_rust._base import _features
    from sklearn_rust.linear_model import _linear_labels

    x, y, q = worker.unpack(sys.stdin.buffer, config)
    probability = config["method"] == "predict_proba"
    if probability:
        y = y.astype(np.int64)
    phases = {}

    def time(name, call):
        phases[name], value = measure(call, 3, record_cpu=True)
        return value

    ctor = getattr(api, config["estimator"])
    time("noop", lambda: x)
    model = time("fit", lambda: ctor(**config["options"]).fit(x, y))
    output = time("predict", lambda: getattr(model, config["method"])(q))
    if digest(output) != config["prediction"]:
        raise ValueError("public prediction differs from v9")
    if probability:
        np.testing.assert_array_equal(model.classes_, np.unique(y))
    if config["study"] == "linear":
        time("train_input", lambda: _features(model._checked_matrix(x)))
        time("labels", lambda: _linear_labels(y))
        # Exercise the real blocking and assembly path with a zero-output callback.
        def empty(block):
            return np.zeros((block.shape[0], len(model.classes_)))

        blank = time("query_wrapper", lambda: model._query(q, empty))
        if blank.shape != output.shape or blank.any():
            raise ValueError("invalid wrapper control")
        checks = dict(steps=int(model.n_iter_[0]), classes=len(model.classes_))
    elif config["study"] == "nb":
        checks = text_controls(api, x, y, q, model, output, time)
    else:
        from benchatlas_binding_costs import trees
        checks = trees(x, model, time)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(phases=phases, checks=checks, peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
                extension=sha256(Path(api._native.__file__).read_bytes()).hexdigest(),
                wrappers=wrapper_digest(api, check_bytecode=True))


def main():
    if sys.argv[1:2] == ["--worker"]:
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error")
            print(json.dumps(run(json.loads(sys.argv[2])), allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=("linear", "extra", "nb"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as out:
        print(json.dumps(metadata(args.study, __file__)), file=out, flush=True)
        for ref, method, data in splits(args.atlas, args.study):
            info = identity(ref)
            config = dict(study=args.study, shape=ref["shape"], nnz=ref["nnz"], targets=ref["target_shape"],
                          estimator=ref["estimator"], options=ref["options"], method=method,
                          prediction=info["prediction"])
            cmd = [sys.executable, "-B", __file__, "--worker", json.dumps(config)]
            result = json.loads(subprocess.check_output(cmd, input=data, timeout=1800))
            del data
            if args.study == "linear" and result["checks"]["steps"] != ref["trials"][0]["rust"]["iterations"]:
                raise ValueError(f"{ref['name']}: changed step count")
            print(json.dumps(dict(info, **result), allow_nan=False), file=out, flush=True)
            print(info["name"], info["tag"], info["prediction"][:12], flush=True)


if __name__ == "__main__":
    main()
