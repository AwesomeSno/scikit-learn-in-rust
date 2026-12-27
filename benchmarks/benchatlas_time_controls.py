"""Recheck online label timing and earlier pickup-only Taxi validation windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import time
import warnings

from benchatlas import cases, cpu_name, raw, worker
from benchatlas_iteration import FROZEN, digest
from atlas.builds import wrapper_digest
import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as parquet
import sklearn
from sklearn.preprocessing import OneHotEncoder
import sklearn_rust as rust
from threadpoolctl import threadpool_limits


def replay(case, model):
    n = len(case.x)
    model.partial_fit(case.x, case.y[:n], classes=np.array([0, 1]))
    out = np.empty(len(case.q))
    for i in range(len(case.q)):
        query = case.q[i:i + 1]
        out[i] = model.predict(query)[0]
        model.partial_fit(query, case.y[n + i:n + i + 1])
    return out


def window(scores):
    sums = np.cumsum(np.r_[0, scores], dtype=np.int64)
    counts = sums[1000:] - sums[:-1000]
    return dict(accuracy=float(scores.mean()), worst_start=int(counts.argmin()),
                worst=int(counts.min()), last=int(counts[-1]))


def electricity(atlas, refs):
    for case in cases(atlas, "electricity", None):
        ref = refs[case.name, case.tag]
        if (ref["source"] != case.source or sha256(worker.pack(case)[0]).hexdigest() != ref["sha256"]
                or digest(case.truth) != ref["truth_sha256"] or ref["naive"] != case.naive):
            raise ValueError("changed electricity stream")
        lag = case.y[len(case.x) - 1:-1]
        if case.tag == "history":
            np.testing.assert_array_equal(case.q[:, 0], lag)
            np.testing.assert_array_equal(case.x[:, 0], np.r_[.5, case.y[:len(case.x)-1]])
        values = replay(case, rust.GaussianNB())
        result = dict(**case.evaluate(values), sha256=digest(values))
        if result != ref["quality"]["rust"]:
            raise ValueError("changed prediction order or rolling accuracy")
        yield dict(name=case.name, tag=case.tag, inputs=ref["sha256"], prediction=result["sha256"],
                   model=window(values == case.truth), persistence=window(lag == case.truth))


def split(pickup, dropoff, zone, cutoff, end):
    minutes = (dropoff - pickup).dt.total_seconds() / 60.
    valid = ((pickup >= pd.Timestamp("2024-01-01")) & (pickup < end)
             & (minutes > 0) & (minutes <= 1440) & (zone > 0))
    before = valid & (pickup < cutoff)
    train = before & (dropoff < cutoff)
    test = valid & (pickup >= cutoff) & (dropoff < end)
    return train, test, minutes, int((before & ~train).sum())


def predict(method, a, y, b):
    if method == "ridge":
        encoder = OneHotEncoder(handle_unknown="ignore")
        model = rust.Ridge(alpha=1.).fit(encoder.fit_transform(a), y)
        return model.predict(encoder.transform(b)), 0
    target = pd.Series(y)
    zones = target.groupby(a[:, 0]).median()
    result = zones.reindex(b[:, 0]).to_numpy()
    missing = ~np.isfinite(result)
    if missing.any():
        result[missing] = np.median(y)
    if method == "zone":
        return result, int(missing.sum())

    def keys(x):
        return [x[:, 0], x[:, 2], x[:, 1] >= 5]

    table = target.groupby(keys(a)).agg(["size", "median"])
    cells = table.loc[table["size"] >= 30, "median"].reindex(pd.MultiIndex.from_arrays(keys(b)))
    use = np.isfinite(cells.to_numpy())
    return np.where(use, cells.to_numpy(), result), int((~use).sum())


def taxi(atlas, refs):
    source, pin = raw(atlas, "taxi")
    ref = refs["taxi", ""]["source"]
    if any(ref[k] != pin[k] for k in ("revision", "hashes")):
        raise ValueError("changed Taxi source")
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID"]
    last = pd.Timestamp("2024-01-25")
    # Never load the final holdout into the validation frame.
    table = parquet.read_table(source, columns=cols, use_threads=False,
                               filters=[(cols[0], "<", last), (cols[1], "<", last)])
    pickup, dropoff, zone = (table[col].to_pandas() for col in cols)
    for day in (11, 18):
        cutoff = pd.Timestamp(2024, 1, day)
        end = cutoff + pd.Timedelta(days=7)
        train, test, minutes, excluded = split(pickup, dropoff, zone, cutoff, end)
        if not (train.any() and test.any() and dropoff[train].max() < cutoff <= pickup[test].min()
                and dropoff[test].max() < end <= last):
            raise ValueError("point-in-time embargo failed")
        if day == 18 and train.sum() + test.sum() + excluded != refs["taxi", ""]["shape"][0]:
            raise ValueError("different pre-holdout population")

        def features(mask):
            t = pickup[mask]
            return np.column_stack((zone[mask], t.dt.dayofweek, t.dt.hour))

        y, truth = minutes[train].to_numpy(), minutes[test].to_numpy()
        methods = {}
        for method in ("ridge", "zone", "cell"):
            cpu, start = time.process_time_ns(), time.perf_counter_ns()
            a, b = features(train), features(test)
            values, fallback = predict(method, a, y, b)
            elapsed, used = time.perf_counter_ns() - start, time.process_time_ns() - cpu
            errors = np.abs(truth - values)
            groups = pd.Series(errors).groupby(b[:, 0]).agg(["size", "mean"])
            # Suppress small groups so a single trip cannot be reconstructed.
            zones = {str(int(i)): [int(n), float(v)] for i, n, v in groups.itertuples() if n >= 30}
            methods[method] = dict(mae=float(errors.mean()), fallbacks=fallback, zones=zones,
                                   elapsed_ms=elapsed / 1e6, cpu_ms=used / 1e6, prediction=digest(values))
        yield dict(name="taxi", tag=f"jan{day}", train=len(y), validation=len(truth),
                   embargo=excluded, training=digest(a), queries=digest(b),
                   target=digest(y), truth=digest(truth), methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen = FROZEN.read_bytes()
    refs = {(r["name"], r["tag"]): r for r in map(json.loads, screen.splitlines()[1:])}
    header = dict(threads=1, cpu=cpu_name(), python=platform.python_version(), numpy=np.__version__,
                  pandas=pd.__version__, pyarrow=pyarrow.__version__, sklearn=sklearn.__version__,
                  screen=sha256(screen).hexdigest(),
                  script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  extension=sha256(Path(rust._native.__file__).read_bytes()).hexdigest(),
                  wrappers=wrapper_digest(rust, check_bytecode=True))
    with args.output.open("x") as out, threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        print(json.dumps(header), file=out, flush=True)
        for generate in (electricity, taxi):
            for row in generate(args.atlas, refs):
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(row["name"], row["tag"], row.get("model") or
                      {k: v["mae"] for k, v in row["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
