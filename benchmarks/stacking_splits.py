"""Check and measure day-disjoint stacking on the UCI Bike Sharing calendar."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from threadpoolctl import threadpool_limits


ARCHIVE = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
ALPHAS = (1., 10., 100., 1000.)


def calendar(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("expected the pinned UCI Bike Sharing zip")
    with ZipFile(BytesIO(raw)) as archive, archive.open("hour.csv") as stream:
        rows = list(csv.DictReader(TextIOWrapper(stream, encoding="ascii")))
    # Same fixed feature map and year boundary as src/real/bike.rs. Keep
    # date keys out of X and all 2012 counts out of the Rust process.
    x = np.zeros((len(rows), 68), dtype="<f8")
    for i, r in enumerate(rows):
        x[i, int(r["workingday"]) * 24 + int(r["hr"])] = 1
        x[i, 48 + int(r["mnth"]) - 1] = 1
        x[i, 60 + int(r["weekday"])] = 1
        x[i, 67] = int(r["holiday"])
    y = np.array([r["cnt"] for r in rows], dtype="<f8")
    dates = np.array([r["dteday"] for r in rows], dtype="datetime64[D]")
    n = 8645
    if (len(dates) != n + 8734 or dates[:n].max() >= dates[n:].min()
            or len(np.unique(dates[:n])) != 365):
        raise ValueError("unexpected chronological split")
    days = (dates[:n] - dates[0]).astype("<f8")
    return x[:n], y[:n], days, x[n:], y[n:]


def measure(binary, mode, threads, payload):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with subprocess.Popen([binary, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env) as child:
        # The worker consumes the four arrays before returning any bytes.
        child.stdin.write(payload)
        child.stdin.close()
        output = child.stdout.read()
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise RuntimeError(f"{mode}: worker exited with {child.returncode}")
    header, values = output.split(b"\n", 1)
    samples = np.array(json.loads(header))
    if (samples.shape != (3, 3) or not np.isfinite(samples).all()
            or np.any(samples <= 0) or np.any(samples[:, 2] != 25)):
        raise ValueError("invalid timing or fit count")
    return dict(mode=mode, threads=threads, fits=int(samples[0, 2]),
                fit_ms=samples[:, 0].tolist(), predict_ms=samples[:, 1].tolist(),
                process_cpu_ms=1000 * (usage.ru_utime + usage.ru_stime),
                peak_mib=usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)), values


def check(data, payload, values):
    x, y, days, query, truth = data
    n = len(y)
    folds = np.frombuffer(values[:n], dtype=np.uint8)
    if set(folds) != set(range(5)) or len(set(zip(days, folds))) != 365:
        raise ValueError("a day crossed folds or a fold is missing")
    predictions = np.frombuffer(values[n:], dtype="<f8")
    z = predictions[:n * len(ALPHAS)].reshape(n, len(ALPHAS))
    output = predictions[z.size:]
    if output.shape != truth.shape or not np.isfinite(predictions).all():
        raise ValueError("invalid predictions")
    cv = list(PredefinedSplit(folds).split())
    members = [(str(i), Ridge(alpha=a)) for i, a in enumerate(ALPHAS)]
    with threadpool_limits(limits=1):
        columns = np.column_stack([cross_val_predict(m, x, y, cv=cv) for _, m in members])
        stack = StackingRegressor(members, final_estimator=Ridge(alpha=1.), cv=cv)
        forecast = stack.fit(x, y).predict(query)
    np.testing.assert_allclose(z, columns, rtol=0, atol=1e-7)
    np.testing.assert_allclose(output, forecast, rtol=0, atol=1e-7)
    return dict(archive_sha256=ARCHIVE, payload_sha256=sha256(payload).hexdigest(),
                folds_sha256=sha256(folds).hexdigest(), columns_sha256=sha256(z).hexdigest(),
                prediction_sha256=sha256(output).hexdigest(), truth_sha256=sha256(truth).hexdigest(),
                alphas=ALPHAS, sklearn=sklearn.__version__, numpy=np.__version__,
                fold_sizes=np.bincount(folds).tolist(), mae=float(np.mean(abs(output - truth))),
                max_column_error=float(abs(z - columns).max()),
                max_prediction_error=float(abs(output - forecast).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("peak RSS measurement requires macOS or Linux")
    data = calendar(args.archive)
    payload = b"".join(a.tobytes() for a in data[:-1])
    baseline = None
    runs = {(t, mode): [] for t in (1, 2) for mode in ("serial", "bounded")}
    with args.output.open("x") as out:
        for i in range(6):
            for threads, mode in runs if i % 2 == 0 else reversed(runs):
                sample, values = measure(args.binary.resolve(), mode, threads, payload)
                if baseline is None:
                    baseline = values
                    header = check(data, payload, values)
                    print(json.dumps(header, allow_nan=False), file=out, flush=True)
                    print(header)
                if values != baseline:
                    raise ValueError("fold assignments, held-out features or forecasts changed")
                runs[threads, mode].append(sample)
                print(json.dumps(dict(round=i, **sample), allow_nan=False), file=out, flush=True)
    for key, samples in runs.items():
        print(key)
        for field in ("fit_ms", "predict_ms", "peak_mib", "process_cpu_ms"):
            values = [median(s[field]) if isinstance(s[field], list) else s[field] for s in samples]
            print(f"{field}: {median(values):.3f} [{min(values):.3f}, {max(values):.3f}]")


if __name__ == "__main__":
    main()
