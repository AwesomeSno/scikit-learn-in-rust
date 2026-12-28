"""Compare two matched sparse Ridge studies without pooling their timings."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import median

from benchatlas_parity_report import FROZEN, check_builds, check_digest, recorder, recording, report, require
from benchatlas_resume import records, same
from benchatlas_sparse_queries import check_public


ORIGINAL = "d6ef0ff47b596652bea06a0f78a0654c102d28dbea541c5607551fcb5419b693"
PHASES = ("fit", "predict")
CLOCKS = ("cpu_median_ms", "median_ms")
ZONE_BANDS = ("1–99", "100–999", "1000+")


def check(public, defaults):
    """Only the reference solver and independent check should change."""
    with redirect_stdout(StringIO()):
        expected = check_public(public)
    prior, controls = recording(public)
    head, rows = recording(defaults)
    require(same(head, dict(prior, check_ridge=False)), "changed default comparison settings")
    require(len(rows) == len(controls), "incomplete default study")
    original = (FROZEN.parent.parent / "benchatlas-746357ff/screen.jsonl").read_bytes()
    require(sha256(original).hexdigest() == ORIGINAL, "changed original screen")
    rossmann, = [r for r in records(original)[1:] if r["name"] == "rossmann"]
    builds = {}
    for row, ref in zip(rows, controls, strict=True):
        # The recorder omits the inter-wheel gap when it requires exact
        # prediction agreement instead of running an independent solve.
        metadata = {k: v for k, v in ref.items() if k not in (
            "trials", "quality", "max_output_gap", "max_rust_output_gap")}
        metadata.update(sklearn_options={"alpha": 1.}, ridge_errors=None, ridge_reference=None)
        require(same({k: v for k, v in row.items() if k not in ("trials", "quality", "max_output_gap")},
                     metadata), "changed default inputs or solver")
        for trial, previous in zip(row["trials"], ref["trials"], strict=True):
            require(list(trial) == list(previous), "changed default engine order")
            check_builds(trial, builds, False)
            for e, run in trial.items():
                require(run.get("warnings") == [] and ("csr_conversion" in run) == (e != "sklearn"),
                        "unexpected warning or missing CSR measurement")
        require(builds == expected, "different default comparison wheels")
        for e in ("rust", "baseline"):
            require(same(row["quality"][e], ref["quality"][e]), "changed Rust predictions")
        score = row["quality"]["sklearn"]
        check_digest(score["sha256"])
        gap = row["max_output_gap"]
        require(type(gap) is float and 0 <= gap < float("inf")
                and type(score["score"]) is float and isfinite(score["score"]) and score["score"] >= 0,
                "invalid default score or prediction gap")
        if row["name"] == "movies":
            require(same(score, ref["quality"]["sklearn"]) and gap == ref["max_output_gap"],
                    "changed MovieLens control")
        elif row["name"] == "rossmann":
            require(all(same(row[k], rossmann[k]) for k in ("source", "sha256", "truth_sha256", "options"))
                    and same(score, rossmann["quality"]["sklearn"]), "changed original Rossmann control")
        else:
            # The MAE difference cannot exceed the largest prediction difference.
            require(abs(score["score"] - row["quality"]["rust"]["score"]) <= gap + 1e-12,
                    "inconsistent Taxi MAE")
    return controls, rows


def ratios(row, phase, queries=0):
    """One ratio per round and clock, including any projected responses."""
    def duration(run, clock):
        return run[phase][clock] + queries * run["predict"][clock]

    return [[duration(t["sklearn"], k) / duration(t["rust"], k) for t in row["trials"]] for k in CLOCKS]


def threshold(row, pairs):
    if report.quality_cost(row, "rust") > report.quality_cost(row, "sklearn"):
        return "lower quality"
    slower_clock = min(median(x) for x in pairs)
    return next((f"{factor}×" for factor in (100, 10) if slower_clock >= factor), "—")


def summarize(controls, rows):
    print("Times in ms (CPU / elapsed), memory in MiB. Medians of six rounds.\n")
    print("| Case | Engine | Error | Fit | Prediction | Peak | Fit / query increase |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for row in rows:
        for e in ("baseline", "rust", "sklearn"):
            runs = [t[e] for t in row["trials"]]
            times = [" / ".join(f"{median(r[p][k] for r in runs):,.3f}" for k in CLOCKS) for p in PHASES]
            peak = median(max(r[p]["peak_mib"] for p in PHASES) for r in runs)
            extra = " / ".join(f"{median(r[p]['extra_mib'] for r in runs):.2f}" for p in PHASES)
            print(f"| {row['name']} | {e} | {row['quality'][e]['score']:.12f} | "
                  f"{times[0]} | {times[1]} | {peak:.2f} | {extra} |")
    print("\nScikit-learn / proposed Rust, paired median [range]. "
          "Thresholds require both medians and six-decimal quality.\n")
    print("| Reference | Case | Phase | CPU | Elapsed | Qualifies |")
    print("|---|---|---|---:|---:|---:|")
    for name, cases in (("Historical", controls), ("Default", rows)):
        for row in cases:
            for phase, n in (("fit", 0), ("predict", 0), ("fit", 1), ("fit", 10), ("fit", 100)):
                pairs = ratios(row, phase, n)
                cells = [f"{median(x):.3f} [{min(x):.3f}, {max(x):.3f}]" for x in pairs]
                label = f"fit + {n}" if n else phase
                print(f"| {name} | {row['name']} | {label} | {cells[0]} | {cells[1]} | {threshold(row, pairs)} |")


def taxi_gaps(x, q, differences):
    """Inspect large prediction disagreements using only training-zone counts."""
    import numpy as np

    # The frozen encoder stores pickup zone, day of week and hour in
    # that order. The query has no unseen zones. No trip IDs are saved.
    zones = x.shape[1] - 7 - 24

    def zone_ids(matrix):
        require(matrix.has_canonical_format and np.all(np.diff(matrix.indptr) == 3)
                and np.all(matrix.data == 1.), "unexpected Taxi indicators")
        zone, weekday, hour = matrix.indices.reshape(-1, 3).T
        require(np.all(zone < zones) and np.all((weekday >= zones) & (weekday < zones + 7))
                and np.all(hour >= zones + 7), "unexpected Taxi category order")
        return zone

    counts = np.bincount(zone_ids(x), minlength=zones)[zone_ids(q)]
    require(counts.min() >= 1, "unseen pickup zone")
    groups = np.searchsorted([100, 1000], counts, side="right")
    output = {}
    for i, name in enumerate(ZONE_BANDS):
        values = differences[groups == i]
        output[name] = dict(rows=len(values), over_second=int(np.sum(values > 1 / 60)),
                            over_minute=int(np.sum(values > 1)), maximum=float(values.max()))
    return output


def refit(atlas, controls):
    """Run both defaults and an independent solve outside the timed workers."""
    from benchatlas import cases, quality, sparse_reference, worker
    from atlas.builds import wrapper_digest
    import numpy as np
    import scipy
    import sklearn
    import sklearn_rust as rust
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits

    yield dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__,
               extension=sha256(Path(rust._native.__file__).read_bytes()).hexdigest(),
               wrapper=wrapper_digest(rust, check_bytecode=True), worker=recorder(), threads=1)
    with threadpool_limits(limits=1):
        for row in controls:
            case, = cases(atlas, row["name"], None)
            data, _ = worker.pack(case)
            require(same(case.source, row["source"]) and sha256(data).hexdigest() == row["sha256"]
                    and sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest() == row["truth_sha256"],
                    "changed verification split")
            del data
            model = Ridge(alpha=1.).fit(case.x, case.y)
            candidate = rust.Ridge(alpha=1.).fit(case.x, case.y)
            expected, residual, steps, nnz = sparse_reference(case)
            predictions = {"rust": candidate.predict(case.q), "sklearn": model.predict(case.q)}
            scores, errors = {}, {}
            for engine, values in predictions.items():
                require(values.shape == expected.shape == (len(case.truth),), "changed prediction shape")
                scores[engine] = dict(quality(case, values), sha256=sha256(values.tobytes()).hexdigest())
                errors[engine] = float(np.max(abs(values - expected)))
            differences = abs(predictions["sklearn"] - predictions["rust"])
            result = dict(name=case.name, sha256=row["sha256"], truth_sha256=row["truth_sha256"],
                          solver=model.solver_, tol=model.tol, max_iter=model.max_iter,
                          reference=sha256(expected.tobytes()).hexdigest(), residual=float(residual),
                          steps=steps, gram_nnz=nnz, quality=scores, errors=errors,
                          max_output_gap=float(differences.max()))
            if case.name == "taxi":
                result["zone_support"] = taxi_gaps(case.x, case.q, differences)
            yield result


def check_refits(results, controls, rows):
    head, *checks = results
    build = rows[0]["trials"][0]["rust"]
    prior, movie, *_ = records((FROZEN.parent.parent / "parity-movie-pairs.jsonl").read_bytes())
    expected = {k: prior[k] for k in ("sklearn", "numpy", "scipy")}
    expected.update(extension=build["extension_sha256"], wrapper=build["wrapper_sha256"], worker=recorder(), threads=1)
    require(same(head, expected) and len(checks) == len(rows), "changed refit environment or count")
    for test, ref, row in zip(checks, controls, rows, strict=True):
        require(all(same(test[k], row[k]) for k in ("name", "sha256", "truth_sha256", "max_output_gap"))
                and same(test["quality"], {e: row["quality"][e] for e in ("rust", "sklearn")}),
                "changed refit split or predictions")
        require(test["solver"] == "sparse_cg" and test["tol"] == 1e-4 and test["max_iter"] is None,
                "unexpected default solver")
        check_digest(test["reference"])
        require(type(test["residual"]) is float and 0 <= test["residual"] <= 1e-7
                and type(test["steps"]) is int and 0 < test["steps"] <= 4000
                and type(test["gram_nnz"]) is int and 0 < test["gram_nnz"] <= row["shape"][1] ** 2,
                "invalid independent solve")
        errors = test["errors"]
        if row["name"] == "movies":
            require(test["reference"] == movie["reference"] and errors["rust"] == movie["errors"]["baseline"]
                    and errors["sklearn"] == movie["errors"]["sklearn"], "changed MovieLens reference")
        else:
            require(errors["rust"] == ref["ridge_errors"]["rust"], "changed independent Rust error")
        # Each distance to the reference bounds the difference between
        # the two remaining distances (reverse triangle inequality).
        a, b = errors["rust"], errors["sklearn"]
        require(all(type(v) is float and isfinite(v) and v >= 0 for v in (a, b))
                and abs(a - b) - 1e-12 <= row["max_output_gap"] <= a + b + 1e-12,
                "inconsistent distances to the independent reference")
        print(row["name"], "max errors (Rust, default scikit-learn)", a, b,
              "steps / residual / Gram entries", test["steps"], test["residual"], test["gram_nnz"])
        if row["name"] == "taxi":
            bands = test["zone_support"]
            require(tuple(bands) == ZONE_BANDS and sum(v["rows"] for v in bands.values()) == row["shape"][2]
                    and max(v["maximum"] for v in bands.values()) == row["max_output_gap"], "changed Taxi bands")
            for name, v in bands.items():
                require(all(type(v[k]) is int for k in ("rows", "over_minute", "over_second"))
                        and 0 <= v["over_minute"] <= v["over_second"] <= v["rows"] and v["rows"] > 0
                        and type(v["maximum"]) is float and 0 <= v["maximum"]
                        and (v["maximum"] > 1) == bool(v["over_minute"])
                        and (v["maximum"] > 1 / 60) == bool(v["over_second"]), "invalid Taxi differences")
                print("Training trips per pickup zone:", name, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("defaults", type=Path)
    parser.add_argument("--refits", type=Path, help="validate independent refits; new output path with --atlas")
    parser.add_argument("--atlas", type=Path, help="regenerate default predictions and the SciPy reference")
    args = parser.parse_args()
    previous, current = check(args.public, args.defaults)
    summarize(previous, current)
    if args.atlas:
        results = list(refit(args.atlas, previous))
        check_refits(results, previous, current)
        if args.refits:
            with args.refits.open("x") as out:
                for record in results:
                    print(json.dumps(record, allow_nan=False), file=out)
    elif args.refits:
        check_refits(records(args.refits.read_bytes()), previous, current)
