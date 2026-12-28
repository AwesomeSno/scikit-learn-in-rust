"""Check the short-row Ridge experiment and recompute costs from paired rounds."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import median

import benchatlas_sparse_batches as batches
import benchatlas_sparse_queries as queries
from benchatlas_parity_report import FROZEN, require
from benchatlas_resume import records


PREVIOUS = "85c6de7da7fe2351bf449a6364030f04fe6334f9"
PILOT = "d0b634b278d6d13326d422494f8c65dbe7a461a3"
CLOCKS = ("cpu_median_ms", "median_ms")


def measurements(folder):
    public, synthetic, first, repeat = [
        folder / f"csr-traversal-{key}.jsonl" for key in ("public", "synthetic", "batches", "repeat")
    ]
    # Reuse the original validators, including reversed orders, worker
    # identities, all recorded clocks, source data, quality and predictions.
    with redirect_stdout(StringIO()):
        builds = queries.check_public(public)
        require(queries.check(synthetic)["rust"] == builds["rust"], "different synthetic wheel")
        for path in (first, repeat):
            require(batches.check(path) == builds, "different batch wheels")
    require(builds["baseline"][1] == builds["rust"][1], "different Python wrappers")
    head, *rows = records(public.read_bytes())
    require((head["baseline_revision"], head["candidate_revision"]) == (PREVIOUS, PILOT),
            "unexpected source revisions")
    prior = records((FROZEN.parent.parent / "parity-synthetic-queries.jsonl").read_bytes())
    samples = records(synthetic.read_bytes())[1:]
    for old, new in zip(prior[1:], samples, strict=True):
        for a, b in zip(old["samples"], new["samples"], strict=True):
            require(all(a[k] == b[k] for k in ("indices", "output")), "changed synthetic response")
    _, *initial = records(first.read_bytes())
    _, *repeated = records(repeat.read_bytes())
    for a, b in zip(initial, repeated, strict=True):
        require(a["trials"] != b["trials"], f'{a["name"]}: duplicate batch recording')
    return samples, {"public": rows, "batches": initial, "repeat": repeated}


def changes(trials, phase):
    ratios = [[t["rust"][phase][clock] / t["baseline"][phase][clock] for t in trials]
              for clock in CLOCKS]
    slower = [sum(r > 1 for r in values) for values in ratios]
    flagged = all(median(v) > 1.05 for v in ratios) and max(slower) >= 5
    return [[100 * (r - 1) for r in values] for values in ratios], slower, flagged


def report(folder):
    samples, studies = measurements(folder)
    print("Synthetic µs, public / conversion / native / prepared")
    for data in samples:
        for row in data["samples"]:
            for clock in CLOCKS:
                print(data["config"]["name"], row["rows"], clock,
                      *(f'{1000 * row["phases"][p][clock] / row["calls"]:.3f}' for p in queries.PHASES))
    for study, rows in studies.items():
        phases = ("fit", "predict") if study == "public" else batches.PHASES
        print(study, "ms per call (CPU, elapsed):", *phases, "; MiB: fit increase, predict increase, peak")
        for row in rows:
            name, trials = row["name"], row["trials"]
            if study == "public":
                print(name, row["metric"], {k: v["score"] for k, v in row["quality"].items()},
                      "max error vs independent solve", row["ridge_errors"])
                print(name, "pilot / sklearn prediction",
                      *(f'{median(t["rust"]["predict"][c] / t["sklearn"]["predict"][c] for t in trials):.3f}'
                        for c in CLOCKS))
            for engine in sorted(trials[0]):
                runs = [t[engine] for t in trials]
                times = []
                for phase in phases:
                    calls = 1 if study == "public" or phase == "fit" else batches.COUNTS[name]
                    times.extend(median(r[phase][c] for r in runs) / calls for c in CLOCKS)
                increases = [median(r[p]["extra_mib"] for r in runs) for p in ("fit", "predict")]
                peak = median(max(r[p]["peak_mib"] for p in ("fit", "predict")) for r in runs)
                print(name, engine, *(f"{x:.4f}" for x in times), *(f"{x:.2f}" for x in [*increases, peak]))
                if study == "public" and engine != "sklearn":
                    print(name, engine, "query conversion",
                          *(f'{median(r["csr_conversion"]["query"][c] for r in runs):.4f}' for c in CLOCKS))
            for phase in phases:
                values, counts, flag = changes(trials, phase)
                print(name, phase, "change %",
                      *(f"{median(v):+.2f} [{min(v):+.2f}, {max(v):+.2f}]" for v in values),
                      "slower", *counts, "regression" if flag else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=FROZEN.parent.parent)
    report(parser.parse_args().folder)
