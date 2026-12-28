"""Audit the matched Lloyd wheels, batched controls and native replay without datasets."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import median

from benchatlas_parity_report import FROZEN, V9, check_digest, comparison, lloyd_batches, require
from benchatlas_resume import records, same
from benchatlas_short_rows import SOURCE, short_cases
from benchatlas_traversal import CLOCKS, changes


BASE = "85c6de7da7fe2351bf449a6364030f04fe6334f9"
PILOT = "4a51197f73abe122070cec52a062ab972a2d763d"
PHASES = ("tolerance", "first", "updates", "searches", "query")


def validate_native(path, public):
    head, *rows = records(path.read_bytes())
    check_digest(head["test"])
    script = Path(__file__).with_name("benchatlas_short_rows.py")
    require(head["screen"] == V9 and head["clocks"] == ["process_cpu_ns", "elapsed_ns"]
            and all(same(head[k], public[k]) for k in ("cpu", "python", "numpy", "threads"))
            and head["source"] == sha256(SOURCE.read_bytes()).hexdigest()
            and head["script"] == sha256(script.read_bytes()).hexdigest(), "changed native protocol")
    for row, ref in zip(rows, short_cases(), strict=True):
        control = ref["trials"][0]["rust"]
        n, p, _ = ref["shape"]
        require(row["tag"] == ref["tag"] and row["inputs"] == ref["sha256"]
                and row["prediction"] == ref["quality"]["rust"]["sha256"]
                and row["centers"] == control["centers_sha256"] and len(row["trials"]) == 3,
                "changed native case")
        # Digits terminates on the next label check. PCA32 reaches max_iter.
        count = control["iterations"] - int(ref["name"] == "digits")
        for t in row["trials"]:
            require(same(t["steps"], control["iterations"]) and same(t["inertia"], control["inertia"])
                    and len(t["updates"]) == len(t["searches"]) == count
                    and same(t["bytes"], dict(assignments=16*n, sums=80*p, packed=80*p, counts=80)),
                    "changed native state or workspace")
            for pair in [t["tolerance"], t["first"], *t["updates"], *t["searches"], t["query"]]:
                require(isinstance(pair, list) and len(pair) == 2
                        and all(type(v) is int and v > 0 for v in pair), "invalid native clock")
    return rows


def measurements(folder):
    public, batches, native = [folder / f"lloyd-matched-{k}.jsonl" for k in ("public", "batches", "native")]
    head, rows, refs, _, builds = comparison(public, "cluster")
    require((head["baseline_revision"], head["candidate_revision"]) == (BASE, PILOT)
            and builds["rust"][1] == builds["baseline"][1], "unmatched wheels")
    for row, ref in zip(rows, refs, strict=True):
        require(same(row["quality"]["rust"], ref["quality"]["rust"]), "changed assignments")
    with redirect_stdout(StringIO()):
        require(lloyd_batches(batches) == builds, "different batch wheels")
    batch, *trials = records(batches.read_bytes())
    grouped = {tag: [{engine: by_tag[tag] for engine, by_tag in t.items()} for t in trials]
               for tag in trials[0]["rust"]}
    return rows, batch, grouped, validate_native(native, head)


def summarize(tag, trials, calls):
    phases = ("fit", "predict")
    for engine in sorted(trials[0]):
        runs = [t[engine] for t in trials]
        times = [median(r[p][c] for r in runs) / count
                 for p, count in zip(phases, calls) for c in CLOCKS]
        rss = [median(r[p]["extra_mib"] for r in runs) for p in phases]
        peak = median(max(r[p]["peak_mib"] for p in phases) for r in runs)
        print(tag, engine, *(f"{v:.4f}" for v in times), *(f"{v:.2f}" for v in [*rss, peak]))
    for phase in phases:
        values, counts, flag = changes(trials, phase)
        print(tag, phase, "pilot / baseline change %",
              *(f"{median(v):+.2f} [{min(v):+.2f}, {max(v):+.2f}]" for v in values),
              "slower", *counts, "regression" if flag else "")
        for other in ("baseline", "sklearn"):
            if other in trials[0]:
                print(tag, phase, other, "/ pilot",
                      *(f'{median(t[other][phase][c] / t["rust"][phase][c] for t in trials):.3f}'
                        for c in CLOCKS))


def report(folder):
    rows, batch, grouped, native = measurements(folder)
    print("CPU, elapsed ms per fit and prediction; MiB: fit increase, prediction increase, worker peak")
    for row in rows:
        print(row["tag"], row["shape"], "ARI", {e: q["score"] for e, q in row["quality"].items()})
        summarize(row["tag"], row["trials"], (1, 1))
    print("Batched Digits, same units")
    for tag, trials in grouped.items():
        summarize(tag, trials, (batch["fits"], batch["queries"]))
    print("Native medians in ms:", *PHASES)
    for row in native:
        trials = row["trials"]
        print(row["tag"], len(trials[0]["updates"]), "updates; bytes", trials[0]["bytes"])
        for i, clock in enumerate(("CPU", "elapsed")):
            def ms(t, phase):
                if phase in ("updates", "searches"):
                    return sum(pair[i] for pair in t[phase]) / 1e6
                return t[phase][i] / 1e6
            print(row["tag"], clock, *(f"{median(ms(t, p) for t in trials):.4f}" for p in PHASES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=FROZEN.parent.parent)
    report(parser.parse_args().folder)
