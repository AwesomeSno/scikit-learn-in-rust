"""Audit a post-v9 comparison with the v9 candidate as the new Rust control."""
import argparse
from hashlib import sha256
from itertools import pairwise
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from random import Random
from re import fullmatch
from statistics import median

import benchatlas_report as report
from benchatlas_resume import records, recorded_orders, same, validate_diagnostics
from atlas.builds import check_builds


FROZEN = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v9/screen.jsonl"
V9 = "7c37f7c25c96fce7853a3c61e073c51c1a88eaad6de10b6dad453c9f9cd8c68e"
PREVIOUS = "19ceb1634f6d590695d2fc98608a6b8229e14ae7"
GOALS = dict(quality=.95, fit=.90, prediction=.90, peak=.95, joint=.80)
SNAPSHOTS = {
    "LogisticRegression": ("fraud", "har", "santander", "ieee"),
    "MultinomialNB": ("news", "imdb"),
    "Ridge": ("movies", "rossmann", "taxi"),
}
PILOTS = {"hist": ("har", "fraud", "cancer", "concrete", "bike", "housing", "bank"),
          "linear": ("fraud", "ieee", "bank", "credit")}


def require(test, message):
    if not test:
        raise ValueError(message)


def check_digest(value):
    require(isinstance(value, str) and fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")


def reference():
    require(sha256(FROZEN.read_bytes()).hexdigest() == V9, "changed frozen v9 recording")
    return report.load([FROZEN])


def recording(path):
    # Reject duplicate keys, truncated writes and nonstandard numeric constants
    # before the historical loader checks timings, quality and worker identities.
    records(path.read_bytes())
    host, rows = report.load([path])
    # The historical loader accepts close cached medians. Check exact
    # reconstruction before deciding who crossed a time or memory cutoff.
    for row in rows:
        for trial in row["trials"]:
            for run in trial.values():
                online = row["model"] == "online"
                if online:
                    validate_clock(run["replay"], "cpu_", host["repeats"])
                for phase in (run["fit"], run["predict"], *run.get("csr_conversion", {}).values()):
                    validate_phase(phase, repeats=host["repeats"], cpu=not online)
    return host, rows


def check_study(head, script):
    with FROZEN.open() as stream:
        reference = json.loads(next(stream))
    versions = {
        "benchatlas_forest_controls.py": ("sklearn",),
        "benchatlas_time_controls.py": ("sklearn", "pandas", "pyarrow"),
        "benchatlas_prepared.py": ("scipy", "host"),
        "benchatlas_lloyd_batches.py": ("host",),
        "benchatlas_binding_costs.py": ("scipy", "psutil"),
    }
    require(all(head.get(k) == reference[k] for k in ("cpu", "python", "numpy", *versions[script])),
            "changed study environment")
    require(same(head["threads"], 1) and head["screen"] == V9 == sha256(FROZEN.read_bytes()).hexdigest()
            and head["script"] == sha256(Path(__file__).with_name(script).read_bytes()).hexdigest(),
            "unexpected study protocol")
    if script in ("benchatlas_forest_controls.py", "benchatlas_time_controls.py"):
        for k in ("extension", "wrappers"):
            check_digest(head[k])


def check_case(row, old):
    key = (old["name"], old["model"], old["tag"])
    for field in ("name", "model", "tag", "seed", "shape", "nnz", "metric", "sha256",
                  "truth_sha256", "options", "sklearn_options", "naive", "estimator",
                  "target_shape", "ridge_reference"):
        require(same(row[field], old[field]), f"{key}: changed {field}")
    require(row["source"].keys() == old["source"].keys(), f"{key}: changed source metadata")
    for field, value in row["source"].items():
        if field == "shared_pca_ms":
            require(type(value) in (int, float) and 0 < value < float("inf"), f"{key}: invalid PCA timing")
        else:
            require(same(value, old["source"][field]), f"{key}: changed {field}")
    for result in row["quality"].values():
        check_digest(result["sha256"])
        json.dumps(result, allow_nan=False)
    require(type(row["max_output_gap"]) is float and 0 <= row["max_output_gap"] < float("inf"),
            f"{key}: invalid prediction gap")
    original = old["trials"][0]
    for engine, ref in (("baseline", "rust"), ("sklearn", "sklearn")):
        require(same(row["quality"][engine], old["quality"][ref]), f"{key}: changed {engine} control")
    unchanged = row["quality"]["rust"]["sha256"] == old["quality"]["rust"]["sha256"]
    if unchanged:
        require(row["max_output_gap"] == old["max_output_gap"], f"{key}: changed scikit-learn gap")
    if old["estimator"] == "RidgeClassifier":
        # Equal labels alone do not imply equal margins. When margins
        # also match the rebuilt control, the reference gap must agree.
        margins = row["margin_gap"]
        require(all(type(v) is float and 0 <= v <= 1e-7 for v in margins.values())
                and (margins["baseline"] != 0 or margins["sklearn"] == old["margin_gap"]["sklearn"]),
                f"{key}: inconsistent RidgeClassifier margins")
    for trial in row["trials"]:
        validate_diagnostics(row, trial, dict(original, baseline=original["rust"]))
    if old["ridge_errors"] is not None:
        require("max_rust_output_gap" in row and row["ridge_errors"]["baseline"] <= 1e-8,
                "missing or inaccurate independent Ridge comparison")
        for engine, ref in (("baseline", "rust"), ("sklearn", "sklearn")):
            require(same(row["ridge_errors"][engine], old["ridge_errors"][ref]),
                    f"{key}: changed {engine} Ridge reference error")
        if unchanged:
            require(same(row["max_rust_output_gap"], 0.) and same(row["quality"]["rust"], row["quality"]["baseline"])
                    and same(row["ridge_errors"]["rust"], row["ridge_errors"]["baseline"]),
                    "inconsistent scores or errors for identical Ridge outputs")
    elif unchanged:
        require(same(row["quality"]["rust"], row["quality"]["baseline"]),
                f"{key}: inconsistent quality for identical predictions")


def axes(row, engine, *, candidate="rust"):
    return (report.quality_cost(row, candidate) <= report.quality_cost(row, engine),
            report.timing(row, candidate, "fit") < report.timing(row, engine, "fit"),
            report.timing(row, candidate, "predict") < report.timing(row, engine, "predict"),
            report.peak(row, candidate) < report.peak(row, engine))


def recorder():
    scripts = Path(__file__).parent
    files = [scripts / "benchatlas.py", scripts / "workload_curve.py", *sorted((scripts / "atlas").glob("*.py"))]
    return sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def joint(rows):
    flags = [axes(r, "sklearn") for r in rows]
    counts = [*map(sum, zip(*flags)), sum(map(all, flags))]
    return {label: (n, ceil(target * len(rows))) for (label, target), n in zip(GOALS.items(), counts)}


def compare_screens(rows, frozen):
    """Compare with the same reference on the same cases, even when Rust controls differ."""
    before, after = joint(frozen), joint(rows)
    print("vs scikit-learn | previous | current | target | cases short")
    for label, (count, goal) in after.items():
        print(label, before[label][0], count, goal, max(0, goal - count), sep=" | ")
    for change in (True, False):
        print("gained" if change else "lost", "joint vs sklearn:")
        for i, (row, old) in enumerate(zip(rows, frozen, strict=True), 1):
            prev, now = axes(old, "sklearn"), axes(row, "sklearn")
            if all(now) == change != all(prev):
                differences = [k for k, a, b in zip(GOALS, prev, now) if a != b]
                print(i, report.title(row), ", ".join(differences))
    for phase in ("fit", "predict"):
        old, new = (report.clock_gaps(r, "sklearn", phase) for r in (frozen, rows))
        common = old.keys() & new.keys()
        print(phase, "slower on both clocks in both screens:", len(common))
        for key in sorted(common, key=lambda k: (-new[k][1], k)):
            print(*key, "CPU excess (ms), previous / current", old[key][1], new[key][1])


def gaps(row):
    """The four requirements use a single reference on a single case."""
    return tuple(name for name, ok in zip(GOALS, axes(row, "sklearn")) if not ok)


def phase_costs(row, phase, batches):
    """Return (scikit-learn, Rust) costs in quarter nanoseconds for each clock."""
    def ticks(clock, engine):
        # As in reuse_wins(), use integer costs before multiplying so an
        # exact 10× boundary cannot fail by one float ULP.
        cost = round(clock(row, engine, phase) * 4_000_000)
        if batches:
            cost += batches * round(clock(row, engine, "predict") * 4_000_000)
        return cost

    return [(ticks(clock, "sklearn"), ticks(clock, "rust")) for clock in (report.cpu_time, report.timing)]


def fast_cases(rows, phase, factor, *, batches=0, unrounded=False):
    """Count a fast phase or a projected fit plus a fixed number of predictions."""
    require(phase in ("fit", "predict") and (not batches or phase == "fit" and batches > 0),
            "expected one phase or a fit followed by predictions")
    return {(r["name"], r["model"], r["tag"]) for r in rows
             if r["model"] != "online" and quality_counts([r], None if unrounded else 6)[2] == 0
             and all(old >= factor * new for old, new in phase_costs(r, phase, batches))}


def clock_ratios(frozen, rows):
    """Use the same long scikit-learn fits in each screen to describe timing conditions."""
    return [report.timing(r, "sklearn", "fit") / report.cpu_time(r, "sklearn", "fit")
            for ref, r in zip(frozen, rows, strict=True)
            if ref["model"] != "online" and report.cpu_time(ref, "sklearn", "fit") >= 50]


def joint_on_both_clocks(rows, *, unrounded=False):
    """Stricter sensitivity check on batch cases with two separate CPU readings."""
    return {i for i, row in enumerate(rows, 1)
            if row["model"] != "online" and not gaps(row)
            and all(report.cpu_time(row, "rust", p) < report.cpu_time(row, "sklearn", p)
                    for p in ("fit", "predict"))
            and (not unrounded or quality_counts([row], None)[2] == 0)}


def ledger(screens):
    """List the same case across screens; never pool timings or count it twice."""
    names = list(screens)
    print("## Requirements missed by case\n")
    print("| Case | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    common = single = 0
    for number, group in enumerate(zip(*screens.values(), strict=True), 1):
        keys = {(r["name"], r["model"], r["tag"], r["sha256"], r["truth_sha256"]) for r in group}
        require(len(keys) == 1, "unmatched screen cases")
        missing = [gaps(r) for r in group]
        common += not any(missing)
        single += len(missing[0]) == 1 and all(m == missing[0] for m in missing)
        print("|", f"{number:02d}", report.title(group[0]), "|",
              " | ".join(", ".join(m) or "all pass" for m in missing), "|")
    print("\nAll four passed in every screen:", common)
    print("\nSame single unmet requirement in every screen:", single)
    print("\n## Counts by criterion\n")
    print("| vs scikit-learn | " + " | ".join(names) + " | In all |")
    print("|---|" + "---:|" * (len(names) + 1))

    def counts(label, groups):
        sets = list(map(set, groups))
        print("|", label, "|", " | ".join(str(len(s)) for s in sets), "|", len(set.intersection(*sets)), "|")

    for axis, label in enumerate(("Quality at least as high", "Faster fit", "Faster prediction", "Lower peak")):
        counts(label, ({i for i, r in enumerate(rows) if axes(r, "sklearn")[axis]} for rows in screens.values()))
    counts("All four", ({i for i, r in enumerate(rows) if not gaps(r)} for rows in screens.values()))
    counts("All four and lower CPU in both phases", (joint_on_both_clocks(rows) for rows in screens.values()))
    counts("Also retain unrounded quality", (joint_on_both_clocks(rows, unrounded=True)
                                            for rows in screens.values()))
    for phase in ("fit", "predict"):
        counts(f"{phase}: lower CPU", ({i for i, r in enumerate(rows) if r["model"] != "online"
                                       and report.cpu_time(r, "rust", phase) < report.cpu_time(r, "sklearn", phase)}
                                      for rows in screens.values()))
        counts(f"{phase}: slower on both clocks", (report.clock_gaps(rows, "sklearn", phase)
                                                   for rows in screens.values()))
        for factor in (10, 100):
            counts(f"{phase}: quality and ≥{factor}× on both clocks",
                   (fast_cases(rows, phase, factor) for rows in screens.values()))
    for phase, label in ((None, "worker peak"), ("fit", "fit increase"), ("predict", "query increase")):
        counts(f"Higher {label}", (report.memory_gaps(rows, "sklearn", phase) for rows in screens.values()))
    for n in (1, 10, 100):
        counts(f"Projected: quality and faster fit + {n} × prediction on both clocks",
               (report.reuse_wins(rows, "sklearn", n) for rows in screens.values()))
        for factor in (10, 100):
            counts(f"Projected: quality and ≥{factor}× for fit + {n} × prediction on both clocks",
                   (fast_cases(rows, "fit", factor, batches=n) for rows in screens.values()))
    return common, single


def dataset_counts(screens):
    """Collapse cases only after identifying which cases pass in every screen."""
    groups = {}
    for i, row in enumerate(next(iter(screens.values()))):
        groups.setdefault(row["name"], set()).add(i)
    passes = []
    for rows in screens.values():
        by_axis = [set() for _ in GOALS]
        for i, row in enumerate(rows):
            flags = axes(row, "sklearn")
            for ids, passed in zip(by_axis, (*flags, all(flags)), strict=True):
                if passed:
                    ids.add(i)
        passes.append(by_axis)

    def summarize(ids):
        return (sum(bool(cases & ids) for cases in groups.values()),
                sum(cases <= ids for cases in groups.values()))

    for name, sets in zip(GOALS, zip(*passes), strict=True):
        yield name, [summarize(ids) for ids in (*sets, set.intersection(*sets))]


def breakdown(screens):
    first = next(iter(screens.values()))
    datasets = len({r["name"] for r in first})
    print("\n## Coverage by dataset\n")
    print(f"Of {datasets} datasets, how many passed on **at least one / every** recorded case? "
          "The last column requires the same case to pass in every screen before grouping. "
          "Joint means all four criteria on one case. A dataset can include several "
          "estimators, seeds, representations or folds.\n")
    print("| Criterion | " + " | ".join(screens) + " | In all |")
    print("|---|" + "---:|" * (len(screens) + 1))
    for label, values in dataset_counts(screens):
        print("|", label, "|", " | ".join(f"{any_case} / {every_case}" for any_case, every_case in values), "|")
    print("\n## Persistent gaps by estimator\n")
    print("Counts of cases with lower primary quality, slower on both clocks, or using more "
          "memory than scikit-learn in every screen. Phase increases use each phase's own "
          "starting RSS. Each GaussianNB stream shares one CPU interval and one RSS measurement "
          "across updates and predictions.\n")
    print("| Estimator | Cases | Quality | Slower fit / prediction | Higher peak | Higher fit / query increase |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in sorted({r["estimator"] for r in first}):
        group = [[r for r in rows if r["estimator"] == name] for rows in screens.values()]
        worse = sum(all(not axes(r, "sklearn")[0] for r in case) for case in zip(*group, strict=True))

        def recurring(fn, phase):
            return len(set.intersection(*(set(fn(rows, "sklearn", phase)) for rows in group)))

        def phases(fn):
            if all(r["model"] == "online" for r in group[0]):
                return "—"
            return " / ".join(str(recurring(fn, p)) for p in ("fit", "predict"))

        print(f"| {name} | {len(group[0])} | {worse} | {phases(report.clock_gaps)} | "
              f"{recurring(report.memory_gaps, None)} | {phases(report.memory_gaps)} |")


def transitions(screens):
    """Identify every case that entered or left the set passing all four criteria."""
    wins = {name: {i for i, row in enumerate(rows, 1) if not gaps(row)} for name, rows in screens.items()}
    print("\n## Changes in joint wins\n")
    print("| Comparison | Retained | Gained (case numbers) | Lost (case numbers) |")
    print("|---|---:|---|---|")

    def cases(ids):
        return ", ".join(f"{i:02d}" for i in sorted(ids)) or "None"

    names = list(wins)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            old, new = wins[name], wins[other]
            print(f"| {name} → {other} | {len(old & new)} | {cases(new - old)} | {cases(old - new)} |")


def control_changes(before, after):
    """How often did the identical baseline change rank against scikit-learn?"""
    print("\n## Repeating the unchanged Rust control\n")
    print("Both replays used the same control build and scikit-learn version. "
          "Counts compare those two engines only. Each row covers 71 cases.\n")
    print("| Criterion | Passed both | First only | Second only | Neither |")
    print("|---|---:|---:|---:|---:|")

    def passes(rows):
        for r in rows:
            criteria = axes(r, "sklearn", candidate="baseline")
            yield (*criteria, all(criteria))

    flags = [list(passes(rows)) for rows in (before, after)]
    for i, label in enumerate(GOALS):
        a, b = ({j for j, values in enumerate(screen) if values[i]} for screen in flags)
        print(f"| {label} | {len(a & b)} | {len(a - b)} | {len(b - a)} | {len(before) - len(a | b)} |")


def stream_costs(screens):
    """Keep interleaved replay CPU separate from the elapsed call totals."""
    print("\n## Electricity streams\n")
    print("Rust / scikit-learn, median milliseconds. CPU covers the entire replay. "
          "Elapsed totals cover only the initial fit, subsequent updates and predictions. "
          "These two cases are excluded from the batch speedup counts.\n")
    print("| Screen | Features | Accuracy | Replay CPU | Update elapsed | Prediction elapsed | Worker peak MiB |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for label, rows in screens.items():
        for row in rows:
            if row["model"] != "online":
                continue
            values = [(f"{row['quality'][e]['score']:.6f}", f"{report.cpu_time(row, e, 'replay'):.2f}",
                       f"{report.timing(row, e, 'fit'):.2f}", f"{report.timing(row, e, 'predict'):.2f}",
                       f"{report.peak(row, e):.2f}") for e in ("rust", "sklearn")]
            print("|", label, "|", row["tag"], "|", " | ".join(" / ".join(v) for v in zip(*values)), "|")


def quality_counts(rows, digits):
    """Better, tied, worse in the metric's own direction before or after rounding."""
    def cost(row, engine):
        score = row["quality"][engine]["score"]
        if digits is not None:
            score = round(score, digits)
        return score if row["metric"] in report.LOWER else -score

    deltas = [cost(r, "rust") - cost(r, "sklearn") for r in rows]
    return sum(d < 0 for d in deltas), deltas.count(0), sum(d > 0 for d in deltas)


def quality_gaps(screens):
    print("\n## Persistent quality gaps\n")
    print("Cases below scikit-learn at six decimals in every screen. Shortfalls use the "
          "unrounded scores in each metric's own units. Identical Rust scores appear once; "
          "otherwise values follow screen order: " + " / ".join(screens) + ".\n")
    print("| Case | Metric | scikit-learn | Rust | Shortfall |")
    print("|---|---|---:|---:|---:|")
    for i, group in enumerate(zip(*screens.values(), strict=True), 1):
        if not all("quality" in gaps(row) for row in group):
            continue
        ref = group[0]
        target = ref["quality"]["sklearn"]["score"]
        scores = [r["quality"]["rust"]["score"] for r in group]
        if len(set(scores)) == 1:
            scores = scores[:1]
        values = " / ".join(f"{v:.9f}" for v in scores)
        losses = " / ".join(f"{abs(v - target):.6g}" for v in scores)
        print(f"| {i:02d} {report.title(ref)} | {report.metric(ref)} | {target:.9f} | {values} | {losses} |")


def repeated_speedups(screens):
    """Show which individual workloads cleared the threshold every time."""
    print("\n## Cases reaching 10× in every screen\n")
    print("Scikit-learn / Rust, CPU and elapsed ratios. Selection uses both clocks and "
          "six-decimal primary quality. The last column checks whether quality also held "
          "before rounding in every screen. Fit + N uses projected full batches. "
          "Rossmann and Taxi use high-precision scikit-learn solvers.\n")
    print("| Phase | Case | " + " | ".join(screens) + " | Unrounded quality held |")
    print("|---|---|" + "---:|" * len(screens) + "---|")
    for phase, batches in (("fit", 0), ("predict", 0), ("fit", 1), ("fit", 10), ("fit", 100)):
        label = f"fit + {batches}" if batches else phase
        keys = set.intersection(*(fast_cases(rs, phase, 10, batches=batches) for rs in screens.values()))
        for i, group in enumerate(zip(*screens.values(), strict=True), 1):
            row = group[0]
            if (row["name"], row["model"], row["tag"]) in keys:
                ratios = [" / ".join(f"{a / b:.2f}" for a, b in phase_costs(r, phase, batches)) for r in group]
                raw = "No" if quality_counts(group, None)[2] else "Yes"
                print(f"| {label} | {i:02d} {report.title(row)} | " + " | ".join(ratios) + f" | {raw} |")


def matched_speedups(screens):
    """Sensitivity to the two high-precision scikit-learn solver settings."""
    def selections(rows):
        return [r for r in rows if r["model"] != "online" and same(r["options"], r["sklearn_options"])]

    matched = [selections(rows) for rows in screens.values()]
    print("\n## Speedups with matching explicit options\n")
    print(f"Restrict the batch cases to the {len(matched[0])} with the same recorded options for both engines. "
          "This excludes the high-precision Rossmann and Taxi fits and their predictions. "
          "Internal algorithms and library defaults can still differ. Entries count cases that "
          "reached the threshold on both clocks with **six-decimal / unrounded** quality retained.\n")
    print("| Phase | Factor | " + " | ".join(screens) + " | In all |")
    print("|---|---:|" + "---:|" * (len(screens) + 1))
    for phase in ("fit", "predict"):
        for factor in (10, 100):
            rounded = [fast_cases(rows, phase, factor) for rows in matched]
            raw = [fast_cases(rows, phase, factor, unrounded=True) for rows in matched]
            cells = [f"{len(a)} / {len(b)}" for a, b in zip(rounded, raw, strict=True)]
            cells.append(f"{len(set.intersection(*rounded))} / {len(set.intersection(*raw))}")
            print(f"| {phase} | {factor}× | " + " | ".join(cells) + " |")


def repeated_costs(screens):
    """Report comparable gaps without averaging time or RSS across screens."""
    names = list(screens)
    rows = list(screens.values())
    numbers = {(r["name"], r["model"], r["tag"]): i for i, r in enumerate(rows[0], 1)}
    print("\n## Persistently slower phases\n")
    print("Excess elapsed / CPU milliseconds over scikit-learn on both clocks in every screen. "
          "Sorted by the final screen's CPU difference within each phase.\n")
    print("| Phase | Case | " + " | ".join(names) + " |")
    print("|---|---|" + "---:|" * len(names))
    for phase in ("fit", "predict"):
        groups = [report.clock_gaps(rs, "sklearn", phase) for rs in rows]
        keys = set.intersection(*map(set, groups))
        for key in sorted(keys, key=lambda k: (-groups[-1][k][1], numbers[k])):
            number = numbers[key]
            values = " | ".join(f"{g[key][0]:.6g} / {g[key][1]:.6g}" for g in groups)
            print(f"| {phase} | {number:02d} {report.title(rows[0][number - 1])} | {values} |")


def repeated_memory(screens):
    """Distinguish recurring worker peaks from increases above each phase's starting RSS."""
    cases = list(zip(*screens.values(), strict=True))

    def delta(row, phase):
        def usage(engine):
            if phase is None:
                return report.peak(row, engine)
            return report.typical_rss(row, engine, phase, "extra_mib")

        return usage("rust") - usage("sklearn")

    print("\n## Persistent memory gaps\n")
    print("Cases with higher sampled worker peak RSS in every screen. Values are Rust minus "
          "scikit-learn in MiB: **worker peak / fit increase / prediction increase**. "
          "Each phase has its own starting RSS. Positive differences mean Rust used more.\n")
    print("| Case | " + " | ".join(screens) + " |")
    print("|---|" + "---:|" * len(screens))
    for i, group in enumerate(cases, 1):
        if all(delta(row, None) > 0 for row in group):
            phases = (None,) if group[0]["model"] == "online" else (None, "fit", "predict")
            cells = [" / ".join(f"{delta(row, phase):+.2f}" for phase in phases) for row in group]
            print(f"| {i:02d} {report.title(group[0])} | " + " | ".join(cells) + " |")
    print("\nNumber of batch cases with a lower worker peak and a larger "
          "increase in the named phase in every screen:\n")
    for phase in ("fit", "predict"):
        count = sum(group[0]["model"] != "online" and all(delta(r, None) < 0 < delta(r, phase) for r in group)
                    for group in cases)
        print(f"- {phase}: {count}")


def replays(before, after):
    """Both comparisons must use the same rebuilt reference, including its extension."""
    first, rows, frozen, _, builds = comparison(before, "screen")
    second, release, _, _, current = comparison(after, "screen")
    require(builds["baseline"] == current["baseline"], "changed Rust control between replays")
    require(builds["rust"] != current["rust"] and first["candidate_revision"] != second["candidate_revision"],
            "expected distinct replay candidates")
    print("# BenchAtlas: results by case\n")
    print("[Protocol and limitations](iteration-replay.md) · [Counts](#counts-by-criterion) · "
          "[Joint wins](#changes-in-joint-wins) · [Timing conditions](#timing-conditions) · "
          "[Matched options](#speedups-with-matching-explicit-options)\n")
    print("Archived recordings: [v9](benchatlas-v9/screen.jsonl) · "
          "[Previous](parity-replay-previous.jsonl) · [Proposed](parity-replay-proposed.jsonl)\n")
    print("Each cell lists unmet requirements against scikit-learn. Quality uses the primary metric "
          "rounded to six decimals. Fit and prediction use elapsed time. Peak is sampled worker RSS. "
          "Each screen has one round; the three screens had different timing conditions.\n")
    screens = {"v9": frozen, "Previous": rows, "Proposed": release}
    result = ledger(screens)
    print("\nThe first five rows and worker peak cover 71 cases. The others cover 69 batch cases. "
          "The last column counts the same cases across all three screens. Projections use one fit.\n")
    strict = set.intersection(*(joint_on_both_clocks(rs, unrounded=True) for rs in screens.values()))
    print("Joint wins that also retained unrounded quality and used less CPU in both phases "
          "in every screen (case numbers):", ", ".join(f"{n:02d}" for n in sorted(strict)) or "None")
    print("\n## Primary score sensitivity\n")
    print("Rust better / tied / worse than scikit-learn. The six-decimal comparison determines joint wins.\n")
    print("| Screen | Six decimals | Eight decimals | Unrounded |")
    print("|---|---:|---:|---:|")
    for name, cases in screens.items():
        counts = [" / ".join(map(str, quality_counts(cases, digits))) for digits in (6, 8, None)]
        print(f"| {name} | " + " | ".join(counts) + " |")
    quality_gaps(screens)
    print()
    print("## Timing conditions\n")
    print("Fixed set of scikit-learn fits that used at least 50 ms of CPU in v9.\n")
    print("| Screen | Fits | Elapsed / CPU, median [range] | Above 2 |")
    print("|---|---:|---:|---:|")
    for name, cases in screens.items():
        ratios = clock_ratios(frozen, cases)
        print(f"| {name} | {len(ratios)} | {spread(ratios)} | {sum(r > 2 for r in ratios)} |")
    breakdown(screens)
    transitions(screens)
    control_changes(rows, release)
    stream_costs(screens)
    matched_speedups(screens)
    repeated_speedups(screens)
    repeated_costs(screens)
    repeated_memory(screens)
    return result


def check_screen(host, prior):
    require(host.keys() == prior.keys(), "unexpected screen fields")
    require(host["screen_sha256"] == V9, "wrong reference")
    require(host["baseline_revision"] == PREVIOUS, "expected the post-v9 main branch control")
    require(same(host["benchmark_version"], 10) and isinstance(host["candidate_revision"], str)
            and host["candidate_revision"] and host["candidate_revision"] != PREVIOUS,
            "unexpected screen build")
    require(host["runner_sha256"] == recorder(), "changed screen recorder")
    for field in ("seed", "threads", "rounds", "repeats", "check_ridge", "check_bytecode",
                  "profile_csr", "sklearn", "numpy", "scipy", "pandas", "pyarrow", "psutil",
                  "python", "cpu", "host", "cpu_timer", "cpu_resolution_s"):
        require(same(host[field], prior[field]), f"changed {field}")


def controls(kind, frozen):
    if kind == "screen":
        return frozen
    if kind == "cluster":
        return [r for r in frozen if r["model"] == kind]
    return [r for name in PILOTS[kind] for r in frozen if r["name"] == name and r["model"] == kind]


def comparison(path, kind, *, partial=False):
    host, rows = recording(path)
    prior, frozen = reference()
    if kind == "screen":
        check_screen(host, prior)
    else:
        check_wheels(host, prior)
    refs = controls(kind, frozen)
    require(0 < len(rows) < len(refs) if partial else len(rows) == len(refs) > 0,
            f"expected a {'partial' if partial else 'complete'} {kind} comparison")
    builds = {}
    check_builds(rows[0]["trials"][0], builds, False)
    if kind in PILOTS:
        require(builds["rust"][1] == builds["baseline"][1], "different pilot wrappers")
    rng = Random(42)
    for row, old in zip(rows, refs):
        check_case(row, old)
        for trial, order in zip(row["trials"], recorded_orders(host["rounds"], rng), strict=True):
            require(list(trial) == order, "changed seeded engine order")
        if kind == "screen":
            require(list(row["trials"][0]) == list(old["trials"][0]), "different engine order")
            require(builds["baseline"][1] == old["trials"][0]["rust"]["wrapper_sha256"],
                    "different reference Python wrapper")
    return host, rows, refs, rng, builds


def screen(path):
    _, rows, frozen, _, _ = comparison(path, "screen")
    require(len(rows) == 71 and len({r["name"] for r in rows}) == 36, "incomplete screen")
    print("36 datasets, 71 cases; candidate output hashes identical to v9:",
          sum(row["quality"]["rust"]["sha256"] == old["quality"]["rust"]["sha256"]
              for row, old in zip(rows, frozen)))
    for sparse in (False, True):
        checked = [r for r in rows if r["ridge_errors"] and bool(r["nnz"]) == sparse]
        require(len(checked) == (2 if sparse else 6), "missing Ridge controls")
        print("sparse" if sparse else "dense", "maximum Ridge error:",
              max(r["ridge_errors"]["rust"] for r in checked))
    print("reference | quality | fit | prediction | peak | all four")
    for engine in ("sklearn", "baseline"):
        flags = [axes(r, engine) for r in rows]
        print(engine, *map(sum, zip(*flags)), sum(map(all, flags)), sep=" | ")
        print("CPU wins, 69 batch workloads:", *[sum(
            report.cpu_time(r, "rust", phase) < report.cpu_time(r, engine, phase)
            for r in rows if r["model"] != "online") for phase in ("fit", "predict")])
        for phase in ("fit", "predict"):
            print(phase, "higher phase RSS increases:", sum(
                report.typical_rss(r, "rust", phase, "extra_mib") >
                report.typical_rss(r, engine, phase, "extra_mib") for r in rows if r["model"] != "online"))
    compare_screens(rows, frozen)


def validate_pairs(trials, engines, rng=None):
    require(len(trials) == 6 and all(set(t) == set(engines) for t in trials), "missing paired round")
    order = list(engines)
    for i, (a, b) in enumerate(pairwise(trials)):
        if i % 2 == 0:
            require(list(a) == list(reversed(b)), "engine order not reversed")
            if rng is not None:
                rng.shuffle(order)
                require(list(a) == order, "changed seeded engine order")


def validate_clock(values, prefix, repeats, noop=False):
    times, cached = values[prefix + "trials_ms"], values[prefix + "median_ms"]
    require(isinstance(times, list) and len(times) == repeats and type(cached) in (int, float)
            and all(type(t) in (int, float) and isfinite(t) and (t >= 0 if noop else t > 0) for t in times)
            and median(times) == cached, "invalid phase times")


def validate_phase(values, *, noop=False, repeats=3, cpu=True):
    validate_clock(values, "", repeats, noop)
    if cpu:
        validate_clock(values, "cpu_", repeats, noop)
    start, peak, extra = (values[k] for k in ("baseline_mib", "peak_mib", "extra_mib"))
    require(all(type(v) in (int, float) and isfinite(v) for v in (start, peak, extra))
            and 0 < start <= peak and peak - start == extra, "invalid phase RSS")


def paired(trials, phase, new, old):
    result, flag = [], []
    for clock in ("cpu_median_ms", "median_ms"):
        pairs = [t[old][phase][clock] / t[new][phase][clock] for t in trials]
        require(all(isfinite(r) and r > 0 for r in pairs), "invalid paired time")
        result.append(f"{median(pairs):.3f} [{min(pairs):.3f}, {max(pairs):.3f}] "
                      f"{sum(r > 1 for r in pairs)}/6")
        # With six rounds the median of the cost ratios need not equal
        # the reciprocal of the median speedup. Use the original times.
        costs = [t[new][phase][clock] / t[old][phase][clock] for t in trials]
        flag.append((median(costs) > 1.05, sum(r > 1 for r in costs) >= 5))
    slower = all(r[0] for r in flag) and any(r[1] for r in flag)
    rss = [median(t[e][phase]["peak_mib"] for t in trials) for e in (old, new)]
    increase = [median(t[e][phase]["extra_mib"] for t in trials) for e in (old, new)]
    return [*result, f"{rss[0]:.2f} / {rss[1]:.2f}", f"{increase[0]:.2f} / {increase[1]:.2f}", slower]


def spread(values):
    return f"{median(values):.6f} [{min(values):.6f}, {max(values):.6f}]"


def gap(a, b):
    changes = [x - y for x, y in zip(a, b, strict=True)]
    return f"{spread(changes)}; wins/ties/losses " + "/".join(map(str, (
        sum(v > 0 for v in changes), changes.count(0), sum(v < 0 for v in changes))))


def forest(path):
    head, *rows = records(path.read_bytes())
    kind = head["study"]
    check_study(head, "benchatlas_forest_controls.py")
    require(kind in ("isolation", "extra"), "unknown forest protocol")
    _, frozen = report.load([FROZEN])
    names = ("thyroid", "shuttle") if kind == "isolation" else ("bank", "cancer")
    refs = {(r["name"], r["tag"]): r for r in frozen if r["model"] == kind and r["name"] in names}
    for row in rows:
        ref = refs.pop((row["name"], row["tag"]), None)
        require(ref and all(same(row[k], ref[k]) for k in ("options", "sha256", "truth_sha256", "shape"))
                and same(row["controls"], {e: ref["quality"][e] for e in ("rust", "sklearn")}),
                "changed forest control")
        trials = row["trials"]
        require(all(set(t["results"]) == {"rust", "sklearn"} for t in trials), "missing forest engine")
        print(row["name"], row["tag"])
        if kind == "isolation":
            require(same([(t["seed"], t["bootstrap"]) for t in trials],
                         [(i, b) for i in range(12) for b in (True, False)]), "changed seed or policy")
            scores = {}
            for mode in (True, False):
                for e in ("rust", "sklearn"):
                    values = scores[e, mode] = [t["results"][e]["ap"] for t in trials if t["bootstrap"] == mode]
                    require(all(type(v) in (int, float) and 0 <= v <= 1 for v in values),
                            "invalid average precision")
                    for t in trials:
                        if t["bootstrap"] == mode:
                            check_digest(t["results"][e]["sha256"])
                a, b = scores["rust", mode], scores["sklearn", mode]
                print(mode, spread(a), spread(b), gap(a, b), sep=" | ")
            for e in ("rust", "sklearn"):
                print(e, "without minus with", gap(scores[e, False], scores[e, True]))
        else:
            require([t["seed"] for t in trials] == list(range(42, 62)), "changed forest seeds")
            n = row["options"]["n_estimators"]
            for e in ("rust", "sklearn"):
                builds = [t["results"][e] for t in trials]
                for b in builds:
                    require(len(b["depths"]) == len(b["leaves"]) == len(b["roots"]) == n
                            and all(0 <= d <= row["options"]["max_depth"] and 1 <= leaves <= 2 ** d
                                    for d, leaves in zip(b["depths"], b["leaves"]))
                            and all(v >= 0 for v in b["feature_counts"])
                            and all((root is None and depth == 0)
                                    or (root is not None and 0 <= root[0] < row["shape"][1] and isfinite(root[1]))
                                    for root, depth in zip(b["roots"], b["depths"]))
                            and sum(b["feature_counts"]) == sum(b["leaves"]) - n
                            and len(b["feature_counts"]) == row["shape"][1]
                            and 0 <= b["singleton_fraction"] <= 1 and 1 <= b["mean_support"] <= row["shape"][0]
                            and .5 <= b["mean_confidence"] <= 1 and 0 <= b["training_brier"] <= 1,
                            "invalid tree aggregates")
                print(e, "mean leaves per tree", spread([sum(b["leaves"]) / n for b in builds]))
                print(e, "depth cap fraction", spread([b["depths"].count(row["options"]["max_depth"]) / n
                                                       for b in builds]))
                for field in ("singleton_fraction", "mean_support", "mean_confidence", "training_brier"):
                    print(e, field, spread([b[field] for b in builds]))
                counts = [sum(v) for v in zip(*(b["feature_counts"] for b in builds))]
                print(e, "most split features", sorted(range(len(counts)), key=counts.__getitem__,
                                                       reverse=True)[:5])
    require(not refs, "missing forest controls")


def roots(path):
    data = json.loads(path.read_bytes())
    extra = path.with_name("parity-extra.jsonl").read_bytes()
    require(data["script"] == sha256(Path(__file__).with_name("benchatlas_roots.py").read_bytes()).hexdigest()
            and data["extra"] == sha256(extra).hexdigest(), "changed root study")
    for row in map(json.loads, extra.splitlines()[1:]):
        r = data[row["name"]]
        same = [(t["seed"], i, a[0]) for t in row["trials"] for i, (a, b) in enumerate(zip(
            t["results"]["rust"]["roots"], t["results"]["sklearn"]["roots"], strict=True))
                if a and b and a[0] == b[0]]
        ex = r["example"]
        require(r["trees"] == 640 and r["same_feature"] == len(same)
                and 0 <= r["same_partition"] <= len(same), "invalid root counts")
        if r["same_partition"] < len(same):
            require((ex["seed"], ex["tree"], ex["feature"]) in same
                    and 0 < ex["changes"] == abs(ex["left"][0] - ex["left"][1]) < row["shape"][0],
                    "invalid root example")
        print(row["name"], r)
    for k in ("constant_0", "constant_30"):
        for e in ("rust", "sklearn"):
            counts = data[k][e]
            require(len(counts) == 20 and all(isinstance(c, int) and 0 <= c <= 32 for c in counts),
                    "invalid synthetic tree counts")
            print(k, e, sum(counts), "/ 640", "range", min(counts), max(counts))


def time_controls(path):
    head, *rows = records(path.read_bytes())
    check_study(head, "benchatlas_time_controls.py")
    _, frozen = report.load([FROZEN])
    streams = [r for r in frozen if r["model"] == "online"]
    require([r["tag"] for r in rows] == ["raw", "history", "jan11", "jan18"], "unexpected time windows")
    for row, ref in zip(rows[:2], streams, strict=True):
        model = row["model"]
        expected = ref["quality"]["rust"]
        require(row["name"] == ref["name"] and row["inputs"] == ref["sha256"]
                and row["prediction"] == expected["sha256"] and model["accuracy"] == expected["score"]
                and row["persistence"]["accuracy"] == ref["naive"]
                and row["persistence"] == rows[0]["persistence"]
                and all(isclose(model[k] / 1000, expected[key])
                        for k, key in (("worst", "rolling_min"), ("last", "rolling_last")))
                and all(0 <= d["worst"] <= d["last"] <= 1000 and 0 <= d["worst_start"] <= ref["shape"][2] - 1000
                        for d in (model, row["persistence"])), "changed online control")
        print(row["tag"], model, "lag one", row["persistence"])
    for row, following in zip(rows[2:], (rows[3]["train"], frozen[-1]["shape"][0]), strict=True):
        require(row["name"] == "taxi" and min(row["train"], row["validation"], row["embargo"]) > 0
                and row["train"] + row["validation"] + row["embargo"] == following, "invalid embargo")
        for field in ("training", "queries", "target", "truth"):
            check_digest(row[field])
        methods = row["methods"]
        require(set(methods) == {"ridge", "zone", "cell"}, "missing Taxi control")
        zones = methods["ridge"]["zones"]
        for k, m in methods.items():
            check_digest(m["prediction"])
            scores = m["zones"]
            require(0 <= m["fallbacks"] <= row["validation"] and zones and zones.keys() == scores.keys()
                    and sum(v[0] for v in scores.values()) <= row["validation"]
                    and all(count == zones[z][0] >= 30 and isfinite(mae) and mae >= 0
                            for z, (count, mae) in scores.items())
                    and all(0 < m[f] and isfinite(m[f]) for f in ("mae", "cpu_ms", "elapsed_ms")),
                    "invalid Taxi aggregates")
            wins = sum(v[1] < zones[z][1] for z, v in scores.items())
            print(row["tag"], k, m["mae"], m["fallbacks"], wins, "/", len(zones),
                  "CPU / elapsed ms", m["cpu_ms"], m["elapsed_ms"])


def legacy_histogram_phases(path):
    """Validate the earlier binning-only format without treating it as a search profile."""
    head, *rows = records(path.read_bytes())
    prior, frozen = reference()
    require(head["cpu"] == prior["cpu"] and head["threads"] == head["warmup"] == 1
            and head["rounds"] == 6 and head["runner"] ==
            sha256(Path(__file__).with_name("benchatlas_phases.py").read_bytes()).hexdigest(),
            "unexpected legacy phase protocol")
    check_digest(head["test"])
    require([r["name"] for r in rows] == ["har", "fraud"], "incomplete legacy profile")
    controls = FROZEN.parent.parent / "histogram-prior-phases.jsonl"
    states = {r["name"]: r["state"] for r in records(controls.read_bytes())[1:]}
    for row in rows:
        ref, = [r for r in frozen if r["name"] == row["name"] and r["model"] == "hist"]
        require(row["inputs"] == ref["sha256"] and row["options"] == ref["options"]
                and row["state"] == states[row["name"]], "changed legacy profile control")
        pairs = row["bins_and_fit_ms"]
        require(len(pairs) == 6 and all(
            len(pair) == 2 and all(type(x) in (int, float) and isfinite(x) for x in pair)
            and 0 < pair[0] < pair[1] for pair in pairs), "invalid legacy phase times")
        print(row["name"], "binning (% of fit)", spread([100 * b / total for b, total in pairs]))


def phases(path):
    head, *rows = records(path.read_bytes())
    require(head["threads"] == head["warmup"] == 1 and head["runner"] ==
            sha256(Path(__file__).with_name("benchatlas_solver_phases.py").read_bytes()).hexdigest(),
            "unexpected phase protocol")
    prior, frozen = reference()
    require(head["cpu"] == prior["cpu"], "changed profile host")
    check_digest(head["test"])
    hist = head["repeats"] == 6
    names = ["har", "fraud"] if hist else ["fraud", "har", "santander", "porto", "ieee", "cover"]
    require([r["name"] for r in rows] == names, "incomplete profile")
    if hist:
        prior = FROZEN.parent.parent / "histogram-prior-phases.jsonl"
        states = {r["name"]: r["state"] for r in map(json.loads, prior.read_bytes().splitlines()[1:])}
    for row in rows:
        ref, = [r for r in frozen if r["name"] == row["name"] and r["model"] == ("hist" if hist else "linear")]
        require(row["inputs"] == ref["sha256"] and row["options"] == ref["options"], "changed profile inputs")
        if hist:
            runs = [(bins, build, score, total) for (bins, total), (build, score)
                    in zip(row["bins_and_fit_ms"], row["build_and_score_ms"], strict=True)]
            require(len(runs) == 6 and row["state"] == states[row["name"]] and all(
                min(b, h, s) > 0 and b+h+s < t and isfinite(t) for b, h, s, t in runs), "invalid tree profile")
            print(row["name"], "binning, accumulation, cut scoring (% of fit)",
                  *[spread([100 * t[i] / t[3] for t in runs]) for i in range(3)])
        else:
            runs = row["trials"]
            require(head["repeats"] == len(runs) == 3
                    and row["probabilities"] == ref["quality"]["rust"]["sha256"]
                    and all(t["steps"] == ref["trials"][0]["rust"]["iterations"] < t["calls"]
                            and t["calls"] == runs[0]["calls"] and 0 < t["objective_s"] < t["fit_s"]
                            and isfinite(t["fit_s"]) and 0 < t["response_s"] < float("inf")
                            for t in runs), "invalid logistic profile")
            print(row["name"], runs[0]["steps"], "steps,", runs[0]["calls"], "evaluations,",
                  spread([100 * t["objective_s"] / t["fit_s"] for t in runs]), "% of fit,",
                  spread([1000 * t["objective_s"] / t["calls"] for t in runs]), "ms/eval,",
                  spread([1000 * t["response_s"] for t in runs]), "ms/query")


def check_wheels(host, prior):
    for key in ("benchmark_version", "threads", "seed", "check_bytecode", "profile_csr",
                "host", "cpu", "cpu_timer", "cpu_resolution_s", "python", "sklearn", "numpy",
                "scipy", "pandas", "pyarrow", "psutil"):
        require(same(host.get(key), prior[key]), f"changed wheel comparison: {key}")
    require(host["repeats"] == 3 and host["rounds"] == 6 and not host["check_ridge"]
            and not host.get("wrappers_only") and host["runner_sha256"] == recorder()
            and host["screen_sha256"] == V9
            and host["baseline_revision"] and host["candidate_revision"]
            and host["baseline_revision"] != host["candidate_revision"], "unexpected protocol")


def wheel_comparison(path, kind):
    _, rows, _, _, builds = comparison(path, kind)
    for row in rows:
        print(report.title(row), row["shape"], report.metric(row), "Rust / sklearn",
              row["quality"]["rust"]["score"], row["quality"]["sklearn"]["score"])
        print("worker peak MiB, baseline / rust / sklearn:", *[round(median(
            max(t[e][p]["peak_mib"] for p in ("fit", "predict")) for t in row["trials"]), 2)
            for e in report.ENGINES])
        for phase in ("fit", "predict"):
            for engine in ("baseline", "sklearn"):
                print(row["name"], row["tag"], phase, engine,
                      *paired(row["trials"], phase, "rust", engine), sep=" | ")
    return builds


def short_products(path):
    return wheel_comparison(path, "cluster")


def lloyd_batches(path):
    head, *trials = records(path.read_bytes())
    check_study(head, "benchatlas_lloyd_batches.py")
    require((head["rounds"], head["repeats"], head["fits"], head["queries"]) == (6, 3, 8, 128),
            "changed Digits batch protocol")
    validate_pairs(trials, ("baseline", "rust"), Random(731))
    tags = ["seed42", "seed43", "seed44"]
    builds = {}
    for trial in trials:
        for by_seed in trial.values():
            require(list(by_seed) == tags, "changed seed order")
            for row in by_seed.values():
                require(not row["warnings"], "unexpected Digits warning")
                for phase in ("fit", "predict"):
                    validate_phase(row[phase])
    for tag in tags:
        by_tag = [{e: s[tag] for e, s in t.items()} for t in trials]
        for trial in by_tag:
            check_builds(trial, builds, False)
        for phase in ("fit", "predict"):
            print(tag, phase, *paired(by_tag, phase, "rust", "baseline"), sep=" | ")
    return builds


def prepared(path, *, partial=False):
    head, *rows = records(path.read_bytes())
    _, frozen = report.load([FROZEN])
    check_study(head, "benchatlas_prepared.py")
    require((head["rounds"], head["repeats"]) == (6, 3), "unexpected snapshot protocol")
    tasks = [n for group in SNAPSHOTS.values() for n in group]
    require(head["tasks"] == tasks and 0 < len(rows) <= len(tasks) and (len(rows) < len(tasks)) == partial
            and [r["name"] for r in rows] == tasks[:len(rows)],
            "missing snapshot cases")
    rng = Random(749)
    for row in rows:
        config = row["config"]
        for k in ("extension", "wrappers"):
            check_digest(row["build"][k])
        require(row["name"] in SNAPSHOTS.get(config["estimator"], ()), "unexpected snapshot case")
        ref, = [r for r in frozen if r["name"] == row["name"] and r["estimator"] == config["estimator"]]
        require(all(row[k] == ref[k] for k in ("sha256", "truth_sha256"))
                and row["build"] == rows[0]["build"] and config["prediction"] == ref["quality"]["rust"]["sha256"]
                and all(config[k] == ref[k] for k in ("options", "shape", "nnz"))
                and config["targets"] == ref["target_shape"]
                and config["method"] == ("predict" if ref["estimator"] == "Ridge" else "predict_proba"),
                "unexpected snapshot control")
        validate_pairs(row["trials"], ("array", "prepared"), rng)
        for trial in row["trials"]:
            for name, phases in trial.items():
                expected = {"one", "ten"} | ({"retained", "conversion"} if name == "prepared" else set())
                require(phases.keys() == expected, "missing snapshot phase")
                for values in phases.values():
                    validate_phase(values)
        for phase in ("one", "ten"):
            print(row["name"], phase, *paired(row["trials"], phase, "prepared", "array"), sep=" | ")
        print("worker peak MiB, one and ten only, array / prepared:", *[round(median(
            max(t[e][p]["peak_mib"] for p in ("one", "ten")) for t in row["trials"]), 2)
            for e in ("array", "prepared")])
        for field in ("cpu_median_ms", "median_ms", "baseline_mib", "peak_mib", "extra_mib"):
            print("conversion / retained", field, *[round(median(t["prepared"][p][field]
                                                                 for t in row["trials"]), 4)
                                                    for p in ("conversion", "retained")])
        _, width, queries = config["shape"]
        values = (queries + 1 + 2 * config["nnz"][1]) if config["nnz"] else queries * width
        print("owned payload MiB on 64-bit:", round(8 * values / 2**20, 3))
    return rng, rows[0]["build"]


def cost_cases(kind, frozen):
    if kind == "labels":
        return [r for name in ("cifar", "fashion", "arxiv", "esc") for r in frozen
                if r["name"] == name and r["model"] == "ridge_class"]
    names = {"ridge": ("bike", "ames", "movies"), "trees": ("bike", "housing", "bank", "mol"),
             "text": ("news", "imdb")}
    require(kind in names, "unknown component study")
    estimators = dict(ridge="Ridge", trees="ExtraTrees", text="MultinomialNB")
    return [r for name in names[kind] for r in frozen if r["name"] == name
            and r["estimator"].startswith(estimators[kind])]


def cost_checks(kind, ref, checks):
    n, p, queries = ref["shape"]
    if kind == "ridge":
        require(0 <= checks["output_error"] <= (1e-5 if ref["nnz"] else 1e-8)
                and all(0 <= checks[k] < float("inf") for k in ("slope_residual", "intercept_residual")),
                "invalid independent Ridge comparison")
        if ref["nnz"]:
            require(0 <= checks["reference_residual"] <= 1e-7 and 0 < checks["reference_steps"] <= 4000
                    and p <= checks["gram_nnz"] <= p * p, "invalid sparse solve")
            return {"train_input", "owned_solve", "query_input", "owned_response"}
        require(checks["reference_rank"] == p, "invalid augmented solve")
        return {"products", "factor_solve", "query_input", "owned_response"}
    if kind == "trees":
        check_digest(checks["training_partitions"])
        leaves, depths = checks["leaves"], checks["depths"]
        require(len(leaves) == len(depths) == ref["options"]["n_estimators"]
                and checks["nodes"] == 2 * sum(leaves) - len(leaves)
                and all(0 <= d <= ref["options"]["max_depth"] and 1 <= size <= min(n, 2**d)
                        for d, size in zip(depths, leaves)), "invalid topology")
        return {"column_copy"}
    classes = dict(fashion=10, cifar=10, arxiv=40, esc=50, news=20, imdb=2)
    require(checks["classes"] == classes[ref["name"]], "wrong class count")
    if kind == "labels":
        check_digest(checks["margins"])
        require(checks["block_errors"].keys() == {"512", "2048"}
                and all(0 <= v <= 1e-7 for v in checks["block_errors"].values()), "invalid margins")
        return {"query_input", "owned_margins", "first_maximum", "owned_response", "block_512", "block_2048"}
    check_digest(checks["counts"])
    require(0 <= checks["empty_rows"] <= queries, "invalid sparse rows")
    return {"train_input", "owned_fit", "query_input", "owned_response", "reference_scores", "reference_softmax"}


def binding_costs(path):
    head, *rows = records(path.read_bytes())
    check_study(head, "benchatlas_binding_costs.py")
    _, frozen = report.load([FROZEN])
    require(head["repeats"] == 3, "changed component settings")
    kind = head["study"]
    refs = cost_cases(kind, frozen)
    require(len(rows) == len(refs) > 0, "missing component cases")
    for row, ref in zip(rows, refs, strict=True):
        config = row["config"]
        for field in ("extension", "wrappers"):
            check_digest(row[field])
            require(row[field] == rows[0][field], "mixed component builds")
        probability = ref["estimator"] in ("ExtraTreesClassifier", "MultinomialNB")
        require(all(ref[k] == row[k] for k in ("name", "model", "tag"))
                and all(config[k] == ref[k] for k in ("estimator", "shape", "options", "nnz"))
                and config["targets"] == ref["target_shape"] and config["study"] == kind
                and config["method"] == ("predict_proba" if probability else "predict")
                and row["inputs"] == ref["sha256"] and row["truth"] == ref["truth_sha256"]
                and config["prediction"] == ref["quality"]["rust"]["sha256"], "changed component inputs")
        checks = row["checks"]
        extra = cost_checks(kind, ref, checks)
        phases = row["phases"]
        expected = {"noop", "fit", "predict"} | {f"{k}_{d}" for d in (8, 2, 1) for k in ("noop", "copy")}
        n = ref["shape"][2]
        cols = (checks.get("classes", 2) if probability else 1)
        require(row["output_bytes"] == n * cols * 8 and phases.keys() == extra | expected,
                "changed component stages or output size")
        print(report.title(ref), ref["shape"], "quality", ref["quality"]["rust"]["score"], checks)
        print("phase | CPU ms | elapsed ms | initial, peak, increase (MiB)")
        for name, values in phases.items():
            validate_phase(values, noop=name.startswith("noop"))
            print(name, *(round(values[k], 5) for k in ("cpu_median_ms", "median_ms", "baseline_mib",
                                                       "peak_mib", "extra_mib")), sep=" | ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    studies = dict(screen=screen, cluster=short_products, batches=lloyd_batches, prepared=prepared, forest=forest,
                   phases=phases, legacy_hist_phases=legacy_histogram_phases,
                   roots=roots, time=time_controls, costs=binding_costs,
                   hist=lambda path: wheel_comparison(path, "hist"),
                   linear=lambda path: wheel_comparison(path, "linear"))
    parser.add_argument("study", choices=(*studies, "replays"))
    parser.add_argument("path", type=Path)
    parser.add_argument("after", type=Path, nargs="?", help="second complete recording for replays")
    args = parser.parse_args()
    if (args.study == "replays") != bool(args.after):
        parser.error("only replays takes two recordings, before and after")
    if args.after:
        replays(args.path, args.after)
    else:
        studies[args.study](args.path)
