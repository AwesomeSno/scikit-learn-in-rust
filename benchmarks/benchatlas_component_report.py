"""Check the paired identities of the Python and native profiles without any datasets."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from benchatlas_parity_report import (
    FROZEN, V9, check_digest, cost_checks, reference, require, validate_phase,
)
from benchatlas_resume import records, same


DATA = FROZEN.parent.parent
PHASES = {
    "linear": {"train_input", "labels", "query_wrapper"},
    "extra": {"column_copy"},
    "nb": {"owned_fit", "owned_predict", "duplicate_canonical",
           *(f"{part}_{phase}" for part in ("train", "query")
             for phase in ("canonical", "indices", "transfer"))},
}


def clock(pair):
    require(isinstance(pair, list) and len(pair) == 2
            and all(type(t) is int and t > 0 for t in pair), "invalid native clock")


def enclosed(parts, outer):
    require(all(sum(p[i] for p in parts) <= outer[i] for i in (0, 1)), "inconsistent nested times")


def optimizer(t, steps):
    calls, searches = t["calls"], t["searches"]
    require(isinstance(calls, list) and calls and isinstance(searches, list)
            and same(t["steps"], steps) and len(searches) in (steps, steps + 1),
            "wrong step count")
    for pair in calls:
        clock(pair)
    # The initial evaluation precedes the first line search. A stalled
    # final search may reject every trial, including the last one.
    start, rejected = 1, []
    for i, (end, accepted, duration) in enumerate(searches):
        clock(duration)
        require(accepted is (i < steps) and type(end) is int and start + int(accepted) <= end <= len(calls)
                and end - start <= 50, "invalid search boundary")
        enclosed(calls[start:end], duration)
        rejected.extend(calls[start:end - int(accepted)])
        start = end
    require(start == len(calls), "unassigned evaluations")
    enclosed([calls[0], *(s[2] for s in searches)], t["fit"])
    return rejected


def forest(t, checks):
    clock(t["layout"])
    require(all(same(t[k], checks[k]) for k in ("leaves", "depths", "nodes")),
            "changed per-tree sizes")
    require(all(type(t[k]) is int and t[k] > 0 for k in (
        "growths", "scans", "candidates", "range_rows", "threshold_rows", "storage_ns",
        "growth_ns", "stats_ns", "search_ns")), "invalid tree counter")
    require(32 <= t["growths"] <= t["nodes"] and t["scans"] >= t["candidates"] >= (t["nodes"] - 32) // 2
            and t["range_rows"] >= t["threshold_rows"] >= 2 * t["candidates"]
            and t["range_rows"] >= 2 * t["scans"], "inconsistent split scans")
    require(t["growth_ns"] <= t["storage_ns"]
            and t["stats_ns"] + t["storage_ns"] + t["search_ns"] <= t["fit"][1],
            "inconsistent storage or search times")


def check_case(study, ref, public, native):
    expected = dict(name=ref["name"], tag=ref["tag"], inputs=ref["sha256"],
                    truth=ref["truth_sha256"], prediction=ref["quality"]["rust"]["sha256"])
    require(all(row[k] == v for k, v in expected.items() for row in (public, native)),
            "changed split or prediction")
    phases, checks = public["phases"], public["checks"]
    require(phases.keys() == PHASES[study] | {"noop", "fit", "predict"}, "missing public phase")
    for name, values in phases.items():
        # The large-index branch forwards existing arrays and can take less
        # than one process-clock tick. Preserve zeroes on that control.
        passthrough = study == "nb" and ref["name"] == "imdb" and name.endswith("_indices")
        validate_phase(values, noop=name == "noop" or passthrough)
    peak = public["peak_mib"]
    require(type(peak) in (int, float) and isfinite(peak)
            and peak >= max(v["peak_mib"] for v in phases.values()), "invalid worker peak")
    if study == "linear":
        steps = ref["trials"][0]["rust"]["iterations"]
        classes = {"cover": 7, "har": 6}.get(ref["name"], 2)
        require(same(checks, dict(steps=steps, classes=classes)),
                "changed steps or class count")
    elif study == "extra":
        require(all(type(v) is int for v in [checks["nodes"], *checks["leaves"], *checks["depths"]]),
                "invalid tree sizes")
        cost_checks("trees", ref, checks)
        require(native["training_partitions"] == checks["training_partitions"], "changed leaf assignments")
    else:
        check_digest(native["counts"])
        empty, entries = {"news": (224, 106026), "imdb": (0, 138488)}[ref["name"]]
        require(same(checks, dict(counts=native["counts"], empty_queries=empty,
                                  duplicate_entries=entries)), "changed text controls")
    trials = native["trials"]
    require(isinstance(trials, list) and len(trials) == 3, "incomplete native trials")
    for t in trials:
        clock(t["fit"])
        clock(t["predict"])
        if study == "linear":
            optimizer(t, steps)
            require([s[:2] for s in t["searches"]] == [s[:2] for s in trials[0]["searches"]],
                    "changed search sequence")
        elif study == "extra":
            forest(t, checks)
            require(all(t[k] == trials[0][k] for k in ("growths", "scans", "candidates",
                                                       "range_rows", "threshold_rows")), "changed split counts")
        else:
            for k in ("train_check", "counts", "tables", "query_check", "accumulate", "normalize"):
                clock(t[k])
            enclosed([t["train_check"], t["counts"], t["tables"]], t["fit"])


def load(root):
    host, rows = reference()
    builds = set()
    profiles = {}
    for study in PHASES:
        public, *wheel = records((root / f"parity-components-{study}.jsonl").read_bytes())
        native, *traces = records((root / f"parity-native-{study}.jsonl").read_bytes())
        for head, script in ((public, "benchatlas_components.py"), (native, "benchatlas_native.py")):
            require(all(head[k] == host[k] for k in ("cpu", "python", "numpy", "scipy", "psutil"))
                    and head["study"] == study and head["screen"] == V9
                    and same([head[k] for k in ("threads", "warmup", "repeats")], [1, 1, 3])
                    and head["script"] == sha256(Path(__file__).with_name(script).read_bytes()).hexdigest(),
                    "changed component protocol")
        require(native["inputs"] == public["script"] and native["clocks"] == ["process_cpu_ns", "elapsed_ns"],
                "changed native controls")
        refs = [r for r in rows if r["model"] == study and r["estimator"] != "Ridge"]
        require(len(wheel) == len(traces) == len(refs), "incomplete study")
        profiles[study] = list(zip(refs, wheel, traces, strict=True))
        for ref, p, n in profiles[study]:
            for digest in (p["extension"], p["wrappers"], native["test"]):
                check_digest(digest)
            builds.add((p["extension"], p["wrappers"], native["test"]))
            check_case(study, ref, p, n)
    require(len(builds) == 1, "mixed builds")
    return profiles


def report(profiles):
    for study, cases in profiles.items():
        print(study, "· public ms: CPU / elapsed; sampled peak (+increase) MiB")
        for ref, p, n in cases:
            print(ref["name"], ref["tag"], ref["shape"], ref["metric"], ref["quality"]["rust"]["score"],
                  "· worker peak MiB", p["peak_mib"])
            for key, v in p["phases"].items():
                print(f"  {key}: {span(v['cpu_trials_ms'])} / {span(v['trials_ms'])}; "
                      f"{v['peak_mib']:.3f} (+{v['extra_mib']:.3f})")
            trials = n["trials"]
            t = trials[0]
            print("  native ms: median [range] across three trials")
            for key in t:
                if key in ("depths", "leaves", "calls", "searches"):
                    continue
                if isinstance(t[key], list):
                    show(key, [v[key] for v in trials])
                elif key.endswith("_ns"):
                    show(key[:-3] + " elapsed", [[v[key]] for v in trials])
                else:
                    print(f"  {key}: {t[key]}")
            if study == "linear":
                print("  evaluations per fit:", len(t["calls"]), "rejected:", len(t["calls"]) - t["steps"] - 1)
                for key, parts in (
                    ("objective", [v["calls"] for v in trials]),
                    ("rejected", [optimizer(v, t["steps"]) for v in trials]),
                    ("search including objectives", [[s[2] for s in v["searches"]] for v in trials]),
                ):
                    show(key, [[sum(pair[i] for pair in part) for i in (0, 1)] for part in parts])
                show("mean cost per evaluation", [[sum(c[i] for c in v["calls"]) / len(v["calls"])
                                                  for i in (0, 1)] for v in trials])


def span(times):
    return f"{median(times):.4f} [{min(times):.4f}, {max(times):.4f}]"


def show(key, pairs):
    print(f"  {key}:", " / ".join(span([v / 1e6 for v in series]) for series in zip(*pairs, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DATA)
    report(load(parser.parse_args().directory))
