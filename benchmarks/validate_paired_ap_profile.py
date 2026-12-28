"""Validate and summarize a complete paired-AP JSONL recording."""
import json
import math
from pathlib import Path
import statistics
import sys


def median(values):
    return statistics.median(values)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_paired_ap_profile.py recording.jsonl")
    text = sys.stdin.read() if sys.argv[1] == "-" else Path(sys.argv[1]).read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows
    header = rows[0]
    assert header == {
        "schema": "paired-ap-profile-v1",
        "rows": 512,
        "groups": 32,
        "attempts_per_call": 4_000,
        "rounds": 6,
        "calls": 3,
        "seed": 802,
        "pilot": False,
    }
    expected = []
    for case in ("few", "many"):
        expected.append((case, "quality", None, None, None))
        for round_number in range(6):
            order = ("cached", "scalar") if round_number % 2 == 0 else ("scalar", "cached")
            for stage in ("setup", "draws"):
                for mode in order:
                    for call in range(3):
                        expected.append((case, stage, round_number, mode, call))
    actual = [(r.get("case"), r.get("stage"), r.get("round"), r.get("mode"), r.get("call"))
              for r in rows[1:]]
    assert actual == expected, "missing, duplicate or out-of-order samples"
    summary = {}
    for case in ("few", "many"):
        quality, = [r for r in rows if r.get("case") == case and r.get("stage") == "quality"]
        assert quality["verified_draws"] == 4_000
        assert quality["thresholds"] == (16 if case == "few" else 512)
        assert math.isfinite(quality["max_absolute_error"]) and 0 <= quality["max_absolute_error"] < 1e-11
        case_summary = {"max_absolute_error": quality["max_absolute_error"]}
        for stage in ("setup", "draws"):
            records = [r for r in rows if r.get("case") == case and r.get("stage") == stage]
            for record in records:
                for key in ("cpu_ns", "wall_ns", "peak_above_baseline_bytes",
                            "retained_above_baseline_bytes"):
                    assert isinstance(record[key], int) and not isinstance(record[key], bool)
                    assert record[key] >= 0
                if stage == "draws":
                    assert record["cpu_ns"] > 0 and record["wall_ns"] > 0
            by_round = {}
            for round_number in range(6):
                for mode in ("cached", "scalar"):
                    group = [r for r in records if r["round"] == round_number and r["mode"] == mode]
                    assert len(group) == 3
                    by_round[round_number, mode] = {
                        "cpu_ns": median(r["cpu_ns"] for r in group),
                        "wall_ns": median(r["wall_ns"] for r in group),
                    }
            stage_summary = {}
            for mode in ("cached", "scalar"):
                group = [r for r in records if r["mode"] == mode]
                stage_summary[mode] = {
                    "cpu_ms": median(by_round[i, mode]["cpu_ns"] for i in range(6)) / 1e6,
                    "wall_ms": median(by_round[i, mode]["wall_ns"] for i in range(6)) / 1e6,
                    "peak_bytes": median(r["peak_above_baseline_bytes"] for r in group),
                    "retained_bytes": median(r["retained_above_baseline_bytes"] for r in group),
                }
            if all(by_round[i, "scalar"]["cpu_ns"] > 0 and by_round[i, "scalar"]["wall_ns"] > 0
                   for i in range(6)):
                cpu = [by_round[i, "cached"]["cpu_ns"] / by_round[i, "scalar"]["cpu_ns"] - 1
                       for i in range(6)]
                wall = [by_round[i, "cached"]["wall_ns"] / by_round[i, "scalar"]["wall_ns"] - 1
                        for i in range(6)]
                slower = sum(c > 0 or w > 0 for c, w in zip(cpu, wall))
                stage_summary["paired_cpu_change_percent"] = median(cpu) * 100
                stage_summary["paired_wall_change_percent"] = median(wall) * 100
                stage_summary["slower_rounds_either_clock"] = slower
                stage_summary["regression_flag"] = median(cpu) > .05 and median(wall) > .05 and slower >= 5
            else:
                stage_summary["regression_flag"] = None
            case_summary[stage] = stage_summary
        summary[case] = case_summary
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
