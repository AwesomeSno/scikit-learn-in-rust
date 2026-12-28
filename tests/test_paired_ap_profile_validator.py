"""The profile reader rejects incomplete evidence and applies the agreed flag."""
import json
from pathlib import Path
import subprocess
import sys


VALIDATOR = Path(__file__).resolve().parents[1] / "benchmarks" / "validate_paired_ap_profile.py"


def recording():
    rows = [{
        "schema": "paired-ap-profile-v1", "rows": 512, "groups": 32,
        "attempts_per_call": 4000, "rounds": 6, "calls": 3, "seed": 802, "pilot": False,
    }]
    for case in ("few", "many"):
        rows.append({"case": case, "stage": "quality", "verified_draws": 4000,
                     "thresholds": 16 if case == "few" else 512, "max_absolute_error": 1e-15})
        for round_number in range(6):
            order = ("cached", "scalar") if round_number % 2 == 0 else ("scalar", "cached")
            for stage in ("setup", "draws"):
                for mode in order:
                    for call in range(3):
                        rows.append({
                            "case": case, "stage": stage, "round": round_number,
                            "mode": mode, "call": call,
                            "cpu_ns": 500 if mode == "cached" else 1000,
                            "wall_ns": 500 if mode == "cached" else 1000,
                            "peak_above_baseline_bytes": 10,
                            "retained_above_baseline_bytes": 0,
                        })
    return rows


def validate(rows):
    payload = "".join(json.dumps(row) + "\n" for row in rows)
    return subprocess.run([sys.executable, "-B", str(VALIDATOR), "-"], input=payload,
                          text=True, capture_output=True, timeout=20)


def test_complete_recording_and_negative_controls():
    rows = recording()
    good = validate(rows)
    assert good.returncode == 0, good.stderr
    summary = json.loads(good.stdout)
    assert not summary["few"]["draws"]["regression_flag"]
    assert validate(rows[:-1]).returncode != 0
    rows[2], rows[3] = rows[3], rows[2]
    assert validate(rows).returncode != 0
    rows[2], rows[3] = rows[3], rows[2]
    rows[1]["max_absolute_error"] = 1e-3
    assert validate(rows).returncode != 0


def test_regression_requires_both_clocks_and_five_slower_rounds():
    rows = recording()
    for row in rows:
        if row.get("stage") == "draws" and row.get("mode") == "cached":
            row["cpu_ns"], row["wall_ns"] = 1060, 1060
    summary = json.loads(validate(rows).stdout)
    assert summary["few"]["draws"]["regression_flag"]
    for row in rows:
        if (row.get("stage") == "draws" and row.get("mode") == "cached"
                and row["round"] in (4, 5)):
            row["cpu_ns"], row["wall_ns"] = 1000, 1000
    summary = json.loads(validate(rows).stdout)
    assert not summary["few"]["draws"]["regression_flag"]
    for row in rows:
        if row.get("stage") == "draws" and row.get("mode") == "cached":
            row["cpu_ns"], row["wall_ns"] = 1060, 980
    summary = json.loads(validate(rows).stdout)
    assert not summary["few"]["draws"]["regression_flag"]
