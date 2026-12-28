"""Offline checks for a source-pinned stratified paired-rate sanity profile."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


SOURCES = (
    ".cargo/config.toml",
    "Cargo.toml",
    "Cargo.lock",
    "src/lib.rs",
    "src/mt19937.rs",
    "src/metrics.rs",
    "src/metrics/paired_rate_bootstrap.rs",
    "tests/paired_stratified_rate_bootstrap.rs",
    "examples/paired_stratified_rate_profile.rs",
    "examples/paired_stratified_rate_probe.rs",
    "benchmarks/check_paired_stratified_rates.py",
    "benchmarks/record_paired_stratified_rate_profile.py",
    "benchmarks/verify_paired_stratified_rate_profile.py",
    "tests/test_paired_stratified_rate_profile.py",
)
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
SAMPLE_KEYS = {"cpu_ns", "wall_ns", "peak_above_baseline_bytes", "retained_above_baseline_bytes"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def summarize(samples):
    return {
        "cpu_median_ns": statistics.median(sample["cpu_ns"] for sample in samples),
        "wall_median_ns": statistics.median(sample["wall_ns"] for sample in samples),
        "peak_max_bytes": max(sample["peak_above_baseline_bytes"] for sample in samples),
        "retained_max_bytes": max(sample["retained_above_baseline_bytes"] for sample in samples),
    }


def validate(raw, manifest, root):
    record = json.loads(raw)
    require(isinstance(record, dict) and set(record) == {
        "schema", "case", "groups", "strata", "draws", "seed", "calls",
        "observed", "outcomes", "preprocessing", "sampling",
    }, "invalid recording fields")
    for key, expected in {
        "schema": 1, "case": "invented-paired-stratified-rates", "groups": 10_000,
        "strata": 10, "draws": 2_000, "seed": 811, "calls": 6,
    }.items():
        require(type(record[key]) is type(expected) and record[key] == expected, f"invalid {key}")
    value = record["observed"]
    require(type(value) in (float, int) and math.isfinite(value) and -1 <= value <= 1,
            "invalid observed rate difference")
    outcomes = record["outcomes"]
    require(isinstance(outcomes, dict) and set(outcomes) == {
        "valid", "undefined", "wins", "ties", "losses",
    } and all(type(v) is int and v >= 0 for v in outcomes.values()), "invalid outcomes")
    require(outcomes["valid"] + outcomes["undefined"] == record["draws"]
            and outcomes["wins"] + outcomes["ties"] + outcomes["losses"] == outcomes["valid"],
            "inconsistent outcome counts")
    for phase in ("preprocessing", "sampling"):
        samples = record[phase]
        require(isinstance(samples, list) and len(samples) == 6, f"invalid {phase} samples")
        for sample in samples:
            require(isinstance(sample, dict) and set(sample) == SAMPLE_KEYS, "invalid sample fields")
            require(all(type(v) is int and v >= 0 for v in sample.values()), "invalid sample value")
            require(sample["cpu_ns"] > 0 and sample["wall_ns"] > 0, "invalid sample clock")
            require(sample["peak_above_baseline_bytes"] >= sample["retained_above_baseline_bytes"],
                    "peak smaller than retained")

    require(isinstance(manifest, dict) and set(manifest) == {
        "schema", "source_revision", "recording_sha256", "source_sha256", "summary", "environment",
    }, "invalid manifest fields")
    require(type(manifest["schema"]) is int and manifest["schema"] == 1, "invalid manifest schema")
    require(isinstance(manifest["source_revision"], str)
            and re.fullmatch(r"[0-9a-f]{40}", manifest["source_revision"]), "invalid source revision")
    require(manifest["recording_sha256"] == digest(raw), "recording hash mismatch")
    sources = manifest["source_sha256"]
    require(isinstance(sources, dict) and set(sources) == set(SOURCES), "unexpected source set")
    for name in SOURCES:
        require(sources[name] == digest((root / name).read_bytes()), f"source hash mismatch: {name}")

    environment = manifest["environment"]
    require(isinstance(environment, dict) and set(environment) == {
        "build", "rustc", "cargo", "target", "cpu_model", "thread_limits", "sampling",
        "load_average_before", "load_average_after", "recorded_utc",
    }, "invalid environment fields")
    require(environment["build"] == "release/default", "invalid build")
    require(environment["sampling"] == "six in-process calls after warm-up", "invalid sampling")
    require(all(isinstance(environment[key], str) and environment[key]
                for key in ("rustc", "cargo", "target", "cpu_model")), "invalid environment value")
    require(isinstance(environment["recorded_utc"], str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", environment["recorded_utc"]),
            "invalid recording time")
    try:
        datetime.strptime(environment["recorded_utc"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as error:
        raise ValueError("invalid recording time") from error
    require(environment["thread_limits"] == {key: "1" for key in THREADS}, "invalid thread limits")
    for key in ("load_average_before", "load_average_after"):
        values = environment[key]
        require(isinstance(values, list) and len(values) == 3
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values),
                "invalid load average")
    expected = {phase: summarize(record[phase]) for phase in ("preprocessing", "sampling")}
    require(manifest["summary"] == expected, "summary mismatch")
    return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    result = validate(args.recording.read_bytes(), json.loads(args.manifest.read_text()), root)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
