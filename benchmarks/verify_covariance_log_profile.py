"""Offline integrity and summary checks for the covariance-log sanity recording."""
import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

SOURCES = (
    "Cargo.toml",
    "Cargo.lock",
    "src/lib.rs",
    "src/covariance.rs",
    "src/covariance/log_coordinates.rs",
    "tests/covariance_log.rs",
    "examples/covariance_log_folds.rs",
    "examples/covariance_log_probe.rs",
    "examples/covariance_log_profile.rs",
    "benchmarks/check_covariance_log.py",
    "benchmarks/record_covariance_log_profile.py",
    "benchmarks/verify_covariance_log_profile.py",
    "tests/test_covariance_log_profile.py",
)
SAMPLE_KEYS = {"cpu_ns", "wall_ns", "peak_above_baseline_bytes", "retained_above_baseline_bytes"}
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def summary(samples):
    return {
        "cpu_median_ns": statistics.median(s["cpu_ns"] for s in samples),
        "wall_median_ns": statistics.median(s["wall_ns"] for s in samples),
        "peak_max_bytes": max(s["peak_above_baseline_bytes"] for s in samples),
        "retained_max_bytes": max(s["retained_above_baseline_bytes"] for s in samples),
    }


def validate(recording_bytes, manifest, root):
    record = json.loads(recording_bytes)
    require(isinstance(record, dict), "recording must be an object")
    require(set(record) == {
        "schema", "case", "sensors", "calibration_matrices", "query_matrices", "calls",
        "workspace_matrix_bytes", "output_element_bytes", "fit", "transform_reused_workspace",
    }, "unexpected recording fields")
    for key, expected in {
        "schema": 1, "case": "invented-covariance-log", "sensors": 5,
        "calibration_matrices": 50, "query_matrices": 40, "calls": 6,
        "workspace_matrix_bytes": 600, "output_element_bytes": 4800,
    }.items():
        require(record[key] == expected and type(record[key]) is type(expected), f"invalid {key}")
    for name in ("fit", "transform_reused_workspace"):
        samples = record[name]
        require(isinstance(samples, list) and len(samples) == 6, f"invalid {name} samples")
        for sample in samples:
            require(isinstance(sample, dict) and set(sample) == SAMPLE_KEYS, "invalid sample fields")
            require(all(type(v) is int and v >= 0 for v in sample.values()), "invalid sample value")
            require(sample["cpu_ns"] > 0 and sample["wall_ns"] > 0, "invalid sample clock")
            require(sample["peak_above_baseline_bytes"] >= sample["retained_above_baseline_bytes"],
                    "peak smaller than retained")
            if name == "transform_reused_workspace":
                require(sample["retained_above_baseline_bytes"] >= record["output_element_bytes"],
                        "returned features absent from retained allocation")
    require(isinstance(manifest, dict), "manifest must be an object")
    require(set(manifest) == {
        "schema", "base_revision", "recording_sha256", "source_sha256", "summary", "environment",
    },
            "unexpected manifest fields")
    require(type(manifest["schema"]) is int and manifest["schema"] == 1, "invalid manifest schema")
    require(isinstance(manifest["base_revision"], str)
            and re.fullmatch(r"[0-9a-f]{40}", manifest["base_revision"]), "invalid base revision")
    require(manifest["recording_sha256"] == digest(recording_bytes), "recording hash mismatch")
    environment = manifest["environment"]
    require(isinstance(environment, dict) and set(environment) == {
        "build", "rustc", "cargo", "target", "cpu_model", "numpy", "thread_limits", "sampling",
        "load_average_before", "load_average_after", "recorded_utc",
    }, "invalid environment fields")
    require(environment["build"] == "release/default", "invalid build")
    require(environment["sampling"] == "six in-process calls after warm-up", "invalid sampling")
    require(all(isinstance(environment[key], str) and environment[key]
                for key in ("rustc", "cargo", "target", "cpu_model", "numpy")),
            "invalid environment value")
    require(isinstance(environment["recorded_utc"], str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", environment["recorded_utc"]),
            "invalid recording time")
    require(environment["thread_limits"] == {key: "1" for key in THREADS}, "invalid thread limits")
    for key in ("load_average_before", "load_average_after"):
        values = environment[key]
        require(isinstance(values, list) and len(values) == 3
                and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in values),
                "invalid load average")
    sources = manifest["source_sha256"]
    require(isinstance(sources, dict) and set(sources) == set(SOURCES), "unexpected source set")
    for name in SOURCES:
        require(sources[name] == digest((root / name).read_bytes()), f"source hash mismatch: {name}")
    expected = {name: summary(record[name]) for name in ("fit", "transform_reused_workspace")}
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
