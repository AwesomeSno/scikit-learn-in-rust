"""The covariance profile manifest rejects damaged and inconsistent evidence."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "verify_covariance_log_profile.py"
SPEC = importlib.util.spec_from_file_location("covariance_log_profile_validator", SCRIPT)
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)
RECORDER_SPEC = importlib.util.spec_from_file_location(
    "covariance_log_profile_recorder", SCRIPT.parent / "record_covariance_log_profile.py"
)
RECORDER = importlib.util.module_from_spec(RECORDER_SPEC)
RECORDER_SPEC.loader.exec_module(RECORDER)


def evidence(root):
    for name in VALIDATOR.SOURCES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source: " + name)
    fit = [
        {"cpu_ns": 100 + i, "wall_ns": 200 + i,
         "peak_above_baseline_bytes": 2000, "retained_above_baseline_bytes": 400}
        for i in range(6)
    ]
    transform = [
        {"cpu_ns": 300 + i, "wall_ns": 400 + i,
         "peak_above_baseline_bytes": 6000, "retained_above_baseline_bytes": 4800}
        for i in range(6)
    ]
    record = {
        "schema": 1, "case": "invented-covariance-log", "sensors": 5,
        "calibration_matrices": 50, "query_matrices": 40, "calls": 6,
        "workspace_matrix_bytes": 600, "output_element_bytes": 4800,
        "fit": fit, "transform_reused_workspace": transform,
    }
    raw = json.dumps(record, sort_keys=True).encode()
    manifest = {
        "schema": 1, "base_revision": "a" * 40,
        "recording_sha256": VALIDATOR.digest(raw),
        "source_sha256": {name: VALIDATOR.digest((root / name).read_bytes())
                          for name in VALIDATOR.SOURCES},
        "summary": {name: VALIDATOR.summary(record[name])
                    for name in ("fit", "transform_reused_workspace")},
        "environment": {
            "build": "release/default", "rustc": "test compiler", "cargo": "test cargo", "target": "test target",
            "cpu_model": "test cpu", "numpy": "test numpy",
            "thread_limits": {name: "1" for name in VALIDATOR.THREADS},
            "sampling": "six in-process calls after warm-up",
            "load_average_before": [1., 2., 3.], "load_average_after": [1., 2., 3.],
            "recorded_utc": "2026-01-01T00:00:00Z",
        },
    }
    return record, raw, manifest


def test_valid_recording_and_summary(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    result = VALIDATOR.validate(raw, manifest, tmp_path)
    assert result["fit"]["cpu_median_ns"] == 102.5
    assert result["transform_reused_workspace"]["peak_max_bytes"] == 6000


def test_hash_source_and_summary_corruption(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    with pytest.raises(ValueError, match="recording hash"):
        VALIDATOR.validate(raw + b" ", manifest, tmp_path)
    bad = copy.deepcopy(manifest)
    bad["summary"]["fit"]["cpu_median_ns"] += 1
    with pytest.raises(ValueError, match="summary"):
        VALIDATOR.validate(raw, bad, tmp_path)
    (tmp_path / VALIDATOR.SOURCES[0]).write_text("modified")
    with pytest.raises(ValueError, match="source hash"):
        VALIDATOR.validate(raw, manifest, tmp_path)


@pytest.mark.parametrize("mutation", [
    lambda r: r["fit"].pop(),
    lambda r: r["transform_reused_workspace"][0].update(cpu_ns=True),
    lambda r: r["fit"][0].update(peak_above_baseline_bytes=1),
    lambda r: r["transform_reused_workspace"][0].update(retained_above_baseline_bytes=1),
    lambda r: r.update(query_matrices=41),
])
def test_reject_inconsistent_recording_even_with_new_hash(tmp_path, mutation):
    record, _, manifest = evidence(tmp_path)
    mutation(record)
    raw = json.dumps(record, sort_keys=True).encode()
    manifest["recording_sha256"] = VALIDATOR.digest(raw)
    with pytest.raises(ValueError):
        VALIDATOR.validate(raw, manifest, tmp_path)


def test_reject_unexpected_sources_and_fields(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    manifest["source_sha256"]["../outside"] = "0" * 64
    with pytest.raises(ValueError, match="source set"):
        VALIDATOR.validate(raw, manifest, tmp_path)
    with pytest.raises(ValueError, match="recording must be an object"):
        VALIDATOR.validate(b"[]", {}, tmp_path)


def test_reject_unmatched_environment(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    manifest["environment"]["thread_limits"]["RAYON_NUM_THREADS"] = "2"
    with pytest.raises(ValueError, match="thread limits"):
        VALIDATOR.validate(raw, manifest, tmp_path)


def test_recorder_never_overwrites_existing_recording(tmp_path):
    path = tmp_path / "recording.json"
    path.write_bytes(b"retained")
    with pytest.raises(FileExistsError):
        RECORDER.write_new(path, b"replacement")
    assert path.read_bytes() == b"retained"


def test_recorder_checks_paths_before_starting_build(tmp_path, monkeypatch):
    path = tmp_path / "recording.json"
    path.write_bytes(b"retained")
    monkeypatch.setattr(sys, "argv", [
        "recorder", "--recording", str(path), "--manifest", str(tmp_path / "manifest.json"),
    ])
    with pytest.raises(FileExistsError):
        RECORDER.main()
    assert path.read_bytes() == b"retained"
