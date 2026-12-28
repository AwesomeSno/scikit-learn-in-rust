"""Corruption and exclusive-write controls for the paired-rate profile."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


def module(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


VALIDATOR = module("verify_paired_stratified_rate_profile", "benchmarks/verify_paired_stratified_rate_profile.py")
RECORDER = module("record_paired_stratified_rate_profile", "benchmarks/record_paired_stratified_rate_profile.py")


def evidence(root):
    for name in VALIDATOR.SOURCES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source: " + name)
    preprocessing = [
        {"cpu_ns": 100 + i, "wall_ns": 200 + i,
         "peak_above_baseline_bytes": 2000, "retained_above_baseline_bytes": 400}
        for i in range(6)
    ]
    sampling = [
        {"cpu_ns": 300 + i, "wall_ns": 400 + i,
         "peak_above_baseline_bytes": 6000, "retained_above_baseline_bytes": 4800}
        for i in range(6)
    ]
    record = {
        "schema": 1, "case": "invented-paired-stratified-rates",
        "groups": 10_000, "strata": 10, "draws": 2_000, "seed": 811, "calls": 6,
        "observed": -0.02,
        "outcomes": {"valid": 1_999, "undefined": 1, "wins": 10, "ties": 4, "losses": 1_985},
        "preprocessing": preprocessing, "sampling": sampling,
    }
    raw = json.dumps(record, sort_keys=True).encode()
    manifest = {
        "schema": 1, "source_revision": "a" * 40, "recording_sha256": VALIDATOR.digest(raw),
        "source_sha256": {name: VALIDATOR.digest((root / name).read_bytes())
                          for name in VALIDATOR.SOURCES},
        "summary": {phase: VALIDATOR.summarize(record[phase]) for phase in ("preprocessing", "sampling")},
        "environment": {
            "build": "release/default", "rustc": "test compiler", "cargo": "test cargo",
            "target": "test target", "cpu_model": "test cpu",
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
    assert result["preprocessing"]["cpu_median_ns"] == 102.5
    assert result["sampling"]["peak_max_bytes"] == 6000


def test_recording_source_and_summary_corruption(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    with pytest.raises(ValueError, match="recording hash"):
        VALIDATOR.validate(raw + b" ", manifest, tmp_path)
    bad = deepcopy(manifest)
    bad["summary"]["sampling"]["wall_median_ns"] += 1
    with pytest.raises(ValueError, match="summary"):
        VALIDATOR.validate(raw, bad, tmp_path)
    (tmp_path / VALIDATOR.SOURCES[0]).write_text("modified")
    with pytest.raises(ValueError, match="source hash"):
        VALIDATOR.validate(raw, manifest, tmp_path)


@pytest.mark.parametrize("mutation", [
    lambda r: r["preprocessing"].pop(),
    lambda r: r["sampling"][0].update(cpu_ns=True),
    lambda r: r["preprocessing"][0].update(peak_above_baseline_bytes=1),
    lambda r: r["outcomes"].update(wins=11),
    lambda r: r.update(groups=9_999),
    lambda r: r.update(observed=float("nan")),
])
def test_inconsistent_recording_fails_even_with_new_hash(tmp_path, mutation):
    record, _, manifest = evidence(tmp_path)
    mutation(record)
    raw = json.dumps(record, sort_keys=True).encode()
    manifest["recording_sha256"] = VALIDATOR.digest(raw)
    with pytest.raises(ValueError):
        VALIDATOR.validate(raw, manifest, tmp_path)


def test_rejects_unexpected_sources_and_environment(tmp_path):
    _, raw, manifest = evidence(tmp_path)
    bad = deepcopy(manifest)
    bad["source_sha256"]["../outside"] = "0" * 64
    with pytest.raises(ValueError, match="source set"):
        VALIDATOR.validate(raw, bad, tmp_path)
    bad = deepcopy(manifest)
    bad["environment"]["thread_limits"]["RAYON_NUM_THREADS"] = "2"
    with pytest.raises(ValueError, match="thread limits"):
        VALIDATOR.validate(raw, bad, tmp_path)
    bad = deepcopy(manifest)
    bad["source_revision"] = "not-a-revision"
    with pytest.raises(ValueError, match="source revision"):
        VALIDATOR.validate(raw, bad, tmp_path)
    bad = deepcopy(manifest)
    bad["environment"]["recorded_utc"] = "2026-99-99T00:00:00Z"
    with pytest.raises(ValueError, match="recording time"):
        VALIDATOR.validate(raw, bad, tmp_path)


def test_write_new_never_overwrites(tmp_path):
    path = tmp_path / "recording.json"
    path.write_bytes(b"retained")
    with pytest.raises(FileExistsError):
        RECORDER.write_new(path, b"replacement")
    assert path.read_bytes() == b"retained"


def test_recorder_checks_output_paths_before_build(tmp_path, monkeypatch):
    path = tmp_path / "recording.json"
    path.write_bytes(b"retained")
    monkeypatch.setattr(sys, "argv", [
        "recorder", "--recording", str(path), "--manifest", str(tmp_path / "manifest.json"),
    ])
    with pytest.raises(FileExistsError):
        RECORDER.main()
    assert path.read_bytes() == b"retained"


def test_recorder_rejects_dirty_source_before_build(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "recorder", "--recording", str(tmp_path / "recording.json"),
        "--manifest", str(tmp_path / "manifest.json"),
    ])
    for key in VALIDATOR.THREADS:
        monkeypatch.setenv(key, "1")
    for key in (
        "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_BUILD_TARGET",
        "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
    ):
        monkeypatch.delenv(key, raising=False)
    for key in list(RECORDER.os.environ):
        if key.startswith("CARGO_PROFILE_RELEASE_") or (
            key.startswith("CARGO_TARGET_") and key.endswith("_RUSTFLAGS")
        ):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(RECORDER, "command", lambda *args: " M src/lib.rs")
    with pytest.raises(ValueError, match="clean committed source"):
        RECORDER.main()
