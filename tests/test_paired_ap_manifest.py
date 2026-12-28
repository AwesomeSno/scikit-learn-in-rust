"""The published record must match its bytes, source pins and summary."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("verify_paired_ap_manifest", ROOT / "benchmarks" / "verify_paired_ap_manifest.py")
assert SPEC is not None and SPEC.loader is not None
VERIFY = module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)
RAW = (ROOT / "docs" / "research" / "paired-ap-matched-v1.jsonl").read_bytes()
MANIFEST_BYTES = (ROOT / "docs" / "research" / "paired-ap-matched-v1-manifest.json").read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
SOURCE_COMMIT = "40a1f9f27eebfc45fb7d54ee5c2b30d8cf79a4c6"


@pytest.fixture(scope="module")
def recorded_sources(tmp_path_factory):
    # CI provides a shallow checkout of the actual recording sources. A
    # developer with local history can materialize just the pinned files.
    checkout = ROOT / ".paired-ap-profile-source"
    if checkout.is_dir():
        return checkout
    snapshot = tmp_path_factory.mktemp("paired-ap-source")
    try:
        for name in VERIFY.SOURCE_PATHS:
            data = subprocess.check_output(
                ["git", "show", f"{SOURCE_COMMIT}:{name}"], cwd=ROOT, timeout=30,
                stderr=subprocess.PIPE,
            )
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return snapshot
    except (OSError, subprocess.SubprocessError):
        # An unmodified source archive also works without Git history.
        if all((ROOT / name).is_file()
               and sha256((ROOT / name).read_bytes()).hexdigest() == expected
               for name, expected in MANIFEST["source_sha256"].items()):
            return ROOT
        pytest.fail("obtain the paired-AP source snapshot before validating historical pins")


def test_record_and_source_pins_match(recorded_sources):
    assert VERIFY.load_manifest(MANIFEST_BYTES) == MANIFEST
    VERIFY.verify(RAW, MANIFEST, recorded_sources)


def test_rejects_corruption_wrong_source_summary_and_traversal(recorded_sources):
    with pytest.raises(ValueError, match="manifest digest"):
        VERIFY.load_manifest(MANIFEST_BYTES + b" ")
    with pytest.raises(ValueError, match="recording digest"):
        VERIFY.verify(RAW + b" ", MANIFEST, recorded_sources)
    bad_source = deepcopy(MANIFEST)
    bad_source["source_sha256"]["Cargo.lock"] = "0" * 64
    with pytest.raises(ValueError, match="source digest"):
        VERIFY.verify(RAW, bad_source, recorded_sources)
    missing_source = deepcopy(MANIFEST)
    del missing_source["source_sha256"]["Cargo.lock"]
    with pytest.raises(ValueError, match="source pin set"):
        VERIFY.verify(RAW, missing_source, recorded_sources)
    bad_summary = deepcopy(MANIFEST)
    bad_summary["summary"]["few"]["draws"]["paired_cpu_change_percent"] = 0
    with pytest.raises(ValueError, match="summary"):
        VERIFY.verify(RAW, bad_summary, recorded_sources)
    bad_path = deepcopy(MANIFEST)
    bad_path["source_sha256"]["../outside"] = "0" * 64
    with pytest.raises(ValueError, match="source path"):
        VERIFY.verify(RAW, bad_path, recorded_sources)


def test_later_source_changes_do_not_change_the_historical_snapshot(recorded_sources, tmp_path):
    for name in VERIFY.SOURCE_PATHS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((recorded_sources / name).read_bytes())
    changed = tmp_path / "src" / "metrics.rs"
    changed.write_bytes(changed.read_bytes() + b"\n// later change\n")
    with pytest.raises(ValueError, match="source digest"):
        VERIFY.verify(RAW, MANIFEST, tmp_path)
    VERIFY.verify(RAW, MANIFEST, recorded_sources)
