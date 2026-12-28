"""The published record must match its bytes, source pins and summary."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("verify_paired_ap_manifest", ROOT / "benchmarks" / "verify_paired_ap_manifest.py")
assert SPEC is not None and SPEC.loader is not None
VERIFY = module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)
RAW = (ROOT / "docs" / "research" / "paired-ap-matched-v1.jsonl").read_bytes()
MANIFEST_BYTES = (ROOT / "docs" / "research" / "paired-ap-matched-v1-manifest.json").read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)


def test_record_and_source_pins_match():
    assert VERIFY.load_manifest(MANIFEST_BYTES) == MANIFEST
    VERIFY.verify(RAW, MANIFEST, ROOT)


def test_rejects_corruption_wrong_source_summary_and_traversal():
    with pytest.raises(ValueError, match="manifest digest"):
        VERIFY.load_manifest(MANIFEST_BYTES + b" ")
    with pytest.raises(ValueError, match="recording digest"):
        VERIFY.verify(RAW + b" ", MANIFEST, ROOT)
    bad_source = deepcopy(MANIFEST)
    bad_source["source_sha256"]["Cargo.lock"] = "0" * 64
    with pytest.raises(ValueError, match="source digest"):
        VERIFY.verify(RAW, bad_source, ROOT)
    missing_source = deepcopy(MANIFEST)
    del missing_source["source_sha256"]["Cargo.lock"]
    with pytest.raises(ValueError, match="source pin set"):
        VERIFY.verify(RAW, missing_source, ROOT)
    bad_summary = deepcopy(MANIFEST)
    bad_summary["summary"]["few"]["draws"]["paired_cpu_change_percent"] = 0
    with pytest.raises(ValueError, match="summary"):
        VERIFY.verify(RAW, bad_summary, ROOT)
    bad_path = deepcopy(MANIFEST)
    bad_path["source_sha256"]["../outside"] = "0" * 64
    with pytest.raises(ValueError, match="source path"):
        VERIFY.verify(RAW, bad_path, ROOT)
