"""Verify a paired-AP recording, its source pins and its computed summary."""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys


MANIFEST_SHA256 = "e0cf0f582c7a741bd05b366c50ab6f0ab51c9ddc7427a5c1815d8a391d3716cf"
SOURCE_PATHS = {
    "Cargo.lock",
    "src/metrics.rs",
    "src/metrics/average_precision_bootstrap.rs",
    "tests/average_precision_bootstrap.rs",
    "examples/paired_ap_profile.rs",
    "examples/paired_ap_probe.rs",
    "benchmarks/check_paired_ap.py",
    "benchmarks/validate_paired_ap_profile.py",
    "tests/test_paired_ap_profile_validator.py",
}


def load_manifest(raw):
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("manifest digest does not match")
    return json.loads(raw)


def verify(raw, manifest, root):
    root = Path(root).resolve(strict=True)
    if manifest.get("schema") != "paired-ap-matched-manifest-v1":
        raise ValueError("unexpected manifest schema")
    if sha256(raw).hexdigest() != manifest.get("record_sha256"):
        raise ValueError("recording digest does not match")
    sources = manifest.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("missing source pins")
    for name, expected in sources.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("source path must stay inside the repository")
        actual = (root / path).resolve(strict=True)
        if not actual.is_relative_to(root) or sha256(actual.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source digest does not match: {name}")
    if set(sources) != SOURCE_PATHS:
        raise ValueError("source pin set does not match")
    validator = root / "benchmarks" / "validate_paired_ap_profile.py"
    result = subprocess.run([sys.executable, "-B", str(validator), "-"], input=raw,
                            capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError("recording failed structural validation")
    if json.loads(result.stdout) != manifest.get("summary"):
        raise ValueError("recording summary does not match the manifest")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: verify_paired_ap_manifest.py recording.jsonl manifest.json")
    root = Path(__file__).resolve().parents[1]
    raw = Path(sys.argv[1]).read_bytes()
    manifest = load_manifest(Path(sys.argv[2]).read_bytes())
    verify(raw, manifest, root)
    print(f"Verified recording and {len(manifest['source_sha256'])} source pins")


if __name__ == "__main__":
    main()
