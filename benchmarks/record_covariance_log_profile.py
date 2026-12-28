"""Record a fresh, source-pinned covariance-log sanity profile."""
import argparse
from datetime import datetime, timezone
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from verify_covariance_log_profile import SOURCES, THREADS, digest, summary, validate


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=30).strip()


def write_new(path, data):
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.recording.resolve() == args.manifest.resolve():
        raise ValueError("recording and manifest paths must differ")
    if args.recording.exists() or args.recording.is_symlink() or args.manifest.exists() or args.manifest.is_symlink():
        raise FileExistsError("recording and manifest must be fresh paths")
    if any(os.environ.get(key) != "1" for key in THREADS):
        raise ValueError("set all four documented thread limits to 1")
    if any(os.environ.get(key) for key in (
        "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_BUILD_TARGET",
        "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER",
    )):
        raise ValueError("unset Rust flag and cross-target overrides")
    if any(key.startswith("CARGO_TARGET_") and key.endswith("_RUSTFLAGS") and value
           for key, value in os.environ.items()):
        raise ValueError("unset target-specific Rust flag overrides")
    if any(key.startswith("CARGO_PROFILE_RELEASE_") and value for key, value in os.environ.items()):
        raise ValueError("unset release-profile overrides")
    revision = command("git", "rev-parse", "HEAD")
    sources = {name: digest((ROOT / name).read_bytes()) for name in SOURCES}
    rustc = command("rustc", "--version")
    cargo = command("cargo", "--version")
    details = command("rustc", "-vV").splitlines()
    target, = [line.removeprefix("host: ") for line in details if line.startswith("host: ")]
    metadata = json.loads(command("cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"))
    target_dir = Path(metadata["target_directory"])
    subprocess.run(["cargo", "build", "--locked", "--offline", "--release",
                    "--example", "covariance_log_profile"], cwd=ROOT, timeout=500, check=True)
    executable = target_dir / "release" / "examples" / "covariance_log_profile"
    cpu = command("sysctl", "-n", "machdep.cpu.brand_string") if sys.platform == "darwin" else (
        platform.processor() or "unknown"
    )
    recorded = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    before = list(os.getloadavg())
    run = subprocess.run([str(executable.resolve(strict=True))], cwd=ROOT,
                         capture_output=True, timeout=120, check=True)
    after = list(os.getloadavg())
    raw = run.stdout
    record = json.loads(raw)
    if revision != command("git", "rev-parse", "HEAD") or sources != {
        name: digest((ROOT / name).read_bytes()) for name in SOURCES
    }:
        raise ValueError("source changed during recording")
    manifest = {
        "schema": 1,
        "base_revision": revision,
        "recording_sha256": digest(raw),
        "source_sha256": sources,
        "summary": {name: summary(record[name]) for name in ("fit", "transform_reused_workspace")},
        "environment": {
            "build": "release/default", "rustc": rustc, "cargo": cargo, "target": target,
            "cpu_model": cpu, "numpy": np.__version__, "thread_limits": {key: os.environ[key] for key in THREADS},
            "sampling": "six in-process calls after warm-up",
            "load_average_before": before, "load_average_after": after,
            "recorded_utc": recorded,
        },
    }
    result = validate(raw, manifest, ROOT)
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    write_new(args.recording, raw)
    write_new(args.manifest, encoded)
    print(json.dumps({"recording_sha256": digest(raw), "manifest_sha256": digest(encoded),
                      "summary": result}, sort_keys=True))


if __name__ == "__main__":
    main()
