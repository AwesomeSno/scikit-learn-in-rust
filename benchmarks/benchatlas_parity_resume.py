"""Resume a stopped v9 comparison at a complete case boundary."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import time
from types import SimpleNamespace

from benchatlas import cases, compare, cpu_name
from benchatlas_parity_report import PILOTS, check_case, comparison, prepared, recorder, reference, require
from benchatlas_resume import records, same
from atlas.builds import wrapper_digest
import numpy as np
import pandas
import psutil
import pyarrow
import scipy
import sklearn


def installed(directory=None):
    # Identify both installations without importing two native extensions
    # with the same module name into this process.
    from importlib.machinery import PathFinder
    package = PathFinder.find_spec("sklearn_rust", [str(directory)] if directory else None)
    require(package and package.origin, "missing installed package")
    root = Path(package.origin).resolve().parent
    native = PathFinder.find_spec("_native", [str(root)])
    require(native and native.origin and Path(native.origin).resolve().parent == root,
            "missing native extension")
    return (sha256(Path(native.origin).read_bytes()).hexdigest(),
            wrapper_digest(SimpleNamespace(__file__=package.origin), check_bytecode=True))


def prefix(path, study, baseline):
    host, done, refs, rng, builds = comparison(path, study, partial=True)
    expected = dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                    psutil=psutil.__version__, pyarrow=pyarrow.__version__, sklearn=sklearn.__version__,
                    cpu_timer="process_time_ns", cpu_resolution_s=time.get_clock_info("process_time").resolution)
    for key, value in expected.items():
        require(same(host.get(key), value), f"changed environment or protocol: {key}")
    require(builds == {"baseline": installed(baseline), "rust": installed()}, "changed installed builds")
    return host, refs[len(done):], rng, builds


def snapshots(atlas, partial, output, original):
    from benchatlas_prepared import TASKS, compare as compare_inputs
    head, *done = records(original)
    require(0 < len(done) < len(TASKS), "expected an incomplete feature study")
    for key, value in dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                           numpy=np.__version__, scipy=scipy.__version__, tasks=list(TASKS)).items():
        require(head.get(key) == value, f"changed environment or protocol: {key}")
    rng, build = prepared(partial, partial=True)
    require(installed() == (build["extension"], build["wrappers"]), "changed installed build")
    require(partial.read_bytes() == original, "changing prefix")
    frozen = {(r["name"], r["model"]): r for r in reference()[1]}
    with output.open("xb") as out:
        out.write(original)
        out.flush()
        for name in TASKS[len(done):]:
            case, = cases(atlas, name, ["linear"] if name in TASKS[:4] else None)
            row = compare_inputs(case, frozen[name, case.model], rng, build)
            out.write(json.dumps(row, allow_nan=False).encode() + b"\n")
            out.flush()
            print(name, flush=True)
    prepared(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=("screen", "cluster", "prepared", *PILOTS))
    parser.add_argument("partial", type=Path, help="closed recording with complete JSON lines only")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.baseline) != (args.study != "prepared"):
        parser.error("supply --baseline only for three-engine comparisons")
    original = args.partial.read_bytes()
    if args.study == "prepared":
        return snapshots(args.atlas, args.partial, args.output, original)
    host, pending, rng, builds = prefix(args.partial, args.study, args.baseline)
    require(args.partial.read_bytes() == original, "changing prefix")
    settings = SimpleNamespace(baseline=args.baseline, tol=1e-4, trees=None, check_ridge=host["check_ridge"],
                               profile_csr=False, check_bytecode=True, wrappers_only=False, three_way=True,
                               repeats=host["repeats"], rounds=host["rounds"])
    remaining = {(r["name"], r["model"], r["tag"]): r for r in pending}
    models = [args.study] if args.study in PILOTS else None
    # Reuse the original worker, scorer and random stream. Never resume inside
    # a round or stitch together timings from two attempts at the same case.
    with args.output.open("xb") as out:
        out.write(original)
        out.flush()
        for name in dict.fromkeys(r["name"] for r in pending):
            for case in cases(args.atlas, name, models):
                key = case.name, case.model, case.tag
                if key not in remaining:
                    continue
                require(key == next(iter(remaining)), "unexpected case order")
                row = compare(case, settings, rng, builds, remaining)
                check_case(row, remaining.pop(key))
                require(host["runner_sha256"] == recorder(), "changed recorder")
                out.write(json.dumps(row, allow_nan=False).encode() + b"\n")
                out.flush()
                print(*key, flush=True)
    require(not remaining, "incomplete replay")
    comparison(args.output, args.study)


if __name__ == "__main__":
    main()
