"""Start or resume a frozen three-engine study in a new file."""
import argparse
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

# Import before NumPy to pin the same thread budgets as benchatlas.py.
from workload_curve import cpu_name
import numpy as np

from atlas import prepared, worker
from atlas.builds import check_builds, wrapper_digest
from benchatlas import ADDED, DATASETS, DEFAULT_DATASETS, cases, compare, settings
from benchatlas_resume import key, record_resumable, records, validate_case_metadata


def runner_digest():
    # The historical reports verify the original coordinator and worker
    # byte for byte. An opt-in run additionally pins this CLI and validators.
    here = Path(__file__).parent
    sources = [here / "benchatlas.py", here / "workload_curve.py",
               *sorted((here / "atlas").glob("*.py")), Path(__file__),
               here / "benchatlas_resume.py", here / "benchatlas_report.py"]
    return sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()


def prepare_case(case, args):
    """Rebuild the case metadata without solving, fitting or timing anything."""
    buffers, nnz = worker.pack(case)
    _, model, _, options = settings(case, args.tol, args.trees)
    sparse = args.check_ridge and case.name in ("rossmann", "taxi") and model == "Ridge" and nnz
    sklearn_options = options
    if sparse:
        if case.name == "taxi":
            sklearn_options = dict(options, solver="sparse_cg", tol=1e-12, max_iter=2000)
        else:
            sklearn_options = dict(options, solver="lsqr", tol=1e-10)
    return dict(name=case.name, model=case.model, tag=case.tag, seed=case.seed,
                shape=[*case.x.shape, case.q.shape[0]], nnz=nnz, metric=case.metric,
                sha256=sha256(buffers).hexdigest(),
                truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(),
                source=case.source, estimator=model, options=options,
                sklearn_options=sklearn_options, target_shape=case.y.shape if case.y is not None else None,
                naive=case.naive, ridge_reference="sparse" if sparse else None)


def selected_cases(args, names):
    for name in names:
        yield from cases(args.root, name, args.models)


def planned_selection(args, names, frozen):
    selection = []
    for case in selected_cases(args, names):
        row = prepare_case(case, args)
        item = key(row)
        if item not in frozen:
            raise ValueError(f"{item}: missing frozen case")
        validate_case_metadata(row, frozen[item])
        selection.append(item)
    if not selection or len(selection) != len(set(selection)):
        raise ValueError("resume requires a nonempty, unique frozen selection")
    if args.suite in ("local", "comparable"):
        missing = frozen.keys() - set(selection)
        if args.suite == "comparable":
            missing = {item for item in missing if item[0] not in ADDED}
        if missing:
            raise ValueError(f"missing frozen cases: {sorted(missing)}")
    return tuple(selection)


def identify(engine, check_bytecode, baseline=None):
    """Probe the installation in a fresh process, without any fitted model."""
    if engine == "baseline":
        sys.path.insert(0, baseline)
    elif engine != "rust":
        raise ValueError("expected a Rust engine")
    import sklearn_rust as api
    extension = Path(api._native.__file__).resolve()
    if engine == "baseline" and not extension.is_relative_to(baseline):
        raise ValueError("failed to load the requested baseline")
    print(json.dumps(dict(extension_sha256=sha256(extension.read_bytes()).hexdigest(),
                          wrapper_sha256=wrapper_digest(api, check_bytecode=check_bytecode))))


def planned_builds(args):
    builds = {}
    for engine in ("rust", "baseline"):
        command = [sys.executable]
        if args.check_bytecode:
            command.append("-B")
        command.extend([__file__, "--identify-worker", engine, json.dumps(args.check_bytecode)])
        if engine == "baseline":
            command.append(str(args.baseline.resolve()))
        result = json.loads(subprocess.check_output(command, timeout=60))
        builds[engine] = result["extension_sha256"], result["wrapper_sha256"]
    check_builds({engine: dict(zip(("extension_sha256", "wrapper_sha256"), identity, strict=True))
                  for engine, identity in builds.items()}, builds, args.wrappers_only)
    return builds


def run_resumable(args, names, screen, frozen, host):
    selection = planned_selection(args, names, frozen)
    builds = planned_builds(args)
    host["resume_plan"] = dict(selection=selection, builds=builds, datasets=list(names),
                               models=args.models, suite=args.suite, tol=args.tol, trees=args.trees)
    iterator = iter(selected_cases(args, names))
    planned = iter(selection)

    def check_runner():
        if runner_digest() != host["runner_sha256"]:
            raise ValueError("the benchmark runner changed during recording")

    def measure(expected, rng, verified_builds):
        # Skip completed cases without measured workers or another RNG draw.
        for item in planned:
            case = next(iterator, None)
            if case is None or (case.name, case.model, case.tag) != item:
                raise ValueError("case selection changed after preflight")
            if item == expected:
                check_runner()
                row = compare(case, args, rng, verified_builds, frozen)
                check_runner()
                return row
        raise ValueError("unexpected end of planned selection")

    check_runner()
    prefix = record_resumable(args.output, screen, host, selection, builds, measure,
                              resume_from=args.resume_from, benchmark_version=host["benchmark_version"],
                              on_record=lambda row: print(*key(row), row["metric"], flush=True))
    if prefix.remaining and next(iterator, None) is not None:
        raise ValueError("case selection changed after preflight")
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="local BenchAtlas checkout")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--datasets", nargs="+", choices=DATASETS)
    selection.add_argument("--suite", choices=("prepared", "comparable", "local"))
    parser.add_argument("--models", nargs="+", choices=("linear", "extra", "hist"))
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--trees", type=int)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--three-way", action="store_true", required=True)
    parser.add_argument("--wrappers-only", action="store_true")
    parser.add_argument("--check-ridge", action="store_true")
    parser.add_argument("--check-bytecode", action="store_true")
    parser.add_argument("--verify-screen", type=Path, required=True)
    parser.add_argument("--profile-csr", action="store_true")
    parser.add_argument("--old-revision", required=True)
    parser.add_argument("--new-revision", required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    resume = parser.add_mutually_exclusive_group(required=True)
    resume.add_argument("--resumable", action="store_true", help="start a new frozen recording")
    resume.add_argument("--resume-from", type=Path, help="continue a prefix from this same runner")
    parser.add_argument("--output", type=Path, required=True, help="new, unused destination")
    args = parser.parse_args()
    if not (args.baseline / "sklearn_rust/__init__.py").is_file():
        parser.error("--baseline must contain sklearn_rust")
    if not np.isfinite(args.tol) or args.tol <= 0 or (args.trees is not None and args.trees < 1):
        parser.error("expected a finite positive tolerance and a positive tree count")
    if args.repeats < 1 or (args.rounds != 1 and (args.rounds < 4 or args.rounds % 2)):
        parser.error("use positive repeats and either one round or an even number >= 4")
    names = args.datasets or {"prepared": tuple(prepared.METRICS), "local": DATASETS,
                              "comparable": tuple(n for n in DATASETS if n not in ADDED),
                              None: DEFAULT_DATASETS}[args.suite]
    import psutil
    import scipy
    import sklearn
    screen = args.verify_screen.read_bytes()
    prior, *recorded = records(screen)
    version = 9
    if args.suite == "local":
        version = max(version, prior.get("benchmark_version", 1) + 1)
    frozen = {key(row): row for row in recorded}
    if len(frozen) != len(recorded) or not frozen:
        parser.error("--verify-screen requires a single complete screen with unique cases")

    def optional_version(name):
        return import_module(name).__version__ if find_spec(name) is not None else None

    host = dict(benchmark_version=version, cpu=cpu_name(), host=platform.platform(), threads=1, seed=42,
                cpu_timer="process_time_ns", cpu_resolution_s=time.get_clock_info("process_time").resolution,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=optional_version("pandas"), pyarrow=optional_version("pyarrow"),
                psutil=psutil.__version__, sklearn=sklearn.__version__, rounds=args.rounds,
                repeats=args.repeats, check_ridge=args.check_ridge, profile_csr=args.profile_csr,
                screen_sha256=sha256(screen).hexdigest(), baseline_revision=args.old_revision,
                candidate_revision=args.new_revision, runner_sha256=runner_digest())
    if args.wrappers_only:
        host["wrappers_only"] = True
    if args.check_bytecode:
        host["check_bytecode"] = True
    run_resumable(args, names, screen, frozen, host)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--identify-worker"]:
        identify(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])
    else:
        main()
