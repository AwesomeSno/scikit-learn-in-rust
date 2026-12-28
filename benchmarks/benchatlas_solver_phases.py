"""Measure histogram search or logistic objective evaluations within native v9 fits."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchatlas import cases, cpu_name, settings, worker
from benchatlas_iteration import FROZEN, digest


def histogram(result, output, name):
    prior = FROZEN.parent.parent / "histogram-prior-phases.jsonl"
    controls = {r["name"]: r["state"] for r in map(json.loads, prior.read_bytes().splitlines()[1:])}
    state = sha256(output.read_bytes()).hexdigest()
    pairs = [list(map(float, s[7:].split(","))) for s in result.splitlines()
             if s.startswith("phases=")]
    search = [list(map(float, s[7:].split(","))) for s in result.splitlines()
              if s.startswith("search=")]
    if state != controls[name] or len(pairs) != 6 or len(search) != 6 or not all(
            min(b, build, score) > 0 and b + build + score < total
            for (b, total), (build, score) in zip(pairs, search)):
        raise ValueError(f"{name}: changed tree state or missing timings")
    return dict(state=state, bins_and_fit_ms=pairs, build_and_score_ms=search)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=("hist", "linear"))
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="directory for private temporary data")
    args = parser.parse_args()
    hist = args.study == "hist"
    names = ("har", "fraud") if hist else ("fraud", "har", "santander", "porto", "ieee", "cover")
    frozen = {r["name"]: r for r in map(json.loads, FROZEN.read_bytes().splitlines()[1:])
              if r["model"] == args.study and r["name"] in names}
    with TemporaryDirectory(dir=args.scratch) as work, args.output.open("x") as out:
        train, output = (Path(work) / name for name in ("data", "probabilities"))
        print(json.dumps(dict(cpu=cpu_name(), threads=1, warmup=1, repeats=6 if hist else 3,
                              test=sha256(args.test.read_bytes()).hexdigest(),
                              runner=sha256(Path(__file__).read_bytes()).hexdigest())), file=out)
        for name in names:
            case, = cases(args.atlas, name, [args.study])
            payload, sparse = worker.pack(case)
            row = frozen[name]
            if (sparse or sha256(payload).hexdigest() != row["sha256"]
                    or digest(case.truth) != row["truth_sha256"]
                    or settings(case, 1e-4)[-1] != row["options"]):
                raise ValueError("changed screen case")
            train.write_bytes(memoryview(payload)[:8*(case.x.size + case.y.size)] if hist else payload)
            del payload
            env = dict(os.environ, BENCHATLAS_TRAIN=str(train), BENCHATLAS_OUTPUT=str(output),
                       BENCHATLAS_ROWS=str(case.x.shape[0]), BENCHATLAS_WIDTH=str(case.x.shape[1]))
            env["BENCHATLAS_STATE"] = str(output)
            test = "profile_histogram_fit" if hist else "profile_logistic_fit"
            command = [str(args.test.resolve()), "--ignored", "--nocapture", test]
            result = subprocess.check_output(command, text=True, env=env, timeout=1200)
            if hist:
                stats = histogram(result, output, name)
                print(json.dumps(dict(name=name, inputs=row["sha256"], options=row["options"], **stats)),
                      file=out, flush=True)
                print(name, stats["state"], flush=True)
                output.unlink()
                continue
            trials = []
            for line in result.splitlines():
                if line.startswith("solver="):
                    steps, calls, total, fit, query = line[7:].split(",")
                    trials.append(dict(steps=int(steps), calls=int(calls), objective_s=float(total),
                                       fit_s=float(fit), response_s=float(query)))
            observed = sha256(output.read_bytes()).hexdigest()
            if (len(trials) != 3 or observed != row["quality"]["rust"]["sha256"]
                    or any(t["steps"] != row["trials"][0]["rust"]["iterations"]
                           or not 0 < t["objective_s"] < t["fit_s"] or t["calls"] <= t["steps"]
                           or not t["response_s"] > 0 for t in trials)):
                raise ValueError(f"{name}: invalid times or changed model")
            print(json.dumps(dict(name=name, inputs=row["sha256"], probabilities=observed,
                                  options=row["options"], trials=trials)), file=out, flush=True)
            print(name, steps, calls, flush=True)
            output.unlink()


if __name__ == "__main__":
    main()
