"""Replay v9 on the release lib-test binary, discarding private comparison buffers."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchatlas_components import identity, metadata, splits


TESTS = {"linear": "profile::logistic::linear", "extra": "profile::trees::extra",
         "nb": "naive_bayes::discrete::profile::nb"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", choices=TESTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    head = metadata(args.study, __file__)
    head.update(test=sha256(args.test.read_bytes()).hexdigest(),
                inputs=sha256(Path(__file__).with_name("benchatlas_components.py").read_bytes()).hexdigest(),
                clocks=["process_cpu_ns", "elapsed_ns"])
    cmd = [str(args.test.resolve()), "--ignored", "--exact", "--nocapture", TESTS[args.study]]
    with args.output.open("x") as out:
        print(json.dumps(head), file=out, flush=True)
        for ref, method, data in splits(args.atlas, args.study):
            info = identity(ref)
            n, width, batch = ref["shape"]
            with TemporaryDirectory(dir=args.scratch) as scratch:
                path = Path(scratch) / "comparison"
                env = dict(os.environ, BENCHATLAS_OUTPUT=str(path), BENCHATLAS_METHOD=method,
                           BENCHATLAS_SHAPE=json.dumps(ref["shape"]))
                result = subprocess.check_output(cmd, input=data, env=env, timeout=1800)
                del data
                trials = [json.loads(line[6:]) for line in result.splitlines() if line.startswith(b"trial=")]
                raw = path.read_bytes()
            # For trees the trailing matrix contains row-major training leaf IDs.
            # For text it holds class-by-feature counts. Both use little-endian f64.
            tail = 0
            if args.study == "extra":
                tail = 8 * n * ref["options"]["n_estimators"]
            elif args.study == "nb":
                tail = 8 * width * (20 if ref["name"] == "news" else 2)
            size = len(raw) - tail
            if size <= 0 or size % (8 * batch) or sha256(raw[:size]).hexdigest() != info["prediction"]:
                raise ValueError(f"{ref['name']} {ref['tag']}: changed native response")
            if tail:
                key = "counts" if args.study == "nb" else "training_partitions"
                info[key] = sha256(raw[size:]).hexdigest()
            del raw
            if len(trials) != 3:
                raise ValueError(f"{ref['name']}: expected three complete trials")
            if args.study == "linear" and any(
                    t["steps"] != ref["trials"][0]["rust"]["iterations"] for t in trials):
                raise ValueError(f"{ref['name']}: changed optimizer step count")
            print(json.dumps(dict(info, trials=trials), allow_nan=False, separators=(",", ":")),
                  file=out, flush=True)
            print(info["name"], info["tag"], info["prediction"][:12], flush=True)


if __name__ == "__main__":
    main()
