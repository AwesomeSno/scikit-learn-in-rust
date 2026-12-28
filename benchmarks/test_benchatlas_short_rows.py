"""Check the release decision and reject damaged or mismatched recordings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import benchatlas_short_rows_report as study


DATA = study.FROZEN.parent.parent


class ShortRowTests(unittest.TestCase):
    def test_published_wheels_and_diagnostics(self):
        rows, _, grouped, native = study.measurements(DATA)
        self.assertEqual([r["tag"] for r in native], ["seed42", "seed43", "seed44", "PCA32"])
        self.assertEqual(sum(r["shape"][2] for r in rows), 25391)
        flags = []
        for kind, cases in [("public", {r["tag"]: r["trials"] for r in rows}), ("batches", grouped)]:
            for tag, trials in cases.items():
                for phase in ("fit", "predict"):
                    _, slower, flagged = study.changes(trials, phase)
                    if flagged:
                        flags.append((kind, tag, phase, slower))
        self.assertEqual(flags, [("public", "seed43", "predict", [4, 5])])

    def test_reject_mixed_builds_and_changed_replays(self):
        for kind, change in [
            ("public", lambda r: r[0].update(candidate_revision=study.BASE)),
            ("public", lambda r: r[1]["quality"]["rust"].update(sha256="f"*64)),
            ("public", lambda r: r[2]["trials"][1]["rust"].update(centers_sha256="f"*64)),
            ("batches", lambda r: r[2]["baseline"]["seed43"].update(wrapper_sha256="e"*64)),
            ("native", lambda r: r[1]["trials"][0]["updates"].pop()),
            ("native", lambda r: r[-1]["trials"][2]["bytes"].update(packed=128)),
            ("native", lambda r: r[2]["trials"][0].update(first=[True, 3])),
            ("native", lambda r: r[1].update(centers="0"*64)),
            ("native", lambda r: r[1]["trials"][0].update(inertia=0.)),
            ("native", lambda r: r.pop()),
        ]:
            with self.subTest(kind=kind, change=change), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for src in DATA.glob("lloyd-matched-*.jsonl"):
                    raw = src.read_bytes()
                    if src.name == f"lloyd-matched-{kind}.jsonl":
                        rows = study.records(raw)
                        change(rows)
                        raw = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
                    (folder / src.name).write_bytes(raw)
                with self.assertRaises(ValueError):
                    study.measurements(folder)
