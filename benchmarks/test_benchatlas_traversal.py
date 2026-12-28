"""Cross-check the short-row CSR comparison and the paired decision rule."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import benchatlas_traversal as study


DATA = study.FROZEN.parent.parent


class TraversalTests(unittest.TestCase):
    def test_archived_studies(self):
        samples, studies = study.measurements(DATA)
        self.assertEqual([r["samples"][-1]["rows"] for r in samples], [707156, 46830])
        flags = []
        for name, rows in studies.items():
            for row in rows:
                for phase in ("fit", "predict") if name == "public" else study.batches.PHASES:
                    _, _, flag = study.changes(row["trials"], phase)
                    if flag:
                        flags.append((name, row["name"], phase))
        self.assertEqual(flags, [("repeat", "movies", "conversion")])

    def test_both_medians_and_five_pairs_on_either_clock(self):
        def times(cpu, elapsed):
            return {"predict": {"cpu_median_ms": cpu, "median_ms": elapsed}}

        def evaluate(cpu, elapsed):
            return study.changes([dict(rust=times(a, b), baseline=times(100, 100))
                                  for a, b in zip(cpu, elapsed, strict=True)], "predict")

        five = [99, 102, 104, 108, 109, 112]
        four = [90, 97, 101, 111, 115, 160]
        values, counts, flagged = evaluate(four, five)
        self.assertTrue(flagged)
        self.assertEqual(counts, [4, 5])
        self.assertAlmostEqual(values[0][-1], 60.)
        self.assertTrue(evaluate(five, four)[2])
        self.assertFalse(evaluate(four, four)[2])
        self.assertFalse(evaluate(five, [105] * 6)[2])

    def test_corrupted_and_copied_results(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for path in DATA.glob("csr-traversal-*.jsonl"):
                (folder / path.name).write_bytes(path.read_bytes())

            def reject(name, edit):
                path = folder / f"csr-traversal-{name}.jsonl"
                raw = path.read_bytes()
                rows = study.records(raw)
                edit(rows)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaises(ValueError):
                    study.measurements(folder)
                path.write_bytes(raw)

            reject("public", lambda r: r[0].update(candidate_revision="0" * 40))
            reject("public", lambda r: r[2]["ridge_errors"].update(rust=1e-4))
            reject("synthetic", lambda r: r[1]["samples"][0].update(output="0" * 64))
            reject("batches", lambda r: r.pop())
            reject("batches", lambda r: r[1]["trials"].reverse())
            reject("repeat", lambda r: r[1]["trials"][0]["rust"]["predict"].update(cpu_median_ms=0))
            reject("repeat", lambda r: r[2]["trials"][0]["baseline"]["native"].update(peak_mib=0))
            first = study.records((folder / "csr-traversal-batches.jsonl").read_bytes())
            reject("repeat", lambda r: r[3].update(trials=first[3]["trials"]))


if __name__ == "__main__":
    unittest.main()
