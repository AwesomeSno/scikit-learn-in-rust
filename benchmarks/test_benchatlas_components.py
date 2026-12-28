"""Offline checks of complete v9 component profiles and nested timers."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import benchatlas_component_report as report


class ComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = report.load(report.DATA)

    def test_scope_and_historical_controls(self):
        self.assertEqual({k: len(v) for k, v in self.rows.items()}, {"linear": 16, "extra": 9, "nb": 2})
        for study, old in (("extra", "costs-trees"), ("nb", "costs-text"), ("linear", "logistic-phases")):
            _, *controls = report.records((report.DATA / f"parity-{old}.jsonl").read_bytes())
            current = {ref["name"]: (p, n) for ref, p, n in self.rows[study] if not ref["tag"]}
            for row in controls:
                p, n = current[row["name"]]
                if study == "linear":
                    self.assertEqual(len(n["trials"][0]["calls"]), row["trials"][0]["calls"])
                else:
                    self.assertEqual((p["extension"], p["wrappers"]), (row["extension"], row["wrappers"]))
                    if study == "extra":
                        self.assertEqual(p["checks"], row["checks"])
                    else:
                        self.assertEqual(n["counts"], row["checks"]["counts"])

    def test_initial_and_stalled_evaluations(self):
        trial = dict(steps=1, calls=[[2, 3], [11, 13], [5, 7], [19, 23]],
                     searches=[[3, True, [17, 24]], [4, False, [24, 25]]], fit=[60, 70])
        self.assertEqual(report.optimizer(trial, 1), [[11, 13], [19, 23]])
        for key, value, error in (
                ("steps", True, "step count"),
                ("searches", [[1, True, [40, 45]]], "search boundary"),
                ("searches", [[3, True, [40, 45]]], "unassigned"),
                ("searches", [[4, True, [12, 44]]], "nested times"),
                ("fit", [41, 70], "nested times")):
            with self.assertRaisesRegex(ValueError, error):
                report.optimizer(dict(trial, **{key: value}), 1)

    def test_protocol_build_mixing_and_truncation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for study in report.PHASES:
                for prefix in ("native", "components"):
                    name = f"parity-{prefix}-{study}.jsonl"
                    (root / name).write_bytes((report.DATA / name).read_bytes())
            path = root / "parity-native-linear.jsonl"
            data = path.read_bytes()
            head, *cases = report.records(data)
            for field, value, message in (
                    ("threads", True, "protocol"), ("repeats", 2, "protocol"),
                    ("script", "0" * 64, "protocol"), ("clocks", head["clocks"][::-1], "controls"),
                    ("test", "f" * 64, "mixed builds")):
                path.write_text(json.dumps(dict(head, **{field: value})) + "\n"
                                + "".join(json.dumps(r) + "\n" for r in cases))
                with self.assertRaisesRegex(ValueError, message):
                    report.load(root)
            for bad, message in ((data[:-1], "truncated"), (data.rsplit(b"\n", 2)[0] + b"\n", "incomplete")):
                path.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, message):
                    report.load(root)

    def test_changed_identity_and_nested_measurements(self):
        for study in self.rows:
            ref, public, native = self.rows[study][0]
            for field in ("inputs", "truth", "prediction"):
                with self.assertRaisesRegex(ValueError, "split or prediction"):
                    report.check_case(study, ref, public, dict(native, **{field: "0" * 64}))
            with self.assertRaisesRegex(ValueError, "incomplete native"):
                report.check_case(study, ref, public, dict(native, trials=native["trials"][:2]))
            bad = deepcopy(public)
            bad["phases"]["predict"]["extra_mib"] += 1
            with self.assertRaisesRegex(ValueError, "RSS"):
                report.check_case(study, ref, bad, native)
            with self.assertRaisesRegex(ValueError, "worker peak"):
                report.check_case(study, ref, dict(public, peak_mib=1), native)
        for study, field, value, error in (
                ("linear", "steps", 0, "step count"),
                ("extra", "range_rows", 1, "split scans"),
                ("extra", "storage_ns", 1, "storage"),
                ("extra", "leaves", [1] * 32, "per-tree"),
                ("nb", "normalize", [1, 0], "clock"),
                ("nb", "train_check", [10**15, 1], "nested times")):
            ref, public, native = deepcopy(self.rows[study][0])
            native["trials"][-1][field] = value
            with self.assertRaisesRegex(ValueError, error):
                report.check_case(study, ref, public, native)
        for study, field, error in (("extra", "training_partitions", "leaf assignments"),
                                    ("nb", "counts", "text controls")):
            ref, public, native = self.rows[study][0]
            with self.assertRaisesRegex(ValueError, error):
                report.check_case(study, ref, public, dict(native, **{field: "0" * 64}))


if __name__ == "__main__":
    unittest.main()
