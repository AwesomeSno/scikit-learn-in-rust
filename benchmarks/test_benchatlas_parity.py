"""Standard-library checks of the replay and two-clock decision rule."""
from copy import deepcopy
from hashlib import sha256
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path, PureWindowsPath
from random import Random
from tempfile import TemporaryDirectory
import unittest

import benchatlas_cold_rss as cold
import benchatlas_movie_batches as batches
import benchatlas_movie_pairs as movies
import benchatlas_parity_report as audit
import benchatlas_prepared_batches as snapshots
import benchatlas_sparse_batches as sparse_batches
import benchatlas_sparse_defaults as sparse_defaults
import benchatlas_sparse_queries as queries
import benchatlas_veterans as veterans


DATA = audit.FROZEN.parent.parent


class ParityTests(unittest.TestCase):
    def validate(self, fn, head, rows, reason=None):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            path = Path(d) / "record.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in [head, *rows]))
            if reason is None:
                return fn(path)
            with self.assertRaisesRegex(ValueError, reason):
                fn(path)

    def test_public_recordings_omit_local_paths(self):
        def check(value):
            if isinstance(value, dict):
                for k, v in value.items():
                    check(k)
                    check(v)
            elif isinstance(value, list):
                for v in value:
                    check(v)
            elif isinstance(value, str):
                self.assertFalse(value.startswith(("/", "~/", "file:")) or PureWindowsPath(value).is_absolute())

        for path in DATA.glob("parity-*.json*"):
            with self.subTest(recording=path.name):
                check(audit.records(path.read_bytes()) if path.suffix == ".jsonl" else json.loads(path.read_bytes()))

    def test_long_batches_require_stable_distinct_builds_and_the_recorded_budget(self):
        h, *turns = map(json.loads, (DATA / "parity-lloyd-batches.jsonl").read_bytes().splitlines())
        builds = self.validate(audit.lloyd_batches, h, turns)
        self.assertNotEqual(builds["rust"][0], builds["baseline"][0])
        for field, value, reason in (("queries", 127, "protocol"), ("numpy", "other", "environment"),
                                     ("script", "f" * 64, "protocol"), ("threads", 2, "protocol")):
            self.validate(audit.lloyd_batches, dict(h, **{field: value}), turns, reason)
        self.validate(audit.lloyd_batches, h, turns[:-1], "paired round")
        self.validate(audit.lloyd_batches, h, [turns[1], turns[0], *turns[2:]], "seeded")
        for edit, reason in (
                (lambda t: t["seed44"].update(extension_sha256="f" * 64), "mixed rust"),
                (lambda t: t["seed43"].update(warnings=["tie"]), "warning"),
                (lambda t: t.pop("seed42"), "seed order"),
                (lambda t: t["seed44"]["predict"].update(peak_mib=0), "RSS")):
            bad = deepcopy(turns)
            edit(bad[-1]["rust"])
            self.validate(audit.lloyd_batches, h, bad, reason)

    def test_sparse_pair_designs_and_independent_solution(self):
        path = DATA / "parity-movie-pairs.jsonl"
        head, *rows = map(json.loads, path.read_bytes().splitlines())
        builds = self.validate(movies.check, head, rows)
        self.assertNotEqual(builds["baseline"][0], builds["rust"][0])
        self.assertEqual(builds["baseline"][1], builds["rust"][1])
        self.assertEqual(rows[0]["reference"],
                         "3ad9719067ad08f39a436b5b0f63feeb8e116ce7b6ba391abb8c2028ec526194")
        for row in rows:
            # RMSE is a norm divided by sqrt(n). The change between two
            # predictors cannot exceed their worst errors against the reference.
            for e in ("baseline", "sklearn", "tight"):
                self.assertLessEqual(abs(row["quality"][e]["score"] - row["quality"]["rust"]["score"]),
                                     row["errors"][e] + row["errors"]["rust"] + 1e-14)
        self.validate(movies.check, head, rows[:-1], "incomplete")
        self.validate(movies.check, dict(head, tight=dict(head["tight"], tol=.001)), rows, "protocol")
        for i, edit, reason in (
                (0, lambda r: r["quality"]["baseline"].update(score=.8), "MovieLens"),
                (1, lambda r: r.update(reference="a" * 64), "synthetic"),
                (1, lambda r: r.update(residual=1e-4), "reference solve"),
                (0, lambda r: r["errors"].update(tight=1e-6), "precision"),
                (1, lambda r: r["errors"].update(rust=1e-6), "precision"),
                (2, lambda r: r["quality"]["rust"].update(sha256="f" * 64), "count-table"),
                (1, lambda r: r["trials"][1]["tight"].update(warnings=["stopped"]), "response"),
                (0, lambda r: r["trials"].pop(), "paired round"),
                (2, lambda r: r["trials"][1]["baseline"].update(extension_sha256="b" * 64), "mixed")):
            bad = deepcopy(rows)
            edit(bad[i])
            self.validate(movies.check, head, bad, reason)

    def test_quit_before_replaying_truncated_or_ambiguous_records(self):
        for data, error in ((b"{}\n{}", "truncated"), (b'{"seed":1,"seed":2}\n', "duplicate"),
                            (b'{"cpu":NaN}\n', "non-finite")):
            with TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, error):
                path = Path(d) / "screen.jsonl"
                path.write_bytes(data)
                audit.comparison(path, "screen", partial=True)

    def test_sparse_batches_require_original_outputs_and_builds(self):
        def check(path):
            return batches.check(path, DATA / "parity-movie-pairs.jsonl")

        head, *rows = map(json.loads, (DATA / "parity-movie-batches.jsonl").read_bytes().splitlines())
        self.validate(check, head, rows)
        self.validate(check, dict(head, pairs_sha256="0" * 64), rows, "protocol")
        self.validate(check, dict(head, counts={}), rows, "protocol")
        self.validate(check, head, rows[1:], "missing batch")
        for field, reason in (("prediction", "output"), ("extension_sha256", "mixed rust")):
            bad = deepcopy(rows)
            for row in bad:
                for trial in row["trials"]:
                    trial["rust"][field] = "0" * 64
            self.validate(check, head, bad, reason)

    def test_measured_snapshot_recovery_keeps_complete_original_prefix(self):
        path = DATA / "parity-prepared.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(audit.sha256(b"".join(lines[:6])).hexdigest(),
                         "467332010692a21bafe25313b98058137e5008072989cacc91bc7f7fe56fba12")
        with redirect_stdout(StringIO()):
            _, build = audit.prepared(path)
        self.assertEqual(build["extension"],
                         "18589e90e80d437d4826a87eeebdea048733e9a78cc13747bd8c4370b2542cf6")

    def test_repeated_snapshot_workflows_on_release_wheel(self):
        head, *rows = audit.records((DATA / "parity-prepared-batches.jsonl").read_bytes())
        check = snapshots.check
        builds = self.validate(check, head, rows)
        with redirect_stdout(StringIO()):
            previous = movies.check(DATA / "parity-movie-pairs.jsonl")
        self.assertEqual(builds["rust"], previous["baseline"])
        self.validate(check, head, rows[:1], "snapshot batches")
        self.validate(check, dict(head, sizes={"one": 1, "ten": 10}), rows, "snapshot batches")
        for edit, reason in (
                (lambda r: r.update(sha256="0" * 64), "batch control"),
                (lambda r: r["trials"].reverse(), "seeded engine order"),
                (lambda r: r["trials"][-1]["array"].update(wrapper_sha256="f" * 64), "mixed rust"),
                (lambda r: r["trials"][1]["prepared"]["one"].update(prediction="f" * 64), "prediction"),
                (lambda r: r["trials"][0]["array"]["ten"].update(peak_mib=0), "RSS")):
            bad = deepcopy(rows)
            edit(bad[-1])
            self.validate(check, head, bad, reason)

    def test_lloyd_recovery_preserves_fits_prefix_and_shared_builds(self):
        path = DATA / "parity-lloyd.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(audit.sha256(b"".join(lines[:4])).hexdigest(),
                         "cd4325ef9dd9186c0e0d9084e7647613b04805b5cf16aa294a90ce90e4e9bc03")
        with redirect_stdout(StringIO()):
            builds = audit.short_products(path)
            self.assertEqual(builds, audit.lloyd_batches(DATA / "parity-lloyd-batches.jsonl"))
        h, *rows = map(json.loads, lines)
        self.validate(audit.short_products, h, rows[:-1], "complete cluster")
        rows[-1]["trials"][-1]["rust"]["centers_sha256"] = "0" * 64
        self.validate(audit.short_products, h, rows, "different Rust Lloyd fits")

    def test_snapshot_workflows_include_conversion_and_reject_partial_suites(self):
        host, refs = audit.report.load([audit.FROZEN])
        tasks = ["fraud", "har", "santander", "ieee", "news", "imdb", "movies", "rossmann", "taxi"]
        h = {k: host[k] for k in ("cpu", "host", "python", "numpy", "scipy", "threads")}
        script = Path(__file__).with_name("benchatlas_prepared.py")
        h.update(tasks=tasks, repeats=3, rounds=6, screen=audit.sha256(audit.FROZEN.read_bytes()).hexdigest(),
                 script=audit.sha256(script.read_bytes()).hexdigest())
        rng, rows = Random(749), []
        sample = dict(trials_ms=[2., 3., 4.], median_ms=3., cpu_trials_ms=[1., 2., 3.],
                      cpu_median_ms=2., baseline_mib=10., peak_mib=12., extra_mib=2.)
        for name in tasks:
            ref, = [r for r in refs if r["name"] == name and r["estimator"] in audit.SNAPSHOTS]
            cfg = {k: ref[k] for k in ("estimator", "shape", "options", "nnz")}
            cfg.update(targets=ref["target_shape"], prediction=ref["quality"]["rust"]["sha256"],
                       method="predict" if ref["estimator"] == "Ridge" else "predict_proba")
            array = dict(one=sample, ten=sample)
            modes = dict(array=array, prepared=dict(array, retained=sample, conversion=sample))
            trials, order = [], list(modes)
            for _ in range(3):
                rng.shuffle(order)
                trials.extend({key: modes[key] for key in turn} for turn in (order, reversed(order)))
            rows.append(dict(name=name, sha256=ref["sha256"], truth_sha256=ref["truth_sha256"],
                             config=cfg, build=dict(extension="a" * 64, wrappers="b" * 64), trials=trials))
        self.validate(audit.prepared, h, rows)
        self.validate(audit.prepared, dict(h, tasks=tasks[:-1]), rows[:-1], "missing snapshot")
        self.validate(audit.prepared, h, rows[:-1], "missing snapshot")
        def resume(path):
            return audit.prepared(path, partial=True)

        resumed, build = self.validate(resume, h, rows[:-1])
        self.assertEqual(build, rows[-1]["build"])
        audit.validate_pairs(rows[-1]["trials"], ("array", "prepared"), resumed)
        self.assertEqual(rng.getstate(), resumed.getstate())
        self.validate(resume, h, rows, "missing snapshot")
        self.validate(resume, h, rows[1:], "missing snapshot")
        for edit, reason in (
                (lambda r: r["build"].update(wrappers="c" * 64), "snapshot control"),
                (lambda r: r["config"].update(method="predict_proba"), "snapshot control"),
                (lambda r: r["config"].update(prediction="f" * 64), "snapshot control"),
                (lambda r: r["trials"][0]["prepared"].pop("conversion"), "snapshot phase"),
                (lambda r: r["trials"][1]["array"]["ten"].update(cpu_median_ms=0.), "phase times")):
            bad = deepcopy(rows)
            edit(bad[-1])
            self.validate(audit.prepared, h, bad, reason)

    def test_joint_counts_use_the_same_case_and_the_right_direction(self):
        _, rows = audit.report.load([audit.FROZEN])
        self.assertEqual(audit.joint(rows), {
            "quality": (58, 68), "fit": (47, 64), "prediction": (51, 64),
            "peak": (64, 68), "joint": (31, 57)})
        for row in rows:
            self.assertEqual(all(audit.axes(row, "sklearn")), audit.report.joint_level(row, "sklearn") == 3)
        self.assertEqual([len(audit.cost_cases(k, rows)) for k in ("ridge", "trees", "text", "labels")],
                         [4, 4, 2, 8])
        self.assertEqual(sum(r["shape"][2] for r in audit.cost_cases("labels", rows)), 70603)

    def test_har_and_lloyd_reproduce_the_original_v6_controls(self):
        path = DATA / "benchatlas-v6/screen.jsonl"
        self.assertEqual(audit.sha256(path.read_bytes()).hexdigest(),
                         "c61803df3509fe35822d01e78011bc091ade23b7088f6ece69461c90b8250bc0")
        old, before = audit.recording(path)
        host, after = audit.reference()
        for key in ("threads", "seed", "sklearn", "numpy", "scipy", "rounds", "repeats"):
            self.assertEqual(old[key], host[key])

        def controls(rows):
            for row in rows:
                if row["model"] == "cluster" or (row["name"], row["model"]) == ("har", "linear"):
                    # Keep both engines' hashes and fit diagnostics. Only the
                    # PCA timer, measurements and binary identities may differ.
                    row["source"].pop("shared_pca_ms", None)
                    for trial in row["trials"]:
                        for run in trial.values():
                            for field in ("fit", "predict", "extension_sha256", "wrapper_sha256"):
                                run.pop(field, None)
                    yield row

        expected = list(controls(before))
        self.assertEqual(len(expected), 6)
        self.assertTrue(audit.same(expected, list(controls(after))))

    def test_first_replay_keeps_the_closed_prefix_and_all_frozen_predictions(self):
        path = DATA / "parity-replay-previous.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(audit.sha256(b"".join(lines[:53])).hexdigest(),
                         "b810653a6bdcf200643ef6850699c84b1e76fc481a4371a55cebfde100035052")
        h, rows, refs, _, builds = audit.comparison(path, "screen")
        self.assertEqual(len(rows), 71)
        self.assertEqual([r["quality"]["rust"] for r in rows], [r["quality"]["rust"] for r in refs])
        self.assertEqual([x[0] for x in audit.joint(rows).values()], [58, 42, 45, 65, 28])
        self.assertEqual(sum(r["shape"][2] for r in rows if r["margin_gap"]), 70603)
        for row, ref in zip(rows, refs, strict=True):
            if ref["margin_gap"]:
                self.assertEqual(row["margin_gap"], dict(baseline=0., sklearn=ref["margin_gap"]["sklearn"]))

        def partial(p):
            return audit.comparison(p, "screen", partial=True)

        _, _, _, rng, ids = self.validate(partial, h, rows[:52])
        self.assertEqual(ids, builds)
        for row in rows[52:]:
            self.assertEqual(list(row["trials"][0]), next(audit.recorded_orders(1, rng)))
        self.validate(partial, h, rows, "partial screen")
        self.validate(partial, dict(h, runner_sha256="a" * 64), rows[:1], "recorder")
        self.validate(partial, dict(h, wrappers_only=False), rows[:1], "screen fields")
        self.validate(partial, dict(h, candidate_revision=True), rows[:1], "screen build")
        self.validate(partial, dict(h, rounds=2), rows[:1], "rounds")
        self.validate(partial, dict(h, screen_sha256="a" * 64), rows[:1], "wrong reference")
        self.validate(partial, h, [rows[1]], "changed (name|model)")
        bad = deepcopy(rows[:1])
        bad[0]["trials"][0]["rust"]["fit"]["cpu_median_ms"] += 1e-12
        self.validate(partial, h, bad, "phase times")
        pca = next(i for i, r in enumerate(rows) if r["tag"] == "PCA32")
        rows[pca]["source"]["shared_pca_ms"] = True
        self.validate(partial, h, rows[:pca + 1], "PCA timing")

    def test_replay_ledger_matches_both_recordings_and_the_paired_wheels(self):
        before, after = (DATA / f"parity-replay-{name}.jsonl" for name in ("previous", "proposed"))
        old, first, _, _, prior = audit.comparison(before, "screen")
        new, second, frozen, _, current = audit.comparison(after, "screen")
        sparse = DATA / "parity-sparse-queries.jsonl"
        output = StringIO()
        with redirect_stdout(StringIO()):
            paired = queries.check_public(sparse)
        self.assertEqual(prior["baseline"], current["baseline"])
        self.assertEqual((prior["rust"], current["rust"]), (paired["baseline"], paired["rust"]))
        self.assertEqual(new["candidate_revision"], audit.recording(sparse)[0]["candidate_revision"])
        self.assertNotEqual(old["candidate_revision"], new["candidate_revision"])
        for cases in (first, second):
            self.assertEqual(len({r["name"] for r in cases}), 36)
            self.assertEqual(sum(bool(r["margin_gap"]) for r in cases), 8)
            self.assertEqual(sum(r["shape"][2] for r in cases if r["margin_gap"]), 70603)
            self.assertEqual(sum(bool(r["ridge_errors"]) for r in cases), 8)
            for row, ref in zip(cases, frozen, strict=True):
                self.assertTrue(audit.same(row["quality"]["rust"], ref["quality"]["rust"]))
                if row["margin_gap"]:
                    self.assertEqual(row["margin_gap"]["baseline"], 0.)
                for k in ("warnings", "iterations", "inertia", "centers_sha256"):
                    self.assertEqual(row["trials"][0]["rust"].get(k), ref["trials"][0]["rust"].get(k))
        with redirect_stdout(output):
            audit.replays(before, after)
        self.assertEqual(output.getvalue(), (DATA / "parity-replay.md").read_text())

    def test_replays_reject_a_changed_control_repeated_candidate_or_incomplete_run(self):
        before = DATA / "parity-replay-previous.jsonl"
        after = DATA / "parity-replay-proposed.jsonl"
        h, *rows = audit.records(after.read_bytes())

        def compare(path):
            return audit.replays(before, path)

        with self.assertRaisesRegex(ValueError, "distinct replay candidates"):
            compare(before)
        self.validate(compare, h, rows[:-1], "complete screen")
        previous, _, _, _, builds = audit.comparison(before, "screen")
        self.validate(compare, dict(h, candidate_revision=previous["candidate_revision"]), rows, "distinct replay")
        bad = deepcopy(rows)
        for row in bad:
            row["trials"][0]["rust"].update(extension_sha256=builds["rust"][0], wrapper_sha256=builds["rust"][1])
        self.validate(compare, h, bad, "distinct replay")
        for row in rows:
            row["trials"][0]["baseline"]["extension_sha256"] = "c" * 64
        self.validate(compare, h, rows, "changed Rust control")

    def test_replay_stability_separates_control_from_candidate_changes(self):
        _, rows, _, _, _ = audit.comparison(DATA / "parity-replay-previous.jsonl", "screen")
        old = next(r for r in rows if all(audit.axes(r, "sklearn", candidate="baseline")))
        new = deepcopy(old)
        t, = new["trials"]
        t["baseline"]["fit"]["median_ms"] = t["sklearn"]["fit"]["median_ms"]
        t["rust"]["predict"]["median_ms"] = t["sklearn"]["predict"]["median_ms"] * 2
        result = StringIO()
        with redirect_stdout(result):
            audit.control_changes([old], [new])
        self.assertIn("| fit | 0 | 1 | 0 | 0 |", result.getvalue())
        self.assertIn("| prediction | 1 | 0 | 0 | 0 |", result.getvalue())
        self.assertIn("| joint | 0 | 1 | 0 | 0 |", result.getvalue())

    def test_matching_predictions_do_not_hide_inconsistent_scores_or_margins(self):
        _, rows, frozen, _, _ = audit.comparison(DATA / "parity-replay-previous.jsonl", "screen")
        i = next(i for i, r in enumerate(rows) if r["estimator"] == "RidgeClassifier")
        row = rows[i]
        row["margin_gap"]["sklearn"] = 0.
        with self.assertRaisesRegex(ValueError, "inconsistent RidgeClassifier"):
            audit.check_case(row, frozen[i])
        row["margin_gap"] = dict(baseline=False, sklearn=frozen[i]["margin_gap"]["sklearn"])
        with self.assertRaisesRegex(ValueError, "inconsistent RidgeClassifier"):
            audit.check_case(row, frozen[i])
        row["margin_gap"]["baseline"] = 0.
        row["quality"]["rust"]["score"] = 0.
        with self.assertRaisesRegex(ValueError, "inconsistent quality"):
            audit.check_case(row, frozen[i])

    def test_screen_ledger_counts_a_case_only_if_it_persists(self):
        _, rows = audit.reference()
        after = deepcopy(rows)
        with redirect_stdout(StringIO()):
            self.assertEqual(audit.ledger(dict(v9=rows, before=rows, after=after)), (31, 25))
            win = next(r for r in after if not audit.gaps(r))
            fit_gap = next(r for r in after if audit.gaps(r) == ("fit",))
            # A tie on elapsed time removes a win, even with lower CPU.
            for row in (win, fit_gap):
                t, = row["trials"]
                t["rust"]["predict"]["median_ms"] = t["sklearn"]["predict"]["median_ms"]
            self.assertEqual(audit.ledger(dict(v9=rows, before=rows, after=after)), (30, 24))
            changed = after.index(win) + 1
            table = StringIO()
            with redirect_stdout(table):
                audit.transitions(dict(v9=rows, before=rows, after=after))
            self.assertIn("| v9 → before | 31 | None | None |", table.getvalue())
            self.assertIn(f"| before → after | 30 | None | {changed:02d} |", table.getvalue())
            after[-1]["truth_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "unmatched screen"):
                audit.ledger(dict(v9=rows, after=after))

    def test_dataset_coverage_requires_the_same_case_across_screens(self):
        _, rows = audit.reference()
        self.assertEqual(dict(audit.dataset_counts({"v9": rows}))["joint"][0], (13, 7))
        # The dataset has a win in each run, but on different folds.
        folds = [r for r in rows if r["name"] == "energy"][:2]
        for row in folds:
            self.assertTrue(all(audit.axes(row, "sklearn")))
        after = deepcopy(folds)
        for row in (folds[0], after[1]):
            trial, = row["trials"]
            trial["rust"]["fit"]["median_ms"] = trial["sklearn"]["fit"]["median_ms"]
        counts = dict(audit.dataset_counts(dict(before=folds, after=after)))
        self.assertEqual(counts["joint"], [(1, 0), (1, 0), (0, 0)])
        self.assertEqual(counts["quality"], [(1, 1)] * 3)
        table = StringIO()
        with redirect_stdout(table):
            audit.breakdown({"v9": rows})
        self.assertIn("| GaussianNB | 2 | 0 | — | 0 | — |", table.getvalue())
        self.assertIn("| LogisticRegression | 16 | 5 |", table.getvalue())

    def test_stream_cpu_covers_the_replay_and_is_excluded_from_phase_counts(self):
        _, rows = audit.reference()
        streams = [r for r in rows if r["model"] == "online"]
        output = StringIO()
        with redirect_stdout(output):
            audit.stream_costs(dict(v9=rows))
        lines = [line for line in output.getvalue().splitlines() if line.startswith("| v9 |")]
        self.assertEqual(len(lines), 2)
        for row, line in zip(streams, lines, strict=True):
            trial, = row["trials"]
            cpu = " / ".join(f"{trial[e]['replay']['cpu_median_ms']:.2f}" for e in ("rust", "sklearn"))
            self.assertEqual(line.split("|")[4].strip(), cpu)
        for phase in ("fit", "predict"):
            self.assertFalse(audit.fast_cases(streams, phase, 10))

    def test_recurring_phase_increases_can_coexist_with_lower_worker_peaks(self):
        _, rows = audit.reference()
        row = rows[0]
        for phase in ("fit", "predict"):
            trial = row["trials"][0]
            trial["rust"][phase].update(baseline_mib=80., peak_mib=100., extra_mib=20.)
            trial["sklearn"][phase].update(baseline_mib=120., peak_mib=130., extra_mib=10.)
        after = deepcopy(row)
        after["trials"][0]["rust"]["predict"].update(baseline_mib=90., extra_mib=10.)
        stream = next(r for r in rows if r["model"] == "online")
        result = StringIO()
        with redirect_stdout(result):
            audit.repeated_memory(dict(first=[row, stream], second=[after, stream]))
        self.assertIn("- fit: 1", result.getvalue().splitlines())
        self.assertIn("- predict: 0", result.getvalue().splitlines())
        self.assertNotIn("01 cancer", result.getvalue())

    def test_large_speedups_need_both_clocks_and_quality_on_the_same_batch(self):
        _, rows = audit.reference()
        self.assertEqual(audit.fast_cases(rows, "fit", 100), {("taxi", "ridge", "")})
        self.assertEqual(len(audit.fast_cases(rows, "predict", 10)), 3)
        self.assertEqual(audit.quality_counts(rows, 6), (14, 44, 13))
        self.assertEqual(audit.quality_counts(rows, None), (21, 29, 21))
        self.assertEqual(audit.fast_cases(rows, "fit", 100, batches=10), {("taxi", "ridge", "")})
        self.assertFalse(audit.fast_cases(rows, "fit", 100, batches=100))
        row = next(r for r in rows if r["name"] == "taxi")
        pair, = row["trials"]
        for k in ("cpu_median_ms", "median_ms"):
            pair["rust"]["fit"][k] = .07
            pair["sklearn"]["fit"][k] = .7
        self.assertTrue(audit.fast_cases([row], "fit", 10))
        for k in ("cpu_median_ms", "median_ms"):
            pair["rust"]["predict"][k] = .1
            pair["sklearn"]["predict"][k] = .1
        self.assertFalse(audit.fast_cases([row], "fit", 10, batches=1))
        pair["sklearn"]["fit"]["cpu_median_ms"] = .699999
        self.assertFalse(audit.fast_cases([row], "fit", 10))
        pair["sklearn"]["fit"]["cpu_median_ms"] = .7
        row["quality"]["rust"]["score"] += 1.
        self.assertFalse(audit.fast_cases([row], "fit", 10))

    def test_joint_sensitivity_keeps_both_phase_clocks_and_full_scores_separate(self):
        _, rows = audit.reference()
        strict = audit.joint_on_both_clocks(rows, unrounded=True)
        self.assertEqual(len(strict), 24)
        self.assertLess(strict, audit.joint_on_both_clocks(rows))
        # A small RMSE change can preserve the six-decimal tie. A CPU
        # tie on either phase still fails the two-clock comparison.
        row = deepcopy(rows[3])
        self.assertEqual(row["metric"], "rmse")
        pair, = row["trials"]
        for phase in ("fit", "predict"):
            pair["rust"][phase].update(median_ms=1., cpu_median_ms=1., peak_mib=1.)
            pair["sklearn"][phase].update(median_ms=2., cpu_median_ms=2., peak_mib=2.)
        row["quality"]["rust"]["score"] = 1.00000001
        row["quality"]["sklearn"]["score"] = 1.
        self.assertEqual(audit.joint_on_both_clocks([row]), {1})
        self.assertFalse(audit.joint_on_both_clocks([row], unrounded=True))
        for phase in ("fit", "predict"):
            pair["rust"][phase]["cpu_median_ms"] = 2.
            self.assertFalse(audit.joint_on_both_clocks([row]))
            pair["rust"][phase]["cpu_median_ms"] = 1.
        row["model"] = "online"
        self.assertFalse(audit.joint_on_both_clocks([row]))

    def test_repeated_speedups_distinguish_rounded_quality_and_longer_workflows(self):
        _, rows, refs, _, _ = audit.comparison(DATA / "parity-replay-previous.jsonl", "screen")
        output = StringIO()
        with redirect_stdout(output):
            audit.repeated_speedups({"v9": refs, "Previous": rows})
        lines = output.getvalue().splitlines()
        self.assertTrue(any(s.startswith("| fit | 04 concrete") and s.endswith("| No |") for s in lines))
        self.assertTrue(any(s.startswith("| fit + 100 | 71 taxi") and s.endswith("| Yes |") for s in lines))
        self.assertFalse(any(s.startswith("| fit + 100 | 68 rossmann") for s in lines))
        self.assertFalse(any(s.startswith("| predict | 44 veterans") for s in lines))

    def test_matching_options_remove_the_high_precision_solver_comparisons(self):
        _, rows = audit.reference()
        different = [r["name"] for r in rows if not audit.same(r["options"], r["sklearn_options"])]
        self.assertEqual(different, ["rossmann", "taxi"])
        output = StringIO()
        with redirect_stdout(output):
            audit.matched_speedups(dict(v9=rows))
        self.assertIn("67 with the same recorded options", output.getvalue())
        self.assertIn("| fit | 100× | 0 / 0 | 0 / 0 |", output.getvalue())
        self.assertIn("| fit | 10× | 5 / 3 | 5 / 3 |", output.getvalue())

    def test_repeated_quality_gaps_respect_direction_and_keep_seeds(self):
        _, rows = audit.reference()
        after = deepcopy(rows)
        # Recover Bank logistic and improve Housing RMSE by one unit.
        after[13]["quality"]["rust"]["score"] = after[13]["quality"]["sklearn"]["score"]
        after[11]["quality"]["rust"]["score"] -= 1.
        out = StringIO()
        with redirect_stdout(out):
            audit.quality_gaps(dict(before=rows, after=after))
        cases = [s for s in out.getvalue().splitlines() if s.startswith("| ") and " · " in s]
        self.assertEqual(len(cases), 12)
        self.assertIn("RMSE ↓", cases[0])
        self.assertIn("1379.17 / 1378.17", cases[0])
        self.assertFalse(any(s.startswith("| 14 ") for s in cases))
        self.assertEqual(sum("thyroid" in s for s in cases), 2)

    def test_load_diagnostic_keeps_the_same_long_reference_fits(self):
        _, rows = audit.reference()
        after = deepcopy(rows)
        expected = []
        for r, copy in zip(rows, after):
            stats = copy["trials"][0]["sklearn"]["fit"]
            if r["model"] != "online":
                if stats["cpu_median_ms"] >= 50:
                    expected.append(3.)
                stats.update(cpu_median_ms=1., median_ms=3.)
        self.assertTrue(expected)
        self.assertEqual(audit.clock_ratios(rows, after), expected)

    def test_identical_ridge_predictions_cannot_change_scores_or_errors(self):
        _, rows = audit.reference()
        ref = next(r for r in rows if r["name"] == "taxi")
        row = deepcopy(ref)
        row["quality"]["baseline"] = deepcopy(row["quality"]["rust"])
        row["ridge_errors"]["baseline"] = row["ridge_errors"]["rust"]
        row["max_rust_output_gap"] = 0.
        audit.check_case(row, ref)
        for change in (lambda r: r["quality"]["rust"].update(score=0.),
                       lambda r: r["ridge_errors"].update(rust=0.),
                       lambda r: r.update(max_rust_output_gap=1e-13)):
            bad = deepcopy(row)
            change(bad)
            with self.assertRaisesRegex(ValueError, "identical Ridge"):
                audit.check_case(bad, ref)
        row["ridge_errors"].update(rust=0., baseline=0.)
        with self.assertRaisesRegex(ValueError, "Ridge reference error"):
            audit.check_case(row, ref)

    def test_generated_indicator_queries_keep_the_two_widths_and_all_four_phases(self):
        head, *rows = audit.records((DATA / "parity-synthetic-queries.jsonl").read_bytes())
        builds = self.validate(queries.check, head, rows)
        with redirect_stdout(StringIO()):
            self.assertEqual(builds, snapshots.check(DATA / "parity-prepared-batches.jsonl"))
        hashes = "".join(s[k] for r in rows for s in r["samples"] for k in ("indices", "output"))
        self.assertEqual(audit.sha256(hashes.encode()).hexdigest(),
                         "f94a117246f14c30dcbfc7220cd7c5ec5189fbca952a0d3863c4818cba23c7e5")
        self.validate(queries.check, head, rows[:1], "synthetic protocol")
        self.validate(queries.check, dict(head, seed=42), rows, "synthetic protocol")
        self.validate(queries.check, head, rows[::-1], "query sizes")
        rows[0]["samples"][-1]["phases"].pop("native")
        self.validate(queries.check, head, rows, "query batch")

    def test_public_sparse_calls_keep_v7_precision_and_match_the_longer_batches(self):
        path = DATA / "parity-sparse-queries.jsonl"
        head, *rows = audit.records(path.read_bytes())
        check = queries.check_public
        builds = self.validate(check, head, rows)
        with redirect_stdout(StringIO()):
            self.assertEqual(builds, sparse_batches.check(DATA / "parity-sparse-batches.jsonl"))
            self.assertEqual(builds["rust"], queries.check(DATA / "parity-synthetic-queries.jsonl")["rust"])
        self.assertEqual(head["baseline_revision"], "d5d955f8f458515eabdf710c1f82b8cc32af4a29")
        self.assertEqual(head["candidate_revision"], "7260e4da8bec958f2b3863d7f3135fd446e73636")
        _, original = audit.recording(DATA / "benchatlas-v7/screen.jsonl")
        frozen = {r["name"]: r for r in original if r["model"] == "ridge"}
        for r in rows:
            for engine in ("rust", "sklearn"):
                self.assertTrue(audit.same(r["quality"][engine], frozen[r["name"]]["quality"][engine]))
        self.assertEqual([(r["name"], p) for r in rows for p in ("fit", "predict")
                          if audit.paired(r["trials"], p, "rust", "baseline")[-1]],
                         [("rossmann", "fit"), ("rossmann", "predict")])
        self.validate(check, head, rows[:-1], "incomplete CSR")
        for field, value in (("profile_csr", False), ("threads", True), ("check_bytecode", False),
                             ("screen_sha256", audit.V9), ("candidate_revision", head["baseline_revision"])):
            self.validate(check, dict(head, **{field: value}), rows, "CSR protocol")
        for edit, reason in (
                (lambda r: r["sklearn_options"].update(tol=1e-4), "changed sklearn_options"),
                (lambda r: r.update(truth_sha256="a" * 64), "changed truth"),
                (lambda r: r["quality"]["rust"].update(sha256="0" * 64), "changed CSR predictions"),
                (lambda r: r["ridge_errors"].update(rust=0.), "identical Ridge"),
                (lambda r: r["trials"].pop(), "missing rounds"),
                (lambda r: r["trials"].insert(0, r["trials"].pop(1)), "seeded engine order"),
                (lambda r: r["trials"][2]["rust"].update(extension_sha256="c" * 64), "mixed rust"),
                (lambda r: r["trials"][5]["baseline"].pop("csr_conversion"), "missing CSR"),
                (lambda r: r["trials"][4]["rust"]["csr_conversion"].pop("query"), "conversion phases"),
                (lambda r: r["trials"][1]["rust"]["csr_conversion"]["query"].update(cpu_median_ms=0.),
                 "CPU timing"),
                (lambda r: r["trials"][1]["baseline"]["predict"].update(extra_mib=99.), "RSS")):
            bad = deepcopy(rows)
            edit(bad[-1])
            self.validate(check, head, bad, reason)

    def test_sparse_speedups_charge_prediction_within_each_round(self):
        _, rows = audit.recording(DATA / "parity-sparse-queries.jsonl")
        _, rossmann, taxi = rows
        ratios, threshold = sparse_defaults.ratios, sparse_defaults.threshold
        self.assertEqual(threshold(taxi, ratios(taxi, "fit")), "100×")
        self.assertEqual(threshold(taxi, ratios(taxi, "fit", 100)), "10×")
        self.assertEqual(threshold(taxi, ratios(taxi, "predict")), "—")
        self.assertEqual(threshold(rossmann, ratios(rossmann, "fit")), "—")
        for clock, costs in zip(("cpu_", ""), ratios(taxi, "fit", 10), strict=True):
            for t, ratio in zip(taxi["trials"], costs, strict=True):
                def duration(engine):
                    fit, query = (sorted(t[engine][phase][clock + "trials_ms"])[1]
                                  for phase in ("fit", "predict"))
                    return fit + 10 * query

                self.assertEqual(ratio, duration("sklearn") / duration("rust"))
        taxi["quality"]["rust"]["score"] += .00001
        self.assertEqual(threshold(taxi, ratios(taxi, "fit")), "lower quality")

    def test_sparse_default_reference_changes_only_the_sklearn_solver(self):
        def check(path):
            return sparse_defaults.check(DATA / "parity-sparse-queries.jsonl", path)

        head, *rows = audit.records((DATA / "parity-sparse-defaults.jsonl").read_bytes())
        controls, current = self.validate(check, head, rows)
        self.assertEqual([r["sklearn_options"] for r in current], [{"alpha": 1.}] * 3)
        self.assertEqual([r["quality"] == c["quality"] for r, c in zip(current, controls, strict=True)],
                         [True, False, False])
        for row, expected in zip(current, (["—"] * 5, ["lower quality"] * 5,
                                           ["100×", "—", "100×", "10×", "—"]), strict=True):
            phases = [("fit", 0), ("predict", 0), ("fit", 1), ("fit", 10), ("fit", 100)]
            self.assertEqual([sparse_defaults.threshold(row, sparse_defaults.ratios(row, phase, n))
                              for phase, n in phases], expected)
        self.validate(check, dict(head, screen_sha256=audit.V9), rows, "settings")
        self.validate(check, head, rows[1:], "incomplete default")
        for i, edit, reason in (
                (0, lambda r: r.update(max_output_gap=.1), "MovieLens control"),
                (1, lambda r: r["quality"]["sklearn"].update(score=.2), "Rossmann control"),
                (1, lambda r: r["sklearn_options"].update(tol=1e-10), "inputs or solver"),
                (2, lambda r: r.update(max_output_gap=-1.), "invalid default"),
                (2, lambda r: r["quality"]["sklearn"].update(score=1e6), "Taxi MAE"),
                (2, lambda r: r["source"].update(excluded_embargo=0), "inputs or solver"),
                (2, lambda r: r["trials"].reverse(), "engine order"),
                (2, lambda r: r["trials"][3]["rust"].pop("csr_conversion"), "missing CSR"),
                (2, lambda r: r["trials"][0]["sklearn"].update(warnings=["stopped"]), "warning")):
            bad = deepcopy(rows)
            edit(bad[i])
            self.validate(check, head, bad, reason)
        for row in rows:
            for t in row["trials"]:
                t["rust"]["extension_sha256"] = "a" * 64
        self.validate(check, head, rows, "different default comparison wheels")

    def test_sparse_refits_reproduce_holdout_scores_and_bound_prediction_differences(self):
        refs, rows = sparse_defaults.check(DATA / "parity-sparse-queries.jsonl", DATA / "parity-sparse-defaults.jsonl")
        head, *refits = audit.records((DATA / "parity-sparse-default-refits.jsonl").read_bytes())

        def check(path):
            sparse_defaults.check_refits(audit.records(path.read_bytes()), refs, rows)

        self.validate(check, head, refits)
        self.validate(check, dict(head, threads=True), refits, "environment")
        self.validate(check, head, refits[:-1], "count")
        for i, edit, reason in (
                (0, lambda r: r.update(reference="f" * 64), "MovieLens reference"),
                (1, lambda r: r.update(residual=.01), "independent solve"),
                (1, lambda r: r.update(solver="lsqr"), "default solver"),
                (1, lambda r: r["errors"].update(rust=.1), "independent Rust error"),
                (2, lambda r: r["errors"].update(sklearn=.01), "distances"),
                (2, lambda r: r["quality"]["sklearn"].update(sha256="f" * 64), "split or predictions"),
                (2, lambda r: r["zone_support"]["1000+"].update(rows=0), "Taxi bands"),
                (2, lambda r: r["zone_support"]["1–99"].update(over_minute=-1), "Taxi differences")):
            bad = deepcopy(refits)
            edit(bad[i])
            self.validate(check, head, bad, reason)

    def test_sparse_query_batches_match_the_previous_and_proposed_wheels(self):
        path = DATA / "parity-sparse-batches.jsonl"
        head, *rows = audit.records(path.read_bytes())
        check = sparse_batches.check
        builds = self.validate(check, head, rows)
        previous = audit.comparison(DATA / "parity-replay-previous.jsonl", "screen")[-1]
        with redirect_stdout(StringIO()):
            proposed = queries.check(DATA / "parity-synthetic-queries.jsonl")
        self.assertEqual(builds, dict(baseline=previous["rust"], rust=proposed["rust"]))
        self.assertEqual(head["counts"], dict(movies=128, rossmann=32, taxi=8))
        self.assertEqual([r["shape"][2] for r in rows], [20_000, 46_830, 707_156])
        for row in rows:
            for phase in ("fit", "predict", "conversion", "native"):
                self.assertFalse(audit.paired(row["trials"], phase, "rust", "baseline")[-1])
        self.validate(check, head, rows[:-1], "changed CSR batches")
        self.validate(check, dict(head, counts=dict(head["counts"], taxi=1)), rows, "changed CSR batches")
        self.validate(check, dict(head, worker="0" * 64), rows, "changed CSR batches")
        for edit, reason in (
                (lambda r: r.update(truth_sha256="0" * 64), "batch inputs"),
                (lambda r: r["options"].update(alpha=True), "batch inputs"),
                (lambda r: r["nnz"].reverse(), "batch inputs"),
                (lambda r: r["trials"].pop(), "missing paired round"),
                (lambda r: r["trials"].reverse(), "seeded engine order"),
                (lambda r: r["trials"][0]["rust"].update(prediction="e" * 64), "batch prediction"),
                (lambda r: r["trials"][1]["baseline"].update(extension_sha256="a" * 64), "mixed baseline"),
                (lambda r: r["trials"][2]["rust"].pop("native"), "missing sparse phase"),
                (lambda r: r["trials"][3]["rust"]["conversion"].update(extra_mib=-1), "phase RSS"),
                (lambda r: r["trials"][4]["baseline"]["predict"].update(cpu_median_ms=0), "phase times")):
            changed = deepcopy(rows)
            edit(changed[-1])
            self.validate(check, head, changed, reason)

    def test_component_controls(self):
        _, rows = audit.report.load([audit.FROZEN])
        sparse = audit.cost_cases("ridge", rows)[-1]
        checks = dict(output_error=1e-9, slope_residual=.0001, intercept_residual=1e-10,
                      reference_steps=17, gram_nnz=50000, reference_residual=1e-10)
        self.assertIn("owned_solve", audit.cost_checks("ridge", sparse, checks))
        with self.assertRaisesRegex(ValueError, "sparse solve"):
            audit.cost_checks("ridge", sparse, dict(checks, reference_residual=1e-3))
        with self.assertRaisesRegex(ValueError, "independent Ridge"):
            audit.cost_checks("ridge", sparse, dict(checks, output_error=float("nan")))
        for kind, bad, reason in (
                ("trees", dict(nodes=90, leaves=[2] * 32, depths=[1] * 32, training_partitions="a" * 64),
                 "topology"),
                ("labels", dict(classes=10, margins="b" * 64, block_errors={"512": 0}), "margins"),
                ("text", dict(classes=2, counts="c" * 64, empty_rows=0), "class count")):
            with self.assertRaisesRegex(ValueError, reason):
                audit.cost_checks(kind, audit.cost_cases(kind, rows)[0], bad)

    def test_clock_resolution_and_rss_controls(self):
        sample = dict(cpu_trials_ms=[1., 2., 3.], cpu_median_ms=2., trials_ms=[2., 3., 4.],
                      median_ms=3., baseline_mib=10., peak_mib=12., extra_mib=2.)
        audit.validate_phase(sample)
        noop = dict(sample, cpu_trials_ms=[0., 0., .001], cpu_median_ms=0.)
        audit.validate_phase(noop, noop=True)
        for bad in (noop, dict(sample, trials_ms=[2., 3., float("inf")]),
                    dict(sample, median_ms=2.), dict(sample, cpu_trials_ms=[1., 3.]),
                    dict(sample, cpu_trials_ms=[True, 2., 3.]), dict(sample, extra_mib=3.),
                    dict(sample, baseline_mib=-1.), dict(sample, baseline_mib=True, extra_mib=11.)):
            with self.assertRaises(ValueError):
                audit.validate_phase(bad)

    def test_fresh_memory_workers_require_matching_inputs_and_copies(self):
        head, *rows = audit.records((DATA / "parity-cold-rss.jsonl").read_bytes())
        builds = self.validate(cold.check, head, rows)
        with redirect_stdout(StringIO()):
            self.assertEqual(builds, snapshots.check(DATA / "parity-prepared-batches.jsonl"))
        self.assertEqual(audit.sha256("".join(r["inputs"] for r in rows).encode()).hexdigest(),
                         "a97ccc95960f24e14b7c70d271f6269a2548869df000a66ad7995e7ef5b03f6e")
        self.assertEqual([r["design"]["copy_bytes"] for r in rows],
                         [8 * 120 * (32901 // d) for d in (8, 2, 1)]
                         + [8 * 6 * (112433 // d) for d in (8, 2, 1)])
        self.validate(cold.check, dict(head, rounds=4), rows, "memory protocol")
        self.validate(cold.check, head, rows[:-1], "incomplete size")
        for edit, reason in (
                (lambda r: r["design"].update(output_bytes=0), "size or payload"),
                (lambda r: r.update(inputs="0" * 64), "full case"),
                (lambda r: r["outputs"].update(sklearn="f" * 64), "full case"),
                (lambda r: r["trials"].pop(), "paired round"),
                (lambda r: r["trials"][0]["sklearn"].update(output="f" * 64), "outputs"),
                (lambda r: r["trials"][2]["control"].update(extension_sha256="f" * 64), "mixed rust"),
                (lambda r: r["trials"][1]["control"]["copy"].update(peak_mib=0), "RSS"),
                (lambda r: r["trials"][2]["control"]["noop"].update(cpu_median_ms=-1), "phase times")):
            bad = deepcopy(rows)
            edit(bad[-1])
            self.validate(cold.check, head, bad, reason)

    def test_forest_phase_and_temporal_evidence(self):
        with redirect_stdout(StringIO()):
            audit.forest(DATA / "parity-isolation.jsonl")
            audit.forest(DATA / "parity-extra.jsonl")
            audit.roots(DATA / "parity-roots.json")
            audit.phases(DATA / "parity-hist-phases.jsonl")
            audit.phases(DATA / "parity-logistic-phases.jsonl")
            audit.time_controls(DATA / "parity-time-controls.jsonl")
            for kind in ("trees", "ridge", "text", "labels"):
                audit.binding_costs(DATA / f"parity-costs-{kind}.jsonl")

    def test_changed_records_are_rejected_offline(self):
        def changed(name, fn, edit, reason):
            h, *rows = map(json.loads, (DATA / f"parity-{name}.jsonl").read_bytes().splitlines())
            edit(rows)
            self.validate(fn, h, rows, reason)

        changed("isolation", audit.forest, lambda r: r[1]["trials"][3].update(bootstrap=True), "policy")
        changed("isolation", audit.forest, lambda r: r[0]["trials"][0].update(seed=False), "seed")
        changed("isolation", audit.forest, lambda r: r[0]["options"].update(bootstrap=1), "control")
        changed("isolation", audit.forest, lambda r: r[0]["controls"]["rust"].update(score=.5), "control")
        changed("isolation", audit.forest, lambda r: r[0]["trials"][0]["results"]["rust"].update(ap=True),
                "average precision")
        changed("isolation", audit.forest, lambda r: r.pop(), "missing forest")
        changed("extra", audit.forest, lambda r: r[0]["trials"][0]["results"]["rust"]["leaves"].pop(),
                "tree aggregates")
        changed("hist-phases", audit.phases, lambda r: r[0].update(state="different"), "tree profile")
        changed("logistic-phases", audit.phases, lambda r: r[-1].update(probabilities="0" * 64),
                "logistic profile")
        changed("logistic-phases", audit.phases, lambda r: r[2]["trials"][1].update(calls=10),
                "logistic profile")
        changed("costs-text", audit.binding_costs, lambda r: r[1].update(wrappers="b" * 64), "mixed")
        changed("costs-trees", audit.binding_costs, lambda r: r[2]["phases"].pop("copy_2"), "stages")
        changed("costs-ridge", audit.binding_costs, lambda r: r[0].update(output_bytes=32), "output size")
        changed("time-controls", audit.time_controls, lambda r: r[-1].update(embargo=0), "embargo")
        changed("time-controls", audit.time_controls, lambda r: r[1]["model"].update(worst=1000), "online")

    def test_control_identity_is_the_v9_candidate(self):
        _, frozen = audit.report.load([audit.FROZEN])
        old = next(r for r in frozen if r["name"] == "mnist" and r["tag"] == "pixels")
        row = deepcopy(old)
        row["quality"]["baseline"] = deepcopy(old["quality"]["rust"])
        row["trials"][0]["baseline"] = deepcopy(old["trials"][0]["rust"])
        audit.check_case(row, old)
        for error, change in (
            ("truth_sha256", lambda r: r.update(truth_sha256="f" * 64)),
            ("control", lambda r: r["quality"]["baseline"].update(score=0)),
            ("centers", lambda r: r["trials"][0]["baseline"].update(centers_sha256="f" * 64)),
            ("split", lambda r: r["source"].update(split="another day")),
            ("source metadata", lambda r: r["source"].update(shared_pca_ms=3.)),
            ("options", lambda r: r["options"].update(n_init=True)),
            ("scikit-learn gap", lambda r: r.update(max_output_gap=1.)),
            ("warning", lambda r: r["trials"][0]["rust"].update(warnings=["overflow"])),
        ):
            bad = deepcopy(row)
            change(bad)
            with self.assertRaisesRegex(ValueError, error):
                audit.check_case(bad, old)

    def test_wheel_comparison_checks_builds_controls_and_restart_order(self):
        header, frozen = audit.reference()
        header.update(baseline_revision="control", candidate_revision="pilot", check_ridge=False,
                      screen_sha256=audit.V9, runner_sha256=audit.recorder(), repeats=3, rounds=6)
        rng, rows = Random(42), []
        for ref in audit.controls("linear", frozen):
            row = deepcopy(ref)
            row["quality"]["baseline"] = row["quality"]["rust"]
            runs, = row["trials"]
            runs["baseline"] = dict(deepcopy(runs["rust"]), extension_sha256="a" * 64)
            for run in runs.values():
                for phase in ("fit", "predict"):
                    for clock in ("", "cpu_"):
                        run[phase][clock + "trials_ms"].append(run[phase][clock + "median_ms"])
            row["trials"] = [{e: runs[e] for e in order} for order in audit.recorded_orders(6, rng)]
            rows.append(row)

        def complete(path):
            return audit.wheel_comparison(path, "linear")

        def resume(path):
            return audit.comparison(path, "linear", partial=True)

        builds = self.validate(complete, header, rows)
        _, _, refs, resumed, observed = self.validate(resume, header, rows[:2])
        self.assertEqual(builds, observed)
        self.assertEqual(len(refs), 4)
        for row in rows[2:]:
            audit.validate_pairs(row["trials"], ("rust", "baseline", "sklearn"), resumed)
        self.assertEqual(rng.getstate(), resumed.getstate())
        self.validate(complete, header, rows[:-1], "complete linear")
        self.validate(resume, header, rows, "partial linear")
        self.validate(resume, header, rows[1:], "changed name")
        self.validate(complete, dict(header, threads=2), rows, "threads")
        self.validate(complete, dict(header, check_ridge=True), rows, "protocol")
        self.validate(complete, dict(header, candidate_revision="control"), rows, "protocol")
        for edit, reason in (
                (lambda r: r["trials"].reverse(), "seeded engine order"),
                (lambda r: r["quality"]["sklearn"].update(sha256="a" * 64), "sklearn control"),
                (lambda r: r["trials"][0]["rust"].update(extension_sha256="e" * 64), "mixed rust"),
                (lambda r: r["trials"][0]["rust"]["fit"].update(peak_mib=-1.), "RSS")):
            bad = deepcopy(rows)
            edit(bad[-1])
            self.validate(complete, header, bad, reason)
        for row in rows:
            for trial in row["trials"]:
                trial["baseline"]["wrapper_sha256"] = "e" * 64
        self.validate(complete, header, rows, "different pilot wrappers")

    def test_histogram_comparison_keeps_all_seven_controls(self):
        path = DATA / "parity-hist.jsonl"
        _, rows, refs, _, builds = audit.comparison(path, "hist")
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["name"] for r in rows if r["shape"][1] >= 128], ["har"])
        self.assertEqual([r["quality"]["rust"] for r in rows], [r["quality"]["rust"] for r in refs])
        self.assertEqual(builds["baseline"][1], builds["rust"][1])
        flags = [(r["name"], phase) for r in rows for phase in ("fit", "predict")
                 if audit.paired(r["trials"], phase, "rust", "baseline")[-1]]
        self.assertEqual(flags, [("fraud", "fit")])

    def test_matched_histogram_replay_and_both_phase_formats(self):
        path = DATA / "parity-hist-matched.jsonl"
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                         "99380c5dd2de07253162c9353d250791c0c31c30313502d3ea00198395fbc5c4")
        head, rows, refs, _, builds = audit.comparison(path, "hist")
        self.assertEqual(head["baseline_revision"], "85c6de7da7fe2351bf449a6364030f04fe6334f9")
        self.assertEqual(head["candidate_revision"], "3de8f2acc4b4a3d444b59891bf4ef8f23dc63fee")
        self.assertEqual([r["name"] for r in rows], list(audit.PILOTS["hist"]))
        self.assertEqual([r["quality"]["rust"] for r in rows], [r["quality"]["rust"] for r in refs])
        self.assertEqual([r["quality"]["rust"] for r in rows], [r["quality"]["baseline"] for r in rows])
        self.assertEqual(builds["baseline"][1], builds["rust"][1])
        self.assertEqual(builds["baseline"][1], "1be78f864d4564c12eed315a364ded56154ef2e2325e17ae5a77bf1f8ececd8b")
        self.assertEqual(builds["baseline"][0], "3b84ae8a6acde2b837a3a35ae6b0f042191baff0ed3a7342aa29e134b5188f67")
        self.assertEqual(builds["rust"][0], "7850ffaeb78b007e64d614800cdb68dcfa50a1cca36aa649b886640fb7ee2599")
        flags = [(r["name"], phase) for r in rows for phase in ("fit", "predict")
                 if audit.paired(r["trials"], phase, "rust", "baseline")[-1]]
        self.assertEqual(flags, [("bank", "predict")])
        for name, digest in (
                ("parity-hist-matched-phases.jsonl", "aa2ab52e563956f1a78c28c322a2909d40ce804f241a04935718177abb060183"),
                ("parity-hist-matched-legacy-phases.jsonl", "c98adb84bae3cae2c5e0e2509b5dfdfff798850d0e3d9d7f0b40d2963c8388da")):
            self.assertEqual(sha256((DATA / name).read_bytes()).hexdigest(), digest)
        with redirect_stdout(StringIO()):
            audit.phases(DATA / "parity-hist-matched-phases.jsonl")
            audit.legacy_histogram_phases(DATA / "parity-hist-matched-legacy-phases.jsonl")
        search_head, *search = audit.records((DATA / "parity-hist-matched-phases.jsonl").read_bytes())
        old_head, *legacy = audit.records((DATA / "parity-hist-matched-legacy-phases.jsonl").read_bytes())
        self.assertEqual(search_head["test"], old_head["test"])
        self.assertEqual(search_head["test"], "6fc178f0a97fdf55ac72c7905beca78a8940179960e4706afc82daca17e454b3")
        self.assertEqual([(r["name"], r["inputs"], r["options"], r["state"]) for r in search],
                         [(r["name"], r["inputs"], r["options"], r["state"]) for r in legacy])

    def test_matched_histogram_rejects_corrupted_records(self):
        head, *rows = audit.records((DATA / "parity-hist-matched.jsonl").read_bytes())
        def check(path):
            return audit.comparison(path, "hist")

        self.validate(check, head, rows[:-1], "complete hist")
        self.validate(check, dict(head, threads=2), rows, "threads")
        for edit in (
                lambda r: r[-1]["source"]["hashes"].update({"train.csv": "a" * 64}),
                lambda r: r[-1]["options"].update(max_bins=32),
                lambda r: r[-1]["quality"]["baseline"].update(score=0.),
                lambda r: r[-1]["quality"]["rust"].update(score=0.),
                lambda r: r[-1]["trials"].reverse(),
                lambda r: r[-1]["trials"][0]["rust"].update(extension_sha256="e" * 64),
                lambda r: r[-1]["trials"][0]["rust"]["fit"].update(cpu_median_ms=-1.)):
            bad = deepcopy(rows)
            edit(bad)
            self.validate(check, head, bad, "")
        for filename, fn, edit in (
                ("parity-hist-matched-phases.jsonl", audit.phases,
                 lambda r: r[0].update(state="0" * 64)),
                ("parity-hist-matched-legacy-phases.jsonl", audit.legacy_histogram_phases,
                 lambda r: r[0].update(inputs="0" * 64))):
            h, *data = audit.records((DATA / filename).read_bytes())
            edit(data)
            self.validate(fn, h, data, "")

    def test_risk_study_keeps_probabilities_steps_and_pilot_builds(self):
        host, rows, refs, _, builds = audit.comparison(DATA / "parity-linear.jsonl", "linear")
        other = audit.comparison(DATA / "parity-hist.jsonl", "hist")
        self.assertEqual((host, builds), (other[0], other[-1]))
        self.assertEqual([r["name"] for r in rows], ["fraud", "ieee", "bank", "credit"])
        for row, ref in zip(rows, refs, strict=True):
            self.assertEqual(row["quality"]["rust"], ref["quality"]["rust"])
            self.assertFalse(audit.axes(row, "sklearn")[0])
            for trial in row["trials"]:
                for e in audit.report.ENGINES:
                    oracle = "sklearn" if e == "sklearn" else "rust"
                    self.assertEqual(trial[e]["iterations"], ref["trials"][0][oracle]["iterations"])
        self.assertEqual([sum(t["rust"][phase][k] < t["baseline"][phase][k]
                              for row in rows for t in row["trials"])
                          for phase in ("fit", "predict") for k in ("cpu_median_ms", "median_ms")],
                         [17, 16, 11, 7])

    def test_short_logistic_batches_cover_all_subject_folds(self):
        head, *trials = audit.records((DATA / "parity-veterans.jsonl").read_bytes())
        check = veterans.check
        builds = self.validate(check, head, trials)
        self.assertEqual(builds, audit.comparison(DATA / "parity-hist.jsonl", "hist")[-1])
        self.validate(check, dict(head, counts=dict(head["counts"], fit=1)), trials, "batch protocol")
        self.validate(check, head, trials[:-1], "paired round")
        self.validate(check, head, trials[::-1], "seeded engine order")
        for edit, reason in (
                (lambda r: r["rust"].update(extension_sha256="a" * 64), "mixed rust"),
                (lambda r: r["baseline"]["folds"].pop("fold3"), "reordered folds"),
                (lambda r: r["rust"]["folds"]["fold1"].update(steps=7), "fold control"),
                (lambda r: r["sklearn"]["folds"]["fold5"].update(prediction="0" * 64), "fold control"),
                (lambda r: r["rust"]["folds"]["fold2"]["phases"].pop("owned"), "missing logistic phase"),
                (lambda r: r["rust"]["folds"]["fold3"]["phases"]["fit"].update(peak_mib=0), "RSS")):
            bad = deepcopy(trials)
            edit(bad[-1])
            self.validate(check, head, bad, reason)

    def test_reversed_pairs_and_regressions(self):
        def trial(cpu, wall):
            return dict(call=dict(cpu_median_ms=cpu, median_ms=wall, peak_mib=10, extra_mib=1))

        for slower, cpu, wall, expected in ((5, 1.06, 1.06, True), (4, 1.06, 1.06, False),
                                             (6, 1.05, 1.06, False), (6, 1.06, 1.05, False),
                                             (6, 1.06, 1.02, False), (6, 1.02, 1.06, False)):
            trials = []
            for i in range(6):
                row = dict(old=trial(1, 1), new=trial(cpu, wall) if i < slower else trial(.9, .9))
                trials.append(dict(reversed(row.items())) if i % 2 else row)
            audit.validate_pairs(trials, ("old", "new"))
            self.assertEqual(audit.paired(trials, "call", "new", "old")[-1], expected)
            with self.assertRaisesRegex(ValueError, "reversed"):
                audit.validate_pairs(trials[:5] + [trials[0]], ("old", "new"))
            with self.assertRaisesRegex(ValueError, "missing"):
                audit.validate_pairs(trials[:4], ("old", "new"))
        # CPU costs have median 1.1, but the median CPU speedup exceeds
        # one. Five slower elapsed calls suffice for the consistency test.
        trials = [dict(old=trial(1, 1), new=trial(cpu, 1.2 if i else .9))
                  for i, cpu in enumerate([.5] * 3 + [1.7] * 3)]
        self.assertTrue(audit.paired(trials, "call", "new", "old")[-1])


if __name__ == "__main__":
    unittest.main()
