# Replaying the 71 BenchAtlas cases

[Frozen v9 comparison](benchatlas-v9/README.md) ·
[Estimator changes](iteration-parity.md) ·
[Paired studies](iteration-costs.md) ·
[Tracking issue](https://github.com/dmoliveira/scikit-learn-in-rust/issues/751)

## How to read a screen

The unit is one dataset, estimator and variant. The 71 cases cover 36
datasets. Folds, representations and random seeds count separately.
These observations share data and cannot be treated as 71 independent
samples of estimator performance.

We also count a dataset once if at least one of its cases passes, and
separately if every one of its cases passes. For example, the five
Energy folds count as five cases but only one dataset. For a result
to persist across screens, we first require the same case to pass each
time. A win on a different fold in each screen does not qualify.

Each case compares Rust with scikit-learn 1.10.0 on four criteria:

1. Equal or better primary quality in the metric's own direction,
   rounded to six decimals.
2. Lower elapsed time for a public fit.
3. Lower elapsed time for the full test batch.
4. Lower sampled worker peak RSS, taking the larger phase peak.

Costs use unrounded values. A joint win requires all four on the same
case. Provisional targets of 95%, 90%, 90%, 95% and 80% respectively
require 68, 64, 64, 68 and 57 cases. They are research goals.

**A tie depends on precision.** On v9, Rust scored higher on 14
cases, tied on 44 and scored lower on 13 after accounting for metric
direction and rounding to six decimals. At eight decimals those
counts were 15 / 42 / 14. With the stored scores at full precision
they were 21 / 29 / 21. All eight additional losses were Ridge errors
that differed by less than `6e-8` in their respective units. MovieLens
had the largest of those differences. No rounding rule can tell us
whether a difference matters to someone using the model.

The order of the three workers is fixed per case by the v9 seed.
Each fresh worker uses one thread. It samples RSS in a warm-up and
runs two timed calls per phase. The timing includes public input
conversion. Imports, shared preprocessing and scoring are outside it.
Process CPU time provides a second clock. The two interleaved
Electricity cases have one CPU interval per stream and separate
elapsed times for predictions and updates. Phase CPU and RSS
increase counts therefore cover 69 cases. The starting RSS of each
phase includes retained allocations from earlier work.

We also count joint wins under two stricter rules on those 69 batch
cases. First require lower process CPU time as well as lower elapsed
time for **both** phases. Then compare the unrounded primary scores.
These checks show how many wins depend on clock choice or rounding.
The four original requirements and their targets stay fixed.

One round can detect a changed split or prediction. The host
experienced heavy load, swap pressure and intermittent pauses reading
data. Timing differences can reflect contention. Use the six-round
paired studies to evaluate specific optimizations. The two screens
below were run separately and cannot be pooled into matched pairs.

To gauge the size of the delays, we fixed a group of 23 scikit-learn
fits that took at least 50 ms of CPU in v9. We keep that group in both
replays, even when a later CPU time falls below the cutoff. The ratio
of elapsed to process CPU time had a median of 1.014 in v9, with a
range of 1.005–1.117. A larger ratio means that more time passed
while the worker was off CPU. It cannot identify a cause. We use
the recorded times without correcting them by this ratio.

### Counting speedups

For the 69 batch workloads, we also check the proposed **10× and
100×** thresholds. The same case must retain primary quality and
reach the factor against scikit-learn on both CPU and elapsed time
for the named phase. The ledger reports how many cases qualify
separately for training and prediction, and which counts persist
across runs. A fast fit can come with a slow prediction.

As a separate projection, take one fit plus 1, 10 or 100 times the
median full-batch prediction time. Count cases that retain primary
quality and have a lower projected total on both clocks. Apply the
10× and 100× thresholds to those same totals as well. This uses
ordinary arrays and assumes fixed costs. It excludes shared data
preparation and interleaved updates and places no restriction on
memory. The [measured reuse workflows](iteration-parity.md#when-does-reuse-help)
time a different operation: a fresh snapshot followed by one or ten
predictions with a model fitted outside the interval.

The sparse controls retain the historical tolerances: scikit-learn
uses LSQR at `1e-10` for Rossmann and `sparse_cg` at `1e-12` with up
to 2,000 iterations for Taxi. These high-precision comparisons were
designed to check solution accuracy. They cannot establish speedups
against default solver settings. The [MovieLens experiment](iteration-sparse.md)
includes both default and tighter scikit-learn settings.

## Which source revisions were compared?

Both replays use the same rebuilt Rust control, `19ceb163`. Its
estimator, Python, binding and build sources match the v9 candidate
`c0b779a6`. It has the same Python wrapper digest, but a different
native binary digest. The original v9 baseline `fdfa4413` was an
earlier implementation. Comparisons across screens use scikit-learn
as the fixed reference.

The first replay uses the estimators in `d5d955f8`, recorded as
`34461f27` plus a patch with SHA-256
`0ad2373220ea1806ce17f7b216966f21fc8c3485c1673b9c30ec334e765aa62a`.
The second uses `7260e4da`, with the opt-in metrics and owned inputs.
Both replays use the ordinary array interface. They exclude the
experimental Lloyd, gradient, histogram and sparse-pair changes.
See the [build identities](iteration-costs.md#reproduction).

The [original v6 cases](benchatlas-v6/screen.jsonl) in issues
[#688](https://github.com/dmoliveira/scikit-learn-in-rust/issues/688)
and [#689](https://github.com/dmoliveira/scikit-learn-in-rust/issues/689)
also match v9. For the five K-means cases and HAR logistic regression,
the [offline test](../../benchmarks/test_benchatlas_parity.py) compares
both engines' inputs, settings, scores, prediction hashes, warnings and
fit diagnostics after excluding timings, RSS and build identities.

The original recorder and scorer remain available. Relative to the
frozen v9 runner sources, only the full replay's version selection
changed. The new recordings carry format version 10. The
[validator](../../benchmarks/benchatlas_parity_report.py) pins the v9
file digest and checks the inputs, held-out targets, source metadata,
settings, worker identities, warnings, model diagnostics, execution
order, clock readings and RSS. Only the duration of the shared PCA
transform may vary in the source metadata. The prior v9 candidate
provides the expected results for the new Rust control. The six dense
and two sparse independent Ridge checks still apply.

The [previous-build recording](parity-replay-previous.jsonl) stopped
after case 52, MNIST pixels. We recovered those complete cases byte
for byte and restarted with case 53, MNIST PCA32. The SHA-256 of the
header and first 52 rows, including their line endings, is
`b810653a6bdcf200643ef6850699c84b1e76fc481a4371a55cebfde100035052`.
The [offline tests](../../benchmarks/test_benchatlas_parity.py)
check the prefix and the next 19 engine orders.

## Reproduction

Follow the [v9 environment and release build instructions](benchatlas-v9/README.md#measure-the-wheels).
Use three separate installations, all with checked-hash bytecode:
`CONTROL` for `19ceb163`, `OLD` for `d5d955f8` and `NEW` for
`7260e4da`. Use the benchmark scripts from this branch. Set `ATLAS`
to the verified dataset checkout, and `OUT` and `SCRATCH` to fresh
directories on private research storage.

```sh
export TMPDIR="$SCRATCH"
screen() {
  PYTHONPATH="$1" python -B benchmarks/benchatlas.py "$ATLAS" --suite local \
    --tol 1e-4 --three-way --baseline "$CONTROL" --check-bytecode --check-ridge \
    --rounds 1 --repeats 2 --old-revision 19ceb1634f6d590695d2fc98608a6b8229e14ae7 \
    --new-revision "$2" --verify-screen docs/research/benchatlas-v9/screen.jsonl \
    --output "$OUT/$3.jsonl"
  python3 -SB benchmarks/benchatlas_parity_report.py screen "$OUT/$3.jsonl"
}
screen "$OLD" d5d955f8f458515eabdf710c1f82b8cc32af4a29 before
screen "$NEW" 7260e4da8bec958f2b3863d7f3135fd446e73636 after
python3 -SB benchmarks/benchatlas_parity_report.py replays "$OUT/before.jsonl" "$OUT/after.jsonl"
python3 -SB benchmarks/benchatlas_report.py "$OUT/after.jsonl" \
  --csv "$OUT/after.csv" > "$OUT/after.md"
```

The last command exports 213 worker summaries. The JSONL retains the
individual calls. In the single-run report, “old Rust” is the rebuilt
v9 control. In the cross-screen comparison, “Previous” refers to the
candidate in the first replay.

For a stopped run, use the same installations and a new output file.
Only a closed prefix with complete, newline-terminated case records
is eligible. The [recovery script](../../benchmarks/benchatlas_parity_resume.py)
checks the environment and replays the seed before restarting the
first unfinished case. For example:

```sh
PYTHONPATH="$OLD" python -B benchmarks/benchatlas_parity_resume.py \
  "$ATLAS" screen "$OUT/before.jsonl" --baseline "$CONTROL" \
  --output "$OUT/before-resumed.jsonl"
```
