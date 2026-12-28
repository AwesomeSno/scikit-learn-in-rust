# Replaying the 71 BenchAtlas cases

[Frozen v9 comparison](benchatlas-v9/README.md) ·
[Results by case](parity-replay.md) ·
[Estimator changes](iteration-parity.md) ·
[Paired studies](iteration-costs.md) ·
[Tracking issue](https://github.com/dmoliveira/scikit-learn-in-rust/issues/751)

## What repeated?

**17 of 71 cases** matched or beat scikit-learn's primary score, fit
faster, predicted faster and used less peak memory in all three
screens. The [proposed build](parity-replay-proposed.jsonl) passed all
four on 22 cases in its own run. It fell short of every provisional
target. Timing varied substantially even for the unchanged control.

| Criterion vs scikit-learn | v9 | Previous | Proposed | Same cases in all three | Target per screen |
|---|---:|---:|---:|---:|---:|
| Equal or better primary score | 58 | 58 | 58 | 58 | 68 |
| Lower fit elapsed time | 47 | 42 | 41 | 30 | 64 |
| Lower prediction elapsed time | 51 | 45 | 45 | 36 | 64 |
| Lower worker peak RSS | 64 | 65 | 63 | 62 | 68 |
| All four on one case | 31 | 28 | 22 | 17 | 57 |

The 17 recurring wins covered [nine datasets](parity-replay.md#coverage-by-dataset).
All recorded cases passed each time on four of them: Amazon, Breast
Cancer, Electricity and MolHIV. The two Electricity streams share CPU
time between updates and predictions. Of the remaining 15 recurring
wins, all used less CPU in both phases across all three screens, and
12 also retained primary quality before rounding.

Both replays used ordinary arrays. The previous and proposed Rust
implementations reproduced the v9 candidate's prediction hashes and
quality records on all 71 cases. The [13 primary score gaps](parity-replay.md#persistent-quality-gaps)
stayed the same: five for logistic regression, five for Extra Trees
and three for Isolation Forest. Two of those three were different
AnnThyroid splits and the third was on Shuttle. The screen kept the
original TF-IDF recipe for SciFact.

### How stable were the timings?

Compared with v9, the proposed build [gained three joint wins and
lost twelve](parity-replay.md#changes-in-joint-wins). Compared with
the previous build it gained three and lost nine. Every transition
involved elapsed time. Even the [unchanged Rust control](parity-replay.md#repeating-the-unchanged-rust-control)
switched rank against scikit-learn on 11 fits and 12 predictions
between replays. It gained three joint wins and lost three. A single
round cannot isolate the effect of a code change.

Of the 69 batch cases, the proposed Rust build used less process CPU
on 51 fits and 53 predictions. [Eleven fits and eleven predictions](parity-replay.md#persistently-slower-phases)
were slower on both clocks in all three screens. The largest recurring
fit gaps by CPU in the proposed run were HAR and Fraud histogram
boosting and IEEE-CIS logistic regression. For prediction they were
Taxi Ridge, Santander logistic regression and MNIST pixel K-means.

Five fits and two predictions [reached 10× in every screen](parity-replay.md#speedups-with-matching-explicit-options)
on both clocks while retaining six-decimal quality. Removing the two
high-precision Ridge comparisons left three fits (Isolation Forest on
AnnThyroid split 44 and Shuttle splits 43 and 44) and two predictions
(Breast Cancer Extra Trees and Energy Ridge fold 1). All five also
retained unrounded quality. No phase with matching explicit options
reached 100× in every screen. The [default Taxi study](iteration-sparse.md#default-ridge-solvers)
tests this threshold separately.

### Numerical checks

Across the five Energy folds and M5, the largest absolute Rust
prediction difference from augmented least squares was `3.02e-10`.
On Rossmann and Taxi the largest difference from the independent
sparse solve was `5.25e-10` to three significant figures. The two Rust
builds in each replay agreed exactly on all eight solves.

RidgeClassifier predictions matched on all **70,603 queries**.
We checked the decision values separately. Across the eight
[multiclass cases](iteration-costs.md#ridge-classification), there were
2,244,120 values per engine: ten per CIFAR and Fashion-MNIST query,
50 per ESC query and 40 per Arxiv query. The maximum difference
from the rebuilt Rust control was zero in both replays.

### Memory

Five logistic regression cases and the IMDb MultinomialNB case had a
[higher worker peak in every screen](parity-replay.md#persistent-memory-gaps).
For Santander, Rust's worker peak exceeded scikit-learn's by
187.94 / 186.78 / 187.56 MiB in v9, previous and proposed. In the
proposed run the increase during training was 252.59 MiB in Rust and
10.78 MiB in scikit-learn. A dense float64 copy of the 160,000 × 200
matrix takes 244.14 MiB. Across all three screens, 31 batch cases had
a lower worker peak yet added more RSS during fit, and 50 showed that
pattern during prediction.

CoverType shows why we keep both measurements. The proposed Rust
worker peaked 130.36 MiB higher even though the increase from its
own starting RSS during training was 20.56 MiB smaller. Sampling
can miss short-lived peaks. The [training-copy pilots](logistic-snapshot.md)
and [fresh-process experiments](iteration-costs.md#fresh-workers-at-three-sizes)
examine allocation costs separately.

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
range of 1.005–1.117. The medians were 2.754 and 2.629 in the previous
and proposed runs. The ratio exceeded two on 0, 17 and 14 of those 23
fits respectively. A larger ratio means that more time passed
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
against default solver settings. These are the only two cases with
different explicit estimator options between engines. We therefore
repeat the phase counts on the other 67 batch cases, with and without
rounding the primary score. Matching options still allow differences
in internal algorithms and library defaults. A [separate paired study](iteration-sparse.md#default-ridge-solvers)
uses scikit-learn defaults on MovieLens, Rossmann and Taxi. The
default Taxi fit cleared 100× on both median clocks. Projecting one
fit plus 100 full predictions reduced that advantage to 7.17× CPU
and 8.70× elapsed.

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

## Which changes did the paired trials support?

For a promotion decision, we used six rounds and three timed calls
per phase. Each shuffled order was reversed in the following round.
We flagged a regression when `100 × (new / old − 1)` had a median
above 5% on both clocks and at least five of the six pairs were
slower on either clock. We calculated changes within rounds. Taking
the reciprocal of a median speedup can give a different result.

| Change | Decision and evidence |
|---|---|
| [Owned inputs](iteration-parity.md#retesting-short-queries-on-the-proposed-release) | Keep reuse explicit. Preparing for just one Rossmann prediction cost 8.38% more CPU in longer batches. Preparing once for ten predictions saved CPU in all six MovieLens and Rossmann pairs. |
| [Ordinary CSR inputs](iteration-sparse.md#repeated-queries-on-the-real-matrices) | Keep the existing conversion. The initial Rossmann fit and prediction slowdowns did not repeat in longer batches. |
| [Two-indicator Ridge](iteration-sparse.md#longer-batches) | Keep the pilot separate. MovieLens fit CPU improved 24.65× over prior Rust, but prediction took 2.36% more CPU and 42.09% more elapsed time. |
| [Short-row Lloyd products](iteration-costs.md#longer-digits-calls) | Keep the previous implementation. Predictions regressed on Digits seeds 43 and 44 in longer batches. |
| [Serial gradient reuse](iteration-costs.md#short-logistic-fits-on-veterans) | Keep the previous implementation. Veterans fold 4 predictions regressed. The four risk datasets retained their ranking gaps. |
| [Histogram derivative gathers](iteration-costs.md#histogram-boosting-gathering-derivatives-once) | Keep the previous implementation. Fraud crossed the fit regression threshold even though it could not use the new loop. |

These experiments inform specific decisions. They do not assign
causes to changes in the single-round screens.

## Reproduction

Check the archived recordings and rebuild the [case ledger](parity-replay.md)
using only the standard library. The last command checks the report
against the committed Markdown and tests rejection of changed builds,
settings, clock readings and partial runs.

```sh
python3 -SB benchmarks/benchatlas_parity_report.py screen docs/research/parity-replay-proposed.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py replays \
  docs/research/parity-replay-previous.jsonl docs/research/parity-replay-proposed.jsonl
python3 -SB -m unittest discover -s benchmarks -p 'test_benchatlas*.py'
```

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
