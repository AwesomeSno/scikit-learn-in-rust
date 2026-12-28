# Where does one fit or prediction spend its time?

[Earlier controls](iteration-costs.md) · [Frozen splits](benchatlas-v9/README.md)
· [Offline report](../../benchmarks/benchatlas_component_report.py)

On 27 frozen splits, the main costs depended on the estimator:
evaluating the logistic objective and gradient, searching for tree
splits, accumulating 20-class text scores and copying the large binary
text matrix. All public and native responses reproduced the v9 hashes
on 668,058 query rows. These profiles guide the next experiments;
they measure no change in production speed.

## How to read the measurements

Each of the 27 splits has two independent workers: the installed Python
package and a Rust release test with extra clocks. Both use one compute
thread and three timed calls after warm-up. Each public phase runs once
before timing. The Rust test first builds a reference model; the text
test also warms up its separate two-pass replay. Public predictions include conversion.
Native fit and prediction start from owned inputs. Timers nested in a
fit overlap the fit timer. A control that runs separately can take longer
than an entire call in a different process. Do not add or subtract
these medians to estimate another stage.

Times are in milliseconds. Timing pairs give **process CPU / elapsed**,
with the median taken separately on each clock.
The Apple M5 Pro was busy and the two studies could overlap. Pauses
can make elapsed time particularly variable. The [report](#reproduction)
gives both ranges and full per-phase memory measurements. This
is a cost breakdown on one host. A release decision requires separate
reversed-order trials against a baseline.

The Python worker samples RSS during warm-up at 0.5 ms intervals and
once when the call returns. It stops the sampler before timing. An
increase is relative to that phase's starting RSS. Short allocations
can escape sampling, and later calls may reuse pages. The process
high-water mark includes setup and diagnostic calls such as `apply`.

## Logistic line search

[Python calls and wrapper controls](parity-components-linear.jsonl) ·
[Individual evaluations and searches](parity-native-linear.jsonl)

**Rejected trials explain part of the training cost.** Across one fit
per split there were 651 evaluations: 16 initial, 592 accepted and 43
rejected. The same sequence repeated in all three fits. On Fraud, HAR
and IEEE-CIS the rejected evaluations took 13.3%, 11.1% and 9.2% of
fit CPU respectively, using median within-fit fractions. Santander,
Porto and all five Veterans folds rejected none. Reducing the work per
evaluation could help both groups. The [paired gradient
experiment](iteration-costs.md#single-thread-gradients-on-the-risk-datasets)
shows why a faster inner loop still needs public-call controls.

The table uses the mean evaluation cost within each fit, then takes
the median over fits. Query covers the native probability pass.
The last column gives the median share of fit CPU spent evaluating
the objective and gradient, including accepted and rejected trials.

| Split | Steps / calls / rejected | Per evaluation | Rejected evaluations | Query | Evaluation share |
|---|---:|---:|---:|---:|---:|
| Cancer | 20 / 21 / 0 | 0.015 / 0.017 | 0 / 0 | 0.004 / 0.003 | 77.67% |
| Bank | 12 / 13 / 0 | 1.506 / 10.934 | 0 / 0 | 0.337 / 2.924 | 95.92% |
| Fraud | 18 / 22 / 3 | 6.643 / 17.629 | 19.860 / 45.408 | 0.912 / 11.336 | 97.86% |
| HAR | 123 / 140 / 16 | 8.664 / 14.604 | 137.006 / 241.027 | 2.593 / 5.994 | 98.45% |
| CoverType | 188 / 198 / 9 | 82.697 / 152.896 | 740.344 / 1138.228 | 17.745 / 34.029 | 99.90% |
| Adult | 30 / 34 / 3 | 2.376 / 13.848 | 7.343 / 42.753 | 0.672 / 4.715 | 97.90% |
| Veterans 1 | 8 / 9 / 0 | 0.406 / 4.287 | 0 / 0 | 0.004 / 0.003 | 94.43% |
| Veterans 2 | 8 / 9 / 0 | 0.416 / 2.174 | 0 / 0 | 0.006 / 0.005 | 93.80% |
| Veterans 3 | 8 / 9 / 0 | 0.430 / 2.327 | 0 / 0 | 0.004 / 0.004 | 93.34% |
| Veterans 4 | 8 / 9 / 0 | 0.438 / 7.259 | 0 / 0 | 0.006 / 0.004 | 94.35% |
| Veterans 5 | 8 / 9 / 0 | 0.422 / 6.010 | 0 / 0 | 0.004 / 0.002 | 93.27% |
| Credit | 20 / 21 / 0 | 6.865 / 16.116 | 0 / 0 | 0.846 / 4.388 | 97.85% |
| IEEE-CIS | 108 / 120 / 11 | 14.862 / 37.248 | 165.401 / 414.495 | 2.575 / 18.602 | 99.49% |
| Porto | 14 / 15 / 0 | 19.282 / 31.009 | 0 / 0 | 2.948 / 5.073 | 97.10% |
| Santander | 8 / 9 / 0 | 16.974 / 17.484 | 0 / 0 | 2.747 / 2.761 | 95.37% |
| Olist | 11 / 13 / 1 | 2.317 / 6.581 | 2.344 / 3.973 | 0.200 / 0.196 | 96.62% |

For binary IEEE-CIS the inclusive searches took 1770.3 / 4444.6 ms
of a native fit lasting 1797.8 / 4488.7 ms. Mean CPU per evaluation
ranged from 14.845 to 15.024 ms. For six-class HAR, searches took
1206.6 / 2036.8 ms, the fit took 1232.1 / 2073.2 ms and evaluation
CPU averaged 8.446–8.772 ms. Seven-class CoverType matched the v9
probabilities and 188 steps, including nine rejected evaluations.
This successful replay leaves the [earlier failed attempt](iteration-costs.md#logistic-regression)
unexplained. All repeated native fits matched the warm-up weights,
intercepts, class order, step count and stopping reason.

L-BFGS evaluates the objective and gradient once at the initial weights.
Each search then tries up to 50 step lengths. A successful search accepts
only the last trial. If it stalls, all evaluated trials were rejected.
The [timer](../../src/profile/logistic.rs) records the exclusive end
index in `calls`, the acceptance flag and the duration of the entire
search. `calls[0]` precedes all searches. The search time includes
trial construction, objective and gradient evaluations, and the
acceptance checks. The direction calculation is outside this interval.
The rejected time is the sum of measured rejected calls within a fit.

The training input control validates the matrix and copies it into
Rust. Label encoding runs separately. For the query wrapper we use
the model's normal blocking, validation, ownership transfer and
assembly code with a callback that returns zeroes of the expected
shape. The native probability timer runs the real binary or
multiclass calculation on the complete owned query. On the small
Veterans folds, see also the [512-call batches](iteration-costs.md#short-logistic-fits-on-veterans).

| Split | Public fit | Public query | Train input | Labels | Query wrapper | Fit / query RSS increase (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Fraud | 152.667 / 262.142 | 2.154 / 7.161 | 2.253 / 2.190 | 3.831 / 5.529 | 0.399 / 0.398 | 67.75 / 5.09 |
| HAR | 1380.132 / 2049.649 | 4.092 / 22.136 | 1.783 / 3.823 | 0.164 / 0.166 | 0.791 / 1.246 | 33.19 / 4.48 |
| CoverType | 16764.746 / 25801.941 | 20.478 / 99.332 | 8.023 / 10.576 | 13.481 / 18.553 | 1.847 / 4.677 | 207.83 / 59.81 |
| Adult | 83.878 / 367.616 | 2.030 / 10.325 | 1.235 / 2.241 | 0.649 / 0.647 | 0.493 / 1.216 | 29.05 / 5.34 |
| IEEE-CIS | 1791.396 / 5476.528 | 4.949 / 10.510 | 5.409 / 11.368 | 9.957 / 34.415 | 1.701 / 2.143 | 143.08 / 5.72 |
| Porto | 325.150 / 413.332 | 6.840 / 8.877 | 9.121 / 9.999 | 9.594 / 10.283 | 2.364 / 2.448 | 224.34 / 5.25 |
| Santander | 181.610 / 482.797 | 7.619 / 87.079 | 6.584 / 22.313 | 2.969 / 2.965 | 2.781 / 4.986 | 408.20 / 4.39 |
| Olist | 33.932 / 133.972 | 0.386 / 2.258 | 0.513 / 0.512 | 1.150 / 1.212 | 0.088 / 0.087 | 22.94 / 2.73 |

Santander's fit added 408.20 MiB and its worker peaked at 653.12 MiB.
The [training memory investigation](logistic-snapshot.md) remains
open. The public query took 87.079 ms elapsed for 7.619 ms of CPU.
That gap makes a latency comparison across these workers unreliable.

## Extra Trees

[Public calls, memory and leaf assignments](parity-components-extra.jsonl) ·
[Native tree construction](parity-native-extra.jsonl)

**Start with split search on Bike, Housing and Bank.** In the three
instrumented fits per case, search occupied 69–74%, 84–87% and 86–88%
of elapsed time respectively. The median share of intervals in which
node storage grew was below 0.5% for each. A tree with few nodes can
still spend considerable time scanning large subsets: Fraud has only
17,696 nodes but more than a billion row visits across both scans.

| Holdout | Public fit | Public query | Native fit | Fit / query RSS increase (MiB) | Worker peak (MiB) |
|---|---:|---:|---:|---:|---:|
| Cancer | 2.90 / 2.88 | 0.105 / 0.103 | 3.32 / 6.23 | 1.53 / 0.11 | 119.64 |
| Concrete | 37.51 / 38.09 | 0.468 / 0.499 | 36.55 / 43.11 | 2.52 / 0.09 | 121.47 |
| Bike | 338.60 / 345.25 | 4.645 / 4.694 | 347.60 / 645.36 | 17.67 / 0.19 | 159.03 |
| Housing | 926.47 / 939.54 | 12.22 / 12.78 | 953.67 / 1569.93 | 18.50 / 0.19 | 161.11 |
| Bank | 973.77 / 1004.16 | 15.97 / 16.15 | 1153.18 / 1964.37 | 23.05 / 3.64 | 187.95 |
| Fraud | 2942.51 / 4057.26 | 81.50 / 84.07 | 2794.61 / 5862.16 | 70.42 / 13.23 | 451.83 |
| HAR | 980.54 / 1501.78 | 23.92 / 110.13 | 690.74 / 1251.25 | 35.00 / 12.95 | 215.94 |
| ECG | 11.99 / 23.15 | 9.84 / 19.12 | 7.93 / 9.53 | 1.80 / 5.00 | 129.25 |
| MolHIV | 1151.19 / 2819.12 | 7.42 / 17.70 | 1040.24 / 2603.57 | 34.14 / 3.97 | 215.42 |

The 32 trees in each forest have depth limit 16 and use the seed
sequence from `random_state=42`. The layout control repeats the
binding's column-major copy before the native fit. This took 0.095,
0.281 and 6.813 ms CPU on Bike, Housing and Bank. Search includes
the draws, range scans, candidate scans and loss comparisons in
`best_split`. A known constant can skip both scans; a newly discovered
constant incurs a range scan. The final in-place partition of the
winning feature runs outside search. Row visits count repeated
accesses across nodes, features and trees. Search share is the
median of three within-fit fractions.

| Split | Nodes | Range / threshold scans | Row visits (millions), range / threshold | Search share | Stats / storage (elapsed ms) | Growths |
|---|---:|---:|---:|---:|---:|---:|
| Cancer | 3,606 | 8,935 / 8,935 | 0.49 / 0.49 | 75.1% | 0.14 / 0.15 | 194 |
| Concrete | 47,612 | 150,153 / 132,158 | 2.31 / 2.23 | 77.0% | 1.12 / 1.91 | 320 |
| Bike | 272,038 | 422,459 / 244,130 | 30.08 / 27.18 | 69.5% | 10.53 / 17.31 | 411 |
| Housing | 293,462 | 1,252,332 / 1,218,267 | 83.57 / 81.17 | 86.7% | 8.20 / 33.75 | 408 |
| Bank | 109,224 | 631,544 / 368,238 | 151.19 / 125.23 | 87.2% | 5.13 / 8.11 | 354 |
| Fraud | 17,696 | 44,168 / 44,160 | 525.34 / 525.34 | 80.1% | 2.45 / 6.54 | 276 |
| HAR | 42,016 | 484,085 / 482,816 | 62.21 / 62.18 | 91.5% | 3.32 / 7.44 | 317 |
| ECG | 3,624 | 19,756 / 19,756 | 1.11 / 1.11 | 61.0% | 0.13 / 0.16 | 193 |
| MolHIV | 24,024 | 147,793 / 83,691 | 261.75 / 165.26 | 91.1% | 2.81 / 3.56 | 288 |

Per-node timers use elapsed time only. `stats_ns` covers the initial
statistics buffer per node. `storage_ns` includes constructing each
leaf value or updating split importance, appending a node and any
growth of the vector. `growth_ns` is the subset of those intervals
where capacity changed. These intervals include the cost of reading
the clock and are broader than allocator time. They exclude the
scratch arrays created once per tree.

All 864 refitted trees matched their warm-up counterparts node by
node: feature, threshold bits, missing direction, child link and leaf
values. The wheel and native test agreed on 10,766,720 training leaf
IDs and reproduced the nine v9 prediction digests. For example, Bike
MAE stayed at 71.515774, Housing RMSE at 56,490.403819 and Bank
average precision at 0.428640. The [four- and eight-row prediction
study](forest-lanes.md) on the same holdouts found lower CPU for
eight rows in 51/54 pairs versus four but lower elapsed time in
42/54. We kept that traversal.

## Sparse text

[Python conversion and RSS](parity-components-nb.jsonl) ·
[Native counts and probability stages](parity-native-nb.jsonl)

**The two text datasets point to different costs.** The 20-class
Newsgroups replay spent 17.12–22.30 ms CPU accumulating scores and
1.44–1.46 ms normalizing them. On binary IMDb, transferring
the training matrix took 5.46–5.56 ms CPU. Its 52.31 MiB payload was
close to the public fit's 54.22 MiB RSS increase. The query payload was
50.86 MiB, yet the public query added only 0.27 MiB. Allocation reuse
can conceal copies. The transfer control held the training matrix
alive and added 50.77 MiB for the query.

| Public call or isolated control | Newsgroups CPU / elapsed | Peak (+increase) MiB | IMDb CPU / elapsed | Peak (+increase) MiB |
|---|---:|---:|---:|---:|
| Fit | 9.382 / 9.542 | 167.50 (+31.50) | 12.134 / 12.352 | 248.27 (+54.22) |
| Predict probabilities | 15.775 / 15.952 | 172.94 (+5.23) | 12.867 / 13.178 | 249.69 (+0.27) |
| Train: canonical CSR | 0.008 / 0.002 | 174.77 (+0.05) | 0.005 / 0.003 | 249.70 (+0.03) |
| Train: index staging | 0.229 / 0.228 | 174.77 (+0.03) | 0.002 / 0.001 | 249.70 (+0.03) |
| Train: transfer | 1.520 / 1.519 | 182.83 (+8.00) | 5.528 / 5.687 | 249.72 (+0.05) |
| Query: canonical CSR | 0.006 / 0.004 | 182.83 (+0.03) | 0.005 / 0.003 | 249.72 (+0.03) |
| Query: index staging | 0.107 / 0.106 | 182.83 (+0.03) | 0.001 / <0.001 | 249.72 (+0.03) |
| Query: transfer | 1.050 / 1.130 | 187.83 (+5.03) | 5.526 / 5.588 | 300.45 (+50.77) |
| Fit on owned input | 7.540 / 7.816 | 199.89 (+12.09) | 6.188 / 6.416 | 302.23 (+1.81) |
| Query on owned input | 15.256 / 16.443 | 200.17 (+0.03) | 7.404 / 7.501 | 302.31 (+0.03) |
| Consolidate duplicates | 0.236 / 0.260 | 203.78 (+0.92) | 0.338 / 0.335 | 306.78 (+0.70) |

The complete workers peaked at 259.17 and 369.64 MiB respectively.
The native test starts with the reference class order and times
`fit_with_classes`. Query validation, accumulation and normalization
below belong to a separate replay.

| Native interval | Newsgroups CPU / elapsed | IMDb CPU / elapsed |
|---|---:|---:|
| Fit | 9.045 / 22.843 | 6.161 / 10.156 |
| Value check | 0.319 / 0.343 | 0.874 / 1.504 |
| Count accumulation | 2.756 / 3.257 | 4.363 / 5.930 |
| Log tables | 5.948 / 19.939 | 0.855 / 2.701 |
| Fused prediction | 23.067 / 36.698 | 7.282 / 11.530 |
| Replay: value check | 0.174 / 0.168 | 0.926 / 1.105 |
| Replay: score accumulation | 20.197 / 40.554 | 5.582 / 16.852 |
| Replay: normalization | 1.448 / 5.583 | 1.071 / 2.488 |

For MultinomialNB with `alpha=0.1`, the training timers bracket
nonnegative-value validation, allocating and accumulating counts,
then computing priors and smoothed log probabilities. The standard
prediction path accumulates and normalizes each row together. A
[separate replay](../../src/naive_bayes/discrete/profile.rs)
uses the same `add_sparse_counts` and `normalize_log` in two passes.
Accumulation includes allocating the output and loading the priors.
Normalization includes exponentiation. Each replay must reproduce
the complete probability matrix.

The input control first checks shape and type, requests float64 CSR
and consolidates any duplicate coordinates on a private copy. The
v9 inputs are already canonical. On 20 Newsgroups the wrapper widens
the two index arrays to `uintp` before the native call. On IMDb their
combined length exceeds the staging threshold, so Rust widens the
original signed indices as it copies them. The binding owns the row
offsets, column indices and float64 values before releasing the GIL.
It then checks CSR structure, bounds and finiteness. The model checks
nonnegativity separately. On this 64-bit host one owned CSR payload
uses `8 × (rows + 1 + 2 × nnz)` bytes. The Newsgroups training and
query matrices use 15.98 and 9.99 MiB, plus 8.03 and 5.02 MiB for
the temporary `uintp` arrays. This excludes labels, count
tables, returned arrays and the caller's original CSR.

The duplicate control splits every stored value in a query prefix
into two equal parts at the same coordinate, then appends an empty
row. A training control includes every class and an empty document.
The worker compares counts, class order, priors, log probabilities
and predictions, and checks that the original query arrays survive
consolidation. Newsgroups included 224 empty held-out rows and IMDb
none. Both complete probability digests matched v9 (macro F1 0.671604
and accuracy 0.818960 respectively). See the [independent SciPy
calculation](iteration-costs.md#sparse-text).

## Reproduction

The offline check needs only Python 3.10+ and the committed files:

```sh
python3 -SB benchmarks/benchatlas_component_report.py
python3 -SB -m unittest discover -s benchmarks -p test_benchatlas_components.py
```

For a fresh run, use macOS or Linux, the [v9 dependencies](benchatlas-v9/README.md#measure-the-wheels)
and an existing verified `ATLAS` checkout. `WHEEL` points to the
installed [component-study build](iteration-costs.md#reproduction)
from `e43bf6aa` with checked-hash bytecode. The Rust tests here use
`85c6de7d` plus the test instrumentation (rustc 1.100.1).
Set `TEST` to the executable printed by the first command. Use fresh,
private directories for `OUT` and `SCRATCH`. The runners require
exclusive output files. The native test receives the packed feature
and target buffers through stdin. Only temporary comparison buffers
go into `SCRATCH`. Never publish the inputs or those buffers.

```sh
cargo test --locked --release --lib --no-run
export PYTHONPATH="$WHEEL${PYTHONPATH:+:$PYTHONPATH}"
for study in linear extra nb; do
  python -B benchmarks/benchatlas_components.py "$ATLAS" "$study" \
    "$OUT/parity-components-$study.jsonl"
  python -B benchmarks/benchatlas_native.py "$ATLAS" "$study" \
    "$OUT/parity-native-$study.jsonl" --test "$TEST" --scratch "$SCRATCH"
done
python3 -SB benchmarks/benchatlas_component_report.py "$OUT"
```

The report checks the recorded host, versions, both driver digests,
one consistent wheel and test binary, and the frozen split and output
digests. Different machines can run the collectors; the offline audit
is specific to the recorded environment. Native clock pairs in the raw
files are nanoseconds in CPU, elapsed order. Public timings are in
milliseconds.
