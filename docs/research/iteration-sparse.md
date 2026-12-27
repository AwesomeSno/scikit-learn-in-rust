# Ridge on MovieLens: counting pairs instead of rescanning rows

[Fit and transfer costs](iteration-costs.md#ridge-regression) ·
[Paired measurements](parity-movie-pairs.jsonl) ·
[Experiment](https://github.com/dmoliveira/scikit-learn-in-rust/commit/0015fda30989d7e204af8c7a4bf3103b3359099d)

On the official MovieLens 100K `u1` split, the experimental Rust fit
delivered a **24.64× CPU speedup over the previous Rust fit** and
**7.88× over default scikit-learn** at the paired medians. It
finished first in all six rounds on both clocks. Its predictions
agreed more closely with an independent solve. All four fits scored
0.953641 RMSE to six decimals. The default scikit-learn fit had the
lowest unrounded test error.

The pilot remains on `research/sparse-pair-pilot`. Prediction took
more CPU than default scikit-learn in all six rounds. The median Rust
worker peak rose by 1.56 MiB. We ran on one M5 Pro under substantial
load and swap pressure. The ratios describe this fit and environment.

## Which designs take this path?

Each of the 80,000 training rows has two unit indicators, one for a
user and one for an item. Encoding the 20,000 test rows with the
training vocabulary gives 39,968 stored values. The solver sees
2,593 columns. A triangular table would need 3,363,121 counts, so the
existing implementation falls back to repeated products with the
original training matrix.

The pilot stores one smaller column index per row, grouped by the
larger index. Sorting each group and counting runs gives the off-diagonal
entries of the lower triangle of `X.T @ X`. Per-column counts give
the diagonal. The existing solver handles the intercept by centering
with a rank-one correction. It checks the residual after convergence.

This branch applies only when the usual triangular table exceeds the
number of stored entries and every training row has exactly two unit
entries. It limits the input to 1,048,576 rows and 4,096 columns. The
original guards on the penalty, aspect ratio, target count and sample
weights still apply. Failure to qualify or converge preserves the
matrix-free fallback. Native tests compare coefficients and intercepts
with LSQR for repeated pairs, constant features, unused columns and both
intercept settings. A row with three entries followed by a singleton
must fail the pair check even though the average is two.

## Four matched fits

Each worker receives the same packed CSR input. We time the public
`Ridge(alpha=1).fit` and one `predict` on all test rows. The tighter
scikit-learn control uses `solver="sparse_cg"`, `tol=1e-12` and
`max_iter=2000`. Each round starts fresh processes in shuffled order;
the following round reverses it. One thread per engine, one warm-up
with RSS sampling, then three timed calls per phase. Times are medians
of the six round medians, in milliseconds. Peak is the median of the
larger phase peak per worker. Increases are relative to each phase's
starting RSS.

| MovieLens | Test RMSE ↓ | Max absolute error vs independent solve | Fit CPU / elapsed | Query CPU / elapsed | Peak MiB | Fit / query increase MiB |
|---|---:|---:|---:|---:|---:|---:|
| Previous Rust | .953640759220 | 1.26e−7 | 165.234 / 391.424 | .283 / .277 | 79.25 | 7.10 / .14 |
| Pair pilot | .953640759167 | 1.39e−12 | 6.736 / 14.401 | .297 / .433 | 80.81 | 8.36 / .14 |
| scikit-learn 1.10.0 | .953640703838 | .00195 | 51.587 / 109.196 | .226 / .265 | 131.62 | 7.53 / .04 |
| Tighter scikit-learn | .953640759167 | 1.24e−10 | 160.007 / 404.288 | .258 / .272 | 130.23 | 7.52 / .03 |

The [independent SciPy implementation](../../benchmarks/atlas/ridge.py)
forms the sparse Gram matrix directly and runs preconditioned conjugate
gradients at relative tolerance `1e-14`. It took 30 steps, with
162,593 stored entries and maximum absolute residual `1.74e-12` or
less. It shares the normal-equation formulation with the pilot.
The tight scikit-learn solve and the LSQR tests provide other checks.
The previous Rust and default scikit-learn predictions matched their
v9 digests exactly. The pilot has a new prediction digest; we require
both it and the tighter control to stay within `1e-8` of the independent
predictions. Numerical agreement and held-out RMSE answer different
questions.

## What changes when pairs repeat?

The repeated-pair design samples training and query rows from the same
pool of 6,000 pairs, with unused columns. Pairs can recur on either
side of the split. This stresses the tally and provides no evidence
about generalization to new users. The eight-indicator design exercises
the existing triangular table. Both Rust builds returned byte-identical
predictions on that control.

Ratios below are **control / pilot**, median [minimum, maximum] of six
within-round ratios. A ratio above one favors the pilot. These medians
can differ from ratios of the absolute times above.

| Train × columns / query | Control | Fit CPU | Fit elapsed | Query CPU |
|---|---|---:|---:|---:|
| MovieLens · 80,000 × 2,593 / 20,000 | Previous Rust | 24.636 [23.969, 27.215] | 29.213 [9.253, 40.135] | .916 [.740, 1.308] |
| | Default scikit-learn | 7.879 [6.773, 8.524] | 7.081 [3.746, 19.631] | .723 [.493, .993] |
| | Tighter scikit-learn | 23.862 [21.458, 28.016] | 28.413 [11.163, 52.739] | .842 [.469, 1.071] |
| Repeated · 24,000 × 1,200 / 2,000 | Previous Rust | 9.655 [8.805, 10.958] | 7.020 [3.861, 17.230] | 1.000 [.310, 2.103] |
| | Default scikit-learn | 3.084 [2.545, 3.859] | 2.817 [1.293, 5.404] | 3.983 [2.444, 5.733] |
| Eight · 12,000 × 248 / 563 | Previous Rust | .978 [.804, 1.184] | .766 [.504, 1.176] | 1.092 [.112, 1.345] |
| | Default scikit-learn | 4.398 [3.891, 6.087] | 3.972 [1.812, 17.260] | 3.052 [.414, 12.042] |

The pilot's maximum prediction errors were `4.13e-13` on repeated
pairs and `1.63e-13` on the eight-indicator control. RMSE was .308125
and .251569 respectively, versus .308123 and .251585 for default
scikit-learn. The pilot's worker peaks were 66.33 and 69.56 MiB,
versus 66.61 and 68.39 MiB for previous Rust.

## Longer batches

We repeated the two Rust builds with fresh workers and the same splits.
The [batch validator](../../benchmarks/benchatlas_movie_batches.py) checks
the original recording, both native and wrapper digests and each
worker's final predictions. There were six reversed-order rounds
with three timed batches per phase.

| Case | Calls per fit / query batch | Fit CPU ratio [range] | Query CPU ratio [range] | Query elapsed ratio [range] | Query CPU wins |
|---|---:|---:|---:|---:|---:|
| MovieLens | 1 / 128 | 24.653 [21.144, 30.327] | .977 [.729, 1.044] | .705 [.625, 1.306] | 1/6 |
| Repeated | 8 / 512 | 10.463 [9.077, 10.969] | .998 [.939, 1.113] | .927 [.471, 2.770] | 3/6 |
| Eight | 16 / 512 | 1.014 [.960, 1.057] | .995 [.905, 1.157] | .939 [.692, 1.931] | 3/6 |

MovieLens again showed a large improvement in fit CPU. Prediction took
2.36% more CPU and 42.09% more elapsed time at the paired medians of
pilot / previous Rust. This misses the 5% regression threshold on CPU,
but five of six CPU pairs favored the original. The eight-indicator
fit changed little. The MovieLens worker peaks were 154.09 / 155.76
MiB (previous / pilot). The batch runner loads additional Python
modules, so compare peaks only within the same study. The prediction
and memory results warrant a quieter replication before adopting the
solver. [Batch measurements](parity-movie-batches.jsonl)

## What does a sparse prediction cost?

We fitted Ridge once on 8,192 generated rows per design with penalty
one. Each row has a unit entry in each of three or eight disjoint groups
of columns. Queries use the same field widths and stored-value counts
as Taxi and Rossmann. These synthetic cases isolate the two sizes and
index conversion paths; their feature distributions differ from the
real datasets. Every path matched SciPy's sparse product with the fitted
coefficients plus the intercept exactly.

Values are **microseconds of process CPU per call** on the proposed
release. The columns time the ordinary public call, `_features` alone,
the native model on owned input and the public model on that same
owned input. The last two columns exclude preparation. Each entry is
the median of three timed batches divided by calls per batch. We used
one worker per design. The small batches use prefixes of the full query.

| Columns · entries per row | Query rows | Calls | Public | Conversion | Native | Prepared public |
|---|---:|---:|---:|---:|---:|---:|
| 291 · 3 | 1 | 1,024 | 3.429 | 2.675 | .358 | .731 |
| | 512 | 256 | 13.449 | 8.293 | 4.109 | 4.688 |
| | 707,156 | 4 | 9,046 | 4,152 | 4,738.75 | 4,637.75 |
| 3,382 · 8 | 1 | 1,024 | 2.701 | 2.326 | .334 | .621 |
| | 512 | 256 | 20.312 | 10.215 | 6.434 | 7.359 |
| | 46,830 | 4 | 1,254.75 | 725 | 587 | 556 |

The larger query has 2,828,625 offsets and indices together, above
the [direct widening threshold](csr-input-buffers.md). The smaller
one has 421,471, so it stages unsigned indices in NumPy. At full size,
conversion took 3.97–4.20 ms for three fields and .71–.75 ms for eight.
These are separate measurements. On the three-field input, median
elapsed time was 30.15 ms for the ordinary call and 42.02 ms for the
prepared call despite the lower CPU time for the latter. For a decision
on reuse, see the [paired workflows including conversion](iteration-parity.md#when-does-reuse-help).
[Synthetic measurements](parity-synthetic-queries.jsonl) ·
[Sparse boundary tests](../../tests/test_prepared_input.py)

## Three engines on the real matrices

For [#700](https://github.com/dmoliveira/scikit-learn-in-rust/issues/700)
we compared `d5d955f8` with the proposed `7260e4da`. Both use the
original Ridge solver. We passed the same SciPy CSR matrices to both
wheels. No snapshot was supplied to the public `predict` calls. The
[input checks](../../benchmarks/benchatlas_sparse_queries.py) match the
v7 and v9 sources, hashes, dimensions and solver settings.

The [three-engine run](parity-sparse-queries.jsonl) reproduced all six
v7 and v9 Rust and scikit-learn prediction hashes. The two Rust wheels
agreed exactly. **Taxi and Rossmann predictions used more CPU than
scikit-learn in all six rounds.** The fit comparisons depend strongly
on the solver settings. Only MovieLens uses scikit-learn defaults.

Each engine ran in a fresh process on one thread. We reversed the order
of each shuffled round for the next round. Times are in milliseconds:
the median of six round medians, with three calls per phase after a
separate warm-up. Peak is the median of each worker's larger fit or
prediction peak. Increases subtract each phase's own starting RSS.
Memory is sampled during warm-up and can miss short-lived allocations.

| Data · training / query rows | Engine | Fit CPU / elapsed | Prediction CPU / elapsed | Peak MiB | Fit / query increase MiB |
|---|---|---:|---:|---:|---:|
| MovieLens · 80,000 / 20,000 | Previous | 180.593 / 470.916 | .254 / .253 | 78.75 | 7.20 / .12 |
| | Proposed | 180.989 / 451.290 | .278 / .298 | 78.66 | 7.67 / .23 |
| | scikit-learn | 53.535 / 186.174 | .216 / .246 | 129.38 | 6.61 / .03 |
| Rossmann · 804,056 / 46,830 | Previous | 94.578 / 265.320 | 1.249 / 1.613 | 291.96 | 143.98 / 8.76 |
| | Proposed | 112.962 / 675.771 | 1.716 / 4.235 | 288.22 | 155.09 / 8.80 |
| | scikit-learn | 1,313.383 / 3,118.493 | .802 / 1.522 | 306.69 | 160.48 / 4.05 |
| Taxi · 2,255,891 / 707,156 | Previous | 43.734 / 101.123 | 8.803 / 12.424 | 339.80 | 138.87 / 10.98 |
| | Proposed | 43.203 / 121.904 | 8.932 / 24.515 | 311.93 | 239.53 / 15.45 |
| | scikit-learn | 34,647.557 / 115,334.321 | 3.167 / 6.629 | 394.68 | 220.09 / 30.06 |

All three engines scored **.953641 RMSE** on MovieLens, **.187606
RMSPE** on Rossmann and **7.808419 MAE** on Taxi at six decimals.
The independent [sparse solve](../../benchmarks/atlas/ridge.py) gave
maximum absolute prediction errors of `1.99e-13` for both Rust wheels
and `2.00e-8` for scikit-learn on Rossmann, and `5.25e-10` and
`3.75e-8` respectively on Taxi. The MovieLens independent check is in
the [four-engine study](#four-matched-fits).

For Rossmann, scikit-learn used LSQR with `tol=1e-10`. For Taxi it used
`sparse_cg` with `tol=1e-12` and `max_iter=2000`. Against that Taxi
control, the median within-round fit speedup was 820.41× on CPU and
1,030.85× on elapsed time. The prediction alone cost 2.74× as much CPU
and 3.27× as much elapsed time. Projecting one fit and 100 full batches
from the same round medians reduces the speedups to 38.13× and 54.33×.
The [default solver comparison](#default-ridge-solvers) uses the same
matrices and a separate set of paired timings.

The table below gives **proposed / previous** time, median [range]
of the six within-round ratios. A value above one means a slower call.
The last column counts rounds where the proposed wheel took longer.

| Case | Phase | CPU | Elapsed | Slower, CPU / elapsed |
|---|---|---:|---:|---:|
| MovieLens | Fit | .972 [.763, 1.074] | .929 [.589, 1.653] | 2 / 2 |
| | Prediction | 1.008 [.751, 1.369] | 1.045 [.508, 2.170] | 3 / 3 |
| Rossmann | Fit | 1.144 [.992, 1.816] | 2.550 [1.379, 7.094] | 5 / 6 |
| | Prediction | 1.387 [.996, 1.623] | 2.961 [.477, 7.746] | 5 / 4 |
| Taxi | Fit | 1.001 [.936, 1.071] | .994 [.388, 2.658] | 3 / 3 |
| | Prediction | 1.017 [.449, 1.053] | 1.135 [.136, 3.066] | 4 / 3 |

Both Rossmann phases crossed the regression threshold: median cost
rose by more than 5% on both clocks, with at least five of six rounds
slower on either clock. Isolated Rossmann query conversion took .682
and .811 ms of CPU (previous and proposed). On Taxi it took 4.114 and
3.924 ms, more than scikit-learn's entire 3.167 ms prediction. We
repeated the Rust comparison with longer prediction batches to see
which differences persisted.

## Repeated queries on the real matrices

The [longer batches](parity-sparse-batches.jsonl) used two wheels,
six fresh-worker rounds, reversed engine order in each pair, and three
timed batches per phase after warm-up. A fit batch contains one fit.
The other three phases use the call counts below. Each timed public
prediction includes conversion. The separate conversion and native
measurements time `_features(q)` and prediction on already-owned
features directly. The final public and native outputs in each worker
matched the frozen Rust prediction hash.

Each entry is **previous / proposed** median CPU milliseconds per
call. We divide each round's median by its call count, then take the
median across rounds.

| Query · rows | Calls | Fit | Public prediction | Conversion | Native |
|---|---:|---:|---:|---:|---:|
| MovieLens · 20,000 | 128 | 168.0585 / 167.9325 | .229 / .232 | .109 / .105 | .120 / .121 |
| Rossmann · 46,830 | 32 | 107.5130 / 100.1210 | 1.294 / 1.245 | .707 / .709 | .546 / .526 |
| Taxi · 707,156 | 8 | 44.7505 / 43.7485 | 8.891 / 9.078 | 4.385 / 4.452 | 4.697 / 4.746 |

The real and synthetic costs are similar at full size. Conversion
alone on Taxi took 4.45 ms of CPU in the proposed wheel, compared with
4.15 ms in the synthetic test. On Rossmann it took .709 vs .725 ms.
The two separately timed stages can overlap with allocation and
cleanup in the public call; their medians need not sum to its median.

These are changes in the same six paired rounds, calculated as
`100 × (proposed / previous − 1)` **within each round**. The table
reports the median change on each clock. The last column shows the
median of each worker's larger public fit or prediction peak in MiB.
This runner imports more modules than the three-engine recorder.
Compare memory within each experiment.

| Case | Fit CPU / elapsed | Prediction CPU / elapsed | Prediction slower, CPU / elapsed | Peak, previous / proposed |
|---|---:|---:|---:|---:|
| MovieLens | −.41% / +2.91% | −.18% / −6.13% | 3 / 3 | 158.09 / 157.48 |
| Rossmann | −7.34% / +5.60% | −4.22% / +22.82% | 2 / 3 | 363.67 / 350.16 |
| Taxi | −1.92% / +62.01% | +1.62% / −11.69% | 4 / 3 | 326.04 / 340.84 |

Neither Rossmann slowdown repeated under the same rule. No other
phase crossed the threshold in the longer batches. Elapsed
time was especially variable: the six proposed / previous Rossmann
prediction ratios ran from .164 to 4.412. The CPU ratios ranged from
.697 to 1.081. The wide spread limits what we can conclude about
single-call latency. We kept the ordinary conversion path and tested
explicit reuse separately. When ten calls share one snapshot, including
the initial conversion, [MovieLens and Rossmann](iteration-parity.md#when-does-reuse-help)
both improved on both clocks in all six pairs. For one prediction,
use the original array.

## Default Ridge solvers

**Taxi still cleared 100× for fitting at the paired medians.** In the
[default run](parity-sparse-defaults.jsonl), scikit-learn took 150.69×
as much process CPU and 174.00× as much elapsed time as proposed Rust.
All six CPU ratios and four of the six elapsed ratios exceeded 100.
The direction reversed for prediction: Rust took more time on both
clocks in every round. With one fit and 100 full predictions, the
projected speedup fell below 10× on both clocks.

[Issue #753](https://github.com/dmoliveira/scikit-learn-in-rust/issues/753)
asks what happens when each library receives only `alpha=1`. We kept
the three splits, wheel builds, recorder, worker order and timing
budgets fixed. The recorder's `--check-ridge` option selects the
historical high-precision scikit-learn settings as well as the
independent reference. We omitted it for this run. The [offline
comparison](../../benchmarks/benchatlas_sparse_defaults.py) requires
both Rust wheels to reproduce the earlier predictions on every split.
It checks the unchanged MovieLens control and scikit-learn's Rossmann
output against the [original recording](benchatlas-746357ff/screen.jsonl).
Scikit-learn 1.10.0 selected `sparse_cg` on all three matrices with
`tol=1e-4` and `max_iter=None`.

### Held-out error and numerical agreement

Lower is better for each metric. The last two columns give maximum
absolute differences from the [independent SciPy solve](../../benchmarks/atlas/ridge.py)
in the [untimed refits](parity-sparse-default-refits.jsonl). Rossmann
fits log sales but scores relative error after conversion back to
sales. Taxi uses minutes; MovieLens uses rating points.

| Case · metric | Rust | Default scikit-learn | Rust vs solve | Default vs solve |
|---|---:|---:|---:|---:|
| MovieLens · RMSE | .953640759220 | .953640703838 | 1.26e−7 | .001946 |
| Rossmann · RMSPE | .187605613471 | .187602394228 | 1.99e−13 | .002684 |
| Taxi · MAE | 7.808418774109 | 7.808429457074 | 5.25e−10 | 4.372238 |

Both Rust builds reproduced the same outputs as before. On Rossmann,
the default scikit-learn predictions matched the v1 digest and had
slightly lower held-out error than the more accurate solve. On
MovieLens the difference disappears at six decimals. Taxi's MAE fell
by just .000011 minutes with Rust. Both Ridge fits still trailed
the training-only pickup-zone median (7.640380) and the pickup-zone,
hour and weekend median with fallback (7.413559).

The small difference in Taxi MAE hides a **4.37-minute** maximum
disagreement on an individual prediction. We grouped the 707,156
queries by the number of training trips in their pickup zone. All
15 differences over a minute occurred in the smallest group. These
are differences **between predictions**, in absolute value. They
do not say which prediction was closer to the observed trip time.
We inspected these groups after seeing the maximum, without changing
the model or selecting a tolerance on the holdout.

| Training trips in zone | Queries | Difference > 1 s | Difference > 1 min | Max difference (min) |
|---|---:|---:|---:|---:|
| 1–99 | 954 | 821 | 15 | 4.372238 |
| 100–999 | 9,995 | 7,449 | 0 | .098000 |
| 1,000 or more | 696,207 | 0 | 0 | .006678 |

### Public calls and projected reuse

The 54 fresh workers used the same rows, one thread, six rounds with
reversed order and three timed calls after warm-up. Times below are
medians of round medians in milliseconds. Worker peak and phase
increases use the [same sampling protocol](#three-engines-on-the-real-matrices).

| Case | Engine | Fit CPU / elapsed | Prediction CPU / elapsed | Peak MiB | Fit / query increase MiB |
|---|---|---:|---:|---:|---:|
| MovieLens | Previous | 167.619 / 336.734 | .286 / .423 | 78.44 | 7.75 / .43 |
| | Proposed | 163.983 / 228.182 | .284 / .363 | 79.74 | 7.48 / .29 |
| | scikit-learn | 55.859 / 106.576 | .364 / .509 | 133.56 | 7.75 / .03 |
| Rossmann | Previous | 96.863 / 166.260 | 1.503 / 2.252 | 295.78 | 135.70 / 8.75 |
| | Proposed | 89.509 / 120.172 | 1.251 / 1.389 | 295.34 | 135.55 / 8.82 |
| | scikit-learn | 602.223 / 1,329.558 | .675 / .713 | 307.60 | 102.50 / .22 |
| Taxi | Previous | 40.347 / 51.395 | 8.625 / 9.203 | 342.53 | 138.74 / 10.97 |
| | Proposed | 41.398 / 58.662 | 8.538 / 12.178 | 337.52 | 138.80 / 10.99 |
| | scikit-learn | 6,271.766 / 9,523.094 | 2.998 / 4.636 | 405.43 | 156.20 / 13.48 |

The ratios below are **default scikit-learn / proposed Rust**,
median [minimum, maximum] of six within-round ratios. The last three
rows project one fit plus a fixed number of full predictions using
each round's medians. The threshold requires both median ratios and
equal or better primary quality at six decimals. No other case
reached 10× for a phase or projected total.

| Case | Operation | CPU | Elapsed | Threshold |
|---|---|---:|---:|---:|
| MovieLens | Fit | .341 [.302, .473] | .440 [.323, 2.201] | — |
| | Prediction | 1.132 [.624, 2.212] | .864 [.604, 11.410] | — |
| Rossmann | Fit | 6.759 [5.929, 7.453] | 11.145 [4.876, 13.059] | — |
| | Prediction | .500 [.439, .736] | .479 [.232, 1.678] | — |
| Taxi | Fit | 150.692 [125.694, 167.370] | 174.001 [79.123, 543.003] | 100× |
| | Prediction | .352 [.318, .439] | .364 [.171, .923] | — |
| | Fit + 1 | 123.820 [106.647, 138.213] | 145.377 [69.117, 413.644] | 100× |
| | Fit + 10 | 48.110 [45.235, 56.141] | 58.583 [32.379, 131.917] | 10× |
| | Fit + 100 | 7.173 [6.796, 8.490] | 8.705 [5.260, 17.460] | — |

Taxi conversion alone took 3.915 ms of CPU versus 2.998 ms for the
entire scikit-learn prediction. On both Taxi and Rossmann, all six
predictions used more CPU in Rust. No public phase crossed the
paired regression threshold against the previous Rust wheel. The
historical and default studies ran separately on a busy host. Use
the range within each study; the change between studies cannot be
attributed entirely to solver settings.

## Reproduction

The [runner](../../benchmarks/benchatlas_movie_pairs.py) validates
the archived data with the standard library. For a new run, follow
the [v9 wheel instructions](benchatlas-v9/README.md#measure-the-wheels).
Use clean release installs of `d5d955f8` (`OLD`), `7260e4da` (`NEW`)
and `0015fda3` (`PAIR`), with checked-hash bytecode. The recorded
native digest prefixes are `00b65293`, `a1e13cf8` and `4af704f3`.
The last two used the same wrapper digest, `82375cfb…`. Set `ATLAS`,
`SCRATCH` and `OUT` as in the
[parity study](iteration-parity.md#reproducing-the-diagnostics).

```sh
python3 -SB benchmarks/benchatlas_movie_pairs.py docs/research/parity-movie-pairs.jsonl
python3 -SB benchmarks/benchatlas_movie_batches.py \
  docs/research/parity-movie-pairs.jsonl docs/research/parity-movie-batches.jsonl
python3 -SB benchmarks/benchatlas_sparse_queries.py docs/research/parity-synthetic-queries.jsonl \
  --public docs/research/parity-sparse-queries.jsonl
python3 -SB benchmarks/benchatlas_sparse_batches.py docs/research/parity-sparse-batches.jsonl \
  --public docs/research/parity-sparse-queries.jsonl
TMPDIR="$SCRATCH" PYTHONPATH="$NEW" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets movies rossmann taxi --tol 1e-4 --profile-csr --check-ridge --check-bytecode \
  --rounds 6 --repeats 3 --three-way --baseline "$OLD" \
  --old-revision d5d955f8f458515eabdf710c1f82b8cc32af4a29 \
  --new-revision 7260e4da8bec958f2b3863d7f3135fd446e73636 \
  --verify-screen docs/research/benchatlas-v7/screen.jsonl --output "$OUT/sparse-queries.jsonl"
TMPDIR="$SCRATCH" PYTHONPATH="$NEW" python -B benchmarks/benchatlas_sparse_queries.py \
  "$OUT/synthetic-queries.jsonl" --record --public "$OUT/sparse-queries.jsonl"
TMPDIR="$SCRATCH" python -B benchmarks/benchatlas_sparse_batches.py \
  "$OUT/sparse-batches.jsonl" --atlas "$ATLAS" --baseline "$OLD" --rust "$NEW" \
  --public "$OUT/sparse-queries.jsonl"
TMPDIR="$SCRATCH" PYTHONPATH="$PAIR" python -B benchmarks/benchatlas_movie_pairs.py \
  "$OUT/movie-pairs.jsonl" --atlas "$ATLAS" --baseline "$NEW"
TMPDIR="$SCRATCH" python -B benchmarks/benchatlas_movie_batches.py \
  "$OUT/movie-pairs.jsonl" "$OUT/movie-batches.jsonl" \
  --atlas "$ATLAS" --baseline "$NEW" --rust "$PAIR"
```

For the default comparison, repeat the three-engine `benchatlas.py`
command above with `--check-ridge` removed and a fresh output path
`"$OUT/sparse-defaults.jsonl"`. Keep `--verify-screen` and
`--profile-csr`. The first command below checks the recorded pairs
and refits offline. The second regenerates the refits on private
storage using the proposed release installation:

```sh
python3 -SB benchmarks/benchatlas_sparse_defaults.py \
  docs/research/parity-sparse-queries.jsonl docs/research/parity-sparse-defaults.jsonl \
  --refits docs/research/parity-sparse-default-refits.jsonl
TMPDIR="$SCRATCH" PYTHONPATH="$NEW" python -B benchmarks/benchatlas_sparse_defaults.py \
  "$OUT/sparse-queries.jsonl" "$OUT/sparse-defaults.jsonl" --atlas "$ATLAS" \
  --refits "$OUT/sparse-default-refits.jsonl"
```
