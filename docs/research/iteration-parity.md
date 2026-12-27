# Estimator parity: repeated calls, forest partitions and validation over time

[Issue index](https://github.com/dmoliveira/scikit-learn-in-rust/issues/724#issuecomment-8116181109)
· [Frozen v9 screen](benchatlas-v9/README.md)
· [Previous studies](scientific-iteration.md)

Three controls helped interpret gaps in the earlier screen. Extra Trees
responded differently to constant columns. Changing how Isolation Forest
draws samples helped on three splits and hurt on three. For Taxi, a median
rule beat Ridge on both earlier validation weeks. We kept the published
recipes and estimator defaults. The new Python interfaces are opt-in.

- [Training profiles, input copies and a rejected K-means change](iteration-costs.md)
- [Public-array replay protocol and case comparisons](iteration-replay.md)
- [Single-label metrics](#single-label-metrics) and [owned feature matrices](#reusing-a-feature-matrix)
- [Reproduction commands](#reproducing-the-diagnostics)

## Extra Trees: constant columns change the comparison

Start with 64 observations. The first feature equals the binary label
`i % 2`; the other is `(i // 2) % 2`. Fit 32 trees with depth one,
`max_features=2`, no bootstrap and seeds 42–61. Each nonconstant
feature has two values, so any threshold in `[0, 1)` sends exactly
the same observations left. We checked this condition on every root.

| Columns available | Rust roots using the perfect feature | scikit-learn 1.10.0 |
|---|---:|---:|
| Two binary columns | 640 / 640 | 640 / 640 |
| Same two plus 30 constant zeros | 640 / 640 | 303 / 640 |

With padding the reference picked the perfect feature in 9–19 trees
per seed. The [Rust splitter](../../src/tree/split.rs) increments the
feature count after rejecting constants. It can examine both useful
features even if it draws many constants first. This gives a small
[reproducible example](../../benchmarks/benchatlas_roots.py) of a search
budget difference. It doesn't identify which rule gives better future
predictions.

We also rechecked the [Bank and Breast Cancer splits](forest-seeds.md).
After verifying each seed-42 holdout hash, we used training rows alone
to inspect the 32 trees in each fit at depth limit 16, seeds 42–61.
We counted labels by leaf using `apply`, reconstructed probabilities
by averaging the class proportions, and checked each training prediction
to absolute tolerance `2e-15`. The following are medians of 20 forest
summaries, **Rust / scikit-learn**.

| Training quantity | Bank, 36,168 × 50 | Breast Cancer, 455 × 30 |
|---|---:|---:|
| Leaves per tree | 1,649.08 / 1,895.84 | 56.91 / 57.39 |
| Fraction of trees at depth 16 | 1.000 / 1.000 | .156 / .188 |
| Fraction of leaves holding one row | .3375 / .4316 | .3906 / .3929 |
| Leaf size seen by a training row | 731.21 / 665.24 | 42.92 / 42.98 |
| Mean largest class probability | .90864 / .90325 | .99971 / .99973 |
| Binary Brier loss | .05437 / .06004 | .000005 / .000004 |

The row-weighted leaf size is `sum(size²) / sum(size)` over all leaves.
On Bank the ranges for mean leaves per tree were 1,580–1,707 and
1,792–1,988. The five most common split features were the same in the
same order. Rust had lower training loss even though its holdout log
loss and average precision were worse in 16 of 20 pairs each.

Matching by seed and tree index, only 65 of 640 Bank root pairs used
the same column. Of those, 64 induced the same training partition despite
different thresholds. The exception was seed 58, zero-based tree 31:
column 4 sent 29,803 vs 35,933 rows left. On Breast Cancer, 32 pairs
selected the same column and all 32 disagreed on membership. We applied
each threshold to float32 features widened back to float64. The seeds
index the comparisons; the random draws differ. The depth cap alone
cannot explain the Bank result, and the experiment cannot assign the
holdout gap to a single cause.

[Training aggregates](parity-extra.jsonl) · [Root comparisons](parity-roots.json)
· [Earlier held-out comparisons](forest-seeds.md) · [Issue #750](https://github.com/dmoliveira/scikit-learn-in-rust/issues/750)

## Isolation Forest: replacement helped on some splits

We reproduced all six v9 controls with `bootstrap=True` in both
libraries. Each fixed, unlabelled training mixture used 64 trees,
256 draws per tree and all features. We then varied only replacement and
forest seeds 0–11. The score is average precision (AP) on the same
held-out examples using `-score_samples`. Split numbers identify the
original partition, independently of the forest seed.

Each cell is the median paired AP difference, followed by the number of
positive differences in 12 pairs. There were no ties. The first two
columns subtract scikit-learn from Rust. The last two subtract sampling
with replacement from sampling without replacement within one library.

| Dataset and split | With replacement | Without replacement | Rust change | scikit-learn change |
|---|---:|---:|---:|---:|
| AnnThyroid 42 | +.004281 (6) | −.010939 (5) | +.013428 (7) | −.011714 (4) |
| AnnThyroid 43 | −.009609 (5) | −.015707 (3) | +.002795 (6) | +.012546 (7) |
| AnnThyroid 44 | +.007049 (9) | +.016079 (7) | −.000820 (6) | +.001923 (6) |
| Shuttle 42 | +.002066 (8) | +.005898 (8) | +.003942 (8) | −.000395 (4) |
| Shuttle 43 | −.004578 (4) | −.001591 (3) | −.004046 (4) | −.000006 (6) |
| Shuttle 44 | +.000316 (6) | +.000010 (6) | −.000659 (6) | −.000330 (4) |

The next table keeps replacement on and separates each historical
control (forest seed equal to the split number) from the twelve new
seeds. The range is the minimum and maximum AP over the twelve fits.
Each engine won at least three times on every split. Subtracting the
two medians need not recover the median paired difference above.

| Split | Control AP, Rust / scikit-learn | Rust median [range] | scikit-learn median [range] |
|---|---:|---:|---:|
| AnnThyroid 42 | .285304 / .331932 | .33864 [.28719, .43395] | .34159 [.28948, .41874] |
| AnnThyroid 43 | .307204 / .350106 | .34791 [.33140, .37976] | .35198 [.31359, .39183] |
| AnnThyroid 44 | .330511 / .319259 | .30943 [.27891, .39245] | .30351 [.25439, .42012] |
| Shuttle 42 | .977413 / .984915 | .97693 [.97435, .98540] | .97747 [.97007, .98869] |
| Shuttle 43 | .970213 / .966294 | .97561 [.96560, .98974] | .98096 [.95627, .98657] |
| Shuttle 44 | .979068 / .959005 | .97120 [.95560, .98289] | .97226 [.95597, .98032] |

The paired difference on AnnThyroid 42 ranged from −.102903 to
+.072110. Partitions of the same dataset share observations. The
[split tests](../../tests/test_forest_controls.py) check that duplicate
vectors stay together, relabelling leaves both partitions unchanged,
and a changed control stops the sweep. The default remains
`True` in Rust and `False` in scikit-learn. Pass an explicit value to
compare like with like. No seed or threshold was chosen on the holdouts.
The [recording](parity-isolation.jsonl) and report below include all
144 pairs, hashes and ranges.

## Controls that respect time

On Electricity the first 1,000 labels trained the initial model. Each
subsequent prediction preceded the corresponding update. We verified
the one-step lag at every position, including the first query, and
both prediction hashes matched v9. The history recipe uses the last
label and two changes in the current price relative to past quotes.
The worst window starts at a zero-based offset among 44,312 queries.

| Electricity rule | Accuracy | Worst 1,000 | First worst start | Last 1,000 |
|---|---:|---:|---:|---:|
| GaussianNB, raw features | .724883 | .510 | 31,300 | .752 |
| Previous label | .853155 | .792 | 4,658 | .858 |
| GaussianNB, history | .899102 | .830 | 18,997 | .897 |

The January 2024 Taxi validation used expanding training windows from
January 1. Each cutoff required **completed** trips before midnight.
The two validation weeks used pickups on or after the cutoff and
dropoffs before the next cutoff. The scan excluded January 25–31.
We used the original zone, hour and weekday pickup features. The cell
rule predicts a training median for zone, hour and weekend status when
at least 30 training trips support it. Other trips use a zone median,
then the overall training median for unseen zones.

| Pickup dates | Train / validation | Excluded across cutoff | Ridge MAE | Zone MAE | Cell MAE | Cell fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| Jan 11–17 | 877,897 / 687,592 | 537 | 7.770737 | 7.543991 | 7.379188 | 21,436 |
| Jan 18–24 | 1,566,026 / 689,348 | 517 | 7.587746 | 7.356640 | 7.141520 | 14,623 |

MAE is in minutes. In zones with at least 30 validation trips, the
cell rule beat Ridge in 108/169 and 122/181 zones respectively. Headline
MAE includes all trips. Six and four trips respectively used the global
fallback. The [recording](parity-time-controls.jsonl) includes per-zone
MAE above the reporting threshold. One call per recipe, including
feature construction, fitting and prediction, used 338 / 127 / 199 ms
of process CPU in the first week and 459 / 172 / 299 ms in the second
(Ridge / zone / cell). Elapsed totals were 893 / 464 / 634 ms and
2,009 / 491 / 718 ms. These diagnostics exclude shared reading,
splitting and scoring. They cannot support a speedup claim. The
original [final-week comparison](benchatlas-v9/report.md) and sparse
solver checks remain separate.

## Where histogram training spends time

We instrumented one warm-up and six complete 40-stage Rust fits with
one thread. The [test-only timers](../../src/ensemble/histogram/profile.rs)
cover column selection within a block, resetting bins and accumulating
derivatives, followed separately by cut scoring. The installed wheel
contains no timers. Every timed tree matched the warm-up's thresholds
and nodes. Both complete state digests matched the [earlier
profile](histogram-prior-phases.jsonl).

| Share of elapsed fit, median [range] | Binning | Reset and accumulate | Score cuts |
|---|---:|---:|---:|
| HAR | 2.27% [0.78, 8.08] | 85.43% [81.72, 86.18] | 9.89% [6.57, 13.31] |
| Fraud | 18.33% [13.58, 24.38] | 69.60% [65.98, 74.75] | 0.43% [0.29, 0.63] |

Accumulation dominated both fits. These shares include instrumentation
overhead and scheduling delays. Other work, including partitioning and
updating predictions, lies outside the three intervals. Host load varied
substantially: HAR fits ranged from 24.1 to 85.9 seconds. Use the
[recording](parity-hist-phases.jsonl) to locate work inside a fit.
The [seven release-wheel comparisons](iteration-costs.md#histogram-boosting-gathering-derivatives-once)
measure public-call performance separately.
See the [logistic profiles and pilot checks](iteration-costs.md#logistic-regression).

## Single-label metrics

The first example counts weighted observations. Rows in the confusion
matrix are true labels. Each entry counts observations retained after
filtering **both** labels. Normalization uses those retained counts.

```python
from sklearn_rust import metrics

y = ["oak", "oak", "elm", "ash"]
pred = ["oak", "elm", "ash", "elm"]
w = [2, 3, 5, 7]
assert metrics.accuracy_score(y, pred, normalize=False, sample_weight=w) == 2
assert metrics.zero_one_loss(y, pred, normalize=False, sample_weight=w) == 15
table = metrics.confusion_matrix(y, pred, labels=["elm", "oak", "fir"],
                                 sample_weight=w, normalize="true")
assert table.tolist() == [[0., 0., 0.], [.6, .4, 0.], [0., 0., 0.]]
```

Use nonempty label vectors for the two counts. The confusion matrix
also accepts single-column inputs. Supply finite, nonnegative weights
with positive total mass, including for raw counts. The matrix
uses signed 64-bit counts for integer weights and doubles for fractional
weights or normalized results. Empty rows and columns divide to zero.
Repeated labels map to their last requested position. The library
rejects a retained integer total beyond the signed 64-bit range.
`zero_one_loss` sums mistakes directly: when a correct answer weighs
`2**60` and a mistake weighs one, the raw error is still one. Subtraction
from a rounded total can lose it.

For multiclass ROC AUC, supply probabilities in sorted label order.
Each class competes against the combined remaining classes. This example
uses three class probabilities per observation and includes tied scores.

```python
from sklearn_rust.metrics import roc_auc_score

y = [0, 1, 2, 1, 2, 2]
p = [[.6, .2, .2], [.4, .5, .1], [.5, .4, .1],
     [.1, .7, .2], [.1, .1, .8], [.6, .1, .3]]
scores = roc_auc_score(y, p, multi_class="ovr", average=None)
assert all(abs(a - b) < 1e-14 for a, b in zip(scores, [.9, 1., 13/18]))
```

`average="macro"` gives each class equal weight, `"weighted"` uses class
support, and `"micro"` pools the binary decisions. A class with no
positive or negative mass yields an undefined score and a warning.
Weighted averaging excludes classes without support. All-zero input
weights return zero for weighted multiclass AUC and raise for other
averages, matching the pinned reference. The binary interface
retains `max_fpr`; partial areas and one-vs-one averaging are outside
the multiclass implementation.

## Reusing a feature matrix

```python
import numpy as np
import sklearn_rust as rust

x = np.array([[0., 1.], [1., 1.], [2., 0.], [3., 0.]])
y = np.array([0, 0, 1, 1])
rows = rust.prepare_input(x)
model = rust.LogisticRegression().fit(rows, y)
expected = model.predict_proba(x)
x.fill(0.)
np.testing.assert_array_equal(model.predict_proba(rows), expected)
```

The prepared matrix owns its values while Rust releases the Python
interpreter lock. It exposes `shape`. Rebuild it to see changes to the
source. Dense inputs retain a full float64 copy, even when ordinary
queries would copy a few rows at a time. Sparse inputs use canonical CSR
with owned offsets, indices and float64 values. Keeping the source alive
alongside the snapshot can increase peak memory. Release the snapshot
after the last use.

Supported uses include `LogisticRegression.fit` and prediction methods,
`Ridge.predict`, `RidgeClassifier.predict` and `decision_function`,
and fitting and prediction for `MultinomialNB`,
`BernoulliNB` and `ComplementNB`. Pass ordinary arrays to preprocessing,
cross-validation and operations that slice rows. The snapshot has no
automatic invalidation or implicit cache.

### When does reuse help?

Across nine v9 workloads, preparing the input once for **ten** calls
used less CPU in 52 of 54 paired rounds. The corresponding elapsed
time was lower in 44 of 54. All nine outputs matched the v9 digests
in both modes. These are repeated timings of nine splits. The cases
cover 1,024,536 query rows in total. The model was fit once in each
worker, outside both intervals.

Each ratio is ordinary time divided by prepared time, paired by round.
The prepared mode includes one conversion in **each** one-call or
ten-call workflow. Ratios above one favor preparation. Brackets give
the range of six paired ratios.

| Workload · query rows | One, CPU | Ten, CPU [min, max] | Ten, elapsed [min, max] | Ten, CPU wins |
|---|---:|---:|---:|---:|
| Fraud logistic · 56,962 | .976 | 1.834 [1.650, 2.047] | 2.228 [1.173, 14.013] | 6/6 |
| HAR logistic · 2,947 | .855 | 1.344 [.946, 1.671] | 2.839 [.131, 11.822] | 5/6 |
| Santander logistic · 40,000 | 1.285 | 2.385 [2.005, 2.979] | 5.074 [2.689, 7.798] | 6/6 |
| IEEE-CIS logistic · 118,109 | 1.079 | 1.941 [1.880, 2.693] | 6.289 [3.824, 13.976] | 6/6 |
| Newsgroups NB · 7,532 | 1.049 | 1.059 [.941, 1.143] | .755 [.492, 5.909] | 5/6 |
| IMDb NB · 25,000 | 1.014 | 1.610 [1.349, 1.781] | 1.586 [.789, 2.512] | 6/6 |
| MovieLens Ridge · 20,000 | .902 | 1.669 [1.606, 1.794] | 1.723 [1.555, 1.976] | 6/6 |
| Rossmann Ridge · 46,830 | .882 | 1.937 [1.704, 2.069] | 1.178 [.297, 3.622] | 6/6 |
| Taxi Ridge · 707,156 | 1.005 | 1.755 [1.722, 1.860] | 2.342 [1.015, 8.674] | 6/6 |

For a single Rossmann call, the prepared path used 13.4% more CPU and
11.0% more elapsed time at the paired medians. It used more CPU in five
of six rounds, crossing the regression threshold below. Newsgroups
showed little CPU benefit even at ten calls. Its scoring cost dominates
[input preparation](iteration-costs.md#sparse-text). The large elapsed
ranges reflect substantial contention on this host. A user making one
prediction can continue to pass the original array.

### Memory retained between calls

Conversion and a single query on an already prepared input were timed
separately. CPU times are milliseconds. The last two columns give
ordinary / prepared RSS in MiB. Worker peak is the median of the larger
one- and ten-call peak in each round. The one-call increase is relative
to the start of that phase.

| Workload | Conversion / retained query CPU | Owned payload MiB | One-call increase | Worker peak |
|---|---:|---:|---:|---:|
| Fraud | .9865 / .9905 | 13.038 | 4.64 / 13.73 | 258.48 / 257.73 |
| HAR | 1.105 / 2.2895 | 12.613 | 7.65 / 14.62 | 190.79 / 214.39 |
| Santander | 5.125 / 3.0005 | 61.035 | 5.66 / 62.14 | 646.46 / 727.75 |
| IEEE-CIS | 2.7955 / 2.127 | 31.539 | 6.11 / 37.58 | 446.21 / 478.77 |
| Newsgroups | 1.3515 / 23.1665 | 9.991 | 6.08 / 6.47 | 186.93 / 172.78 |
| IMDb | 5.179 / 7.9155 | 50.864 | .26 / .28 | 260.98 / 261.04 |
| MovieLens | .1265 / .129 | .762 | .52 / .29 | 139.06 / 138.62 |
| Rossmann | .7725 / .515 | 6.074 | 8.88 / 8.95 | 334.26 / 342.98 |
| Taxi | 4.1785 / 4.603 | 37.766 | 27.53 / 27.19 | 379.66 / 407.17 |

The largest CPU ratio, on Santander, came with an 81.29 MiB higher
worker peak. A user who keeps the original array also retains a
61.035 MiB snapshot. Payload size follows from the array dimensions;
allocator reuse and sampling affect RSS. A small sampled increase can
coexist with a large live allocation, as on IMDb.

The [recording](parity-prepared.jsonl) uses the same measured build
(`18589e90…`) as the [Digits study](iteration-costs.md#reproduction).
The run stopped after the first five complete cases. The restart
preserved those bytes, verified the build and random order and repeated
IMDb from the start. No partial rounds entered the table. The measured
wheel includes the experimental Lloyd change; none of these workloads
uses K-means. Keep this study separate from the public-array screen.

### Retesting short queries on the proposed release

The two shortest prepared calls took under 2 ms of CPU. We retested
these splits on the proposed release (`a1e13cf8…`) with 64 one-call
workflows or eight ten-call workflows per timed batch. Each workflow
starts with the original CSR matrix and pays for its own snapshot in
the prepared mode. Both paths produced the v9 prediction digest.

| Split | Calls per snapshot | CPU ms per workflow, ordinary / prepared | Paired CPU ratio [range] | Paired elapsed ratio [range] | Wins CPU / elapsed |
|---|---:|---:|---:|---:|---:|
| MovieLens | 1 | .227 / .239 | .963 [.869, 1.071] | 1.689 [.643, 2.325] | 2 / 4 |
| MovieLens | 10 | 2.443 / 1.401 | 1.744 [1.584, 1.932] | 3.352 [1.320, 10.417] | 6 / 6 |
| Rossmann | 1 | 1.251 / 1.347 | .923 [.872, 1.028] | .766 [.390, 1.166] | 1 / 1 |
| Rossmann | 10 | 12.469 / 6.265 | 1.959 [1.793, 2.130] | 1.544 [1.133, 3.142] | 6 / 6 |

For one Rossmann call, median prepared / ordinary time rose **8.38%
on CPU and 30.78% on elapsed time**. Five of six pairs slowed on each
clock. At ten calls both workloads favored preparation in all six pairs
on both clocks. These ratios use pairs from the same round, so they
can differ from the ratio of separately reported medians. With only
two query counts we cannot locate the break-even point. Prefer an
ordinary array for a single prediction. Reuse an owned input when the
same values will be queried repeatedly and the extra copy fits in memory.
[Longer batches](parity-prepared-batches.jsonl)

## Reproducing the diagnostics

Validate the archived controls with the standard library:

```sh
python3 -SB benchmarks/test_benchatlas_parity.py
python3 -SB benchmarks/benchatlas_parity_report.py forest docs/research/parity-isolation.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py forest docs/research/parity-extra.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py roots docs/research/parity-roots.json
python3 -SB benchmarks/benchatlas_parity_report.py time docs/research/parity-time-controls.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py phases docs/research/parity-hist-phases.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py phases docs/research/parity-logistic-phases.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py prepared docs/research/parity-prepared.jsonl
python3 -SB benchmarks/benchatlas_prepared_batches.py docs/research/parity-prepared-batches.jsonl
```

Use the [v9 dependencies](benchatlas-v9/README.md#measure-the-wheels).
`ATLAS` is the verified dataset checkout. Set `OUT` and `SCRATCH` to
existing directories on a private research volume. Use an empty output
directory for each run. Keep source data, row predictions, model states
and temporary arrays outside the checkout. `TEST` is the release library
test executable reported by `cargo test --locked --release --lib --no-run`.
`NEW` contains the installed release wheel. Compile checked-hash bytecode
as in v9. The [other experiments](iteration-costs.md#reproduction) identify
the two different sets of pilot wheels.

```sh
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$SCRATCH"
python -B benchmarks/benchatlas_forest_controls.py "$ATLAS" isolation --output "$OUT/isolation.jsonl"
python -B benchmarks/benchatlas_forest_controls.py "$ATLAS" extra --output "$OUT/parity-extra.jsonl"
python -B benchmarks/benchatlas_roots.py "$ATLAS" "$OUT/parity-extra.jsonl" --output "$OUT/roots.json"
python -B benchmarks/benchatlas_time_controls.py "$ATLAS" --output "$OUT/time.jsonl"
python -B benchmarks/benchatlas_solver_phases.py "$ATLAS" linear --test "$TEST" \
  --scratch "$SCRATCH" --output "$OUT/linear.jsonl"
python -B benchmarks/benchatlas_solver_phases.py "$ATLAS" hist --test "$TEST" \
  --scratch "$SCRATCH" --output "$OUT/hist.jsonl"
python -B benchmarks/benchatlas_prepared.py "$ATLAS" --output "$OUT/prepared.jsonl"
python -SB benchmarks/benchatlas_parity_report.py prepared "$OUT/prepared.jsonl"
python -B benchmarks/benchatlas_prepared_batches.py "$OUT/prepared-batches.jsonl" --atlas "$ATLAS"
```

The feature study starts a fresh worker per method and round, trains
once, then measures one and ten predictions on the same held-out batch.
The prepared path pays for one conversion **inside** each timed workflow.
Conversion alone and a single query with retained input are separate
diagnostics. The warm-up samples RSS; timed calls exclude the sampler.
Each pair reverses order in the next round. Ratios divide ordinary time
by prepared time. A value above one favors preparation. Flag a regression
when both median paired time increases exceed 5% and at least five of six
pairs regress on either clock. Retest short calls before changing defaults.
