# Where the v9 estimators spend time

[Parity study](iteration-parity.md) · [v9 controls](benchatlas-v9/README.md)
· [Evidence index](scientific-iteration.md)

The best place to look depends on the workload. On MovieLens a Ridge
solve took 163 ms of process CPU after copying its input in 0.41 ms.
On IMDb, preparing the training matrix took almost as much CPU as fitting
MultinomialNB on the prepared values. On Digits a faster K-means fit
came with two prediction regressions, so the proposed release keeps
the previous implementation.

**Scope.** These are experiments on one Apple M5 Pro. Host contention,
swap pressure and pauses reading the dataset volume were substantial.
The phase profiles locate work within a fit. The component studies time
separate calls in one worker per case. Only the paired studies compare
versions within rounds. We report both clocks and keep this evidence
separate from the earlier paper measurements.

The [follow-up profiles](component-profiles.md) separate rejected
logistic trials, tree split scans and sparse text normalization on
the same v9 inputs. They also include all nine Extra Trees holdouts.

## Logistic regression

The [native profile](parity-logistic-phases.jsonl) covers six complete
splits, with a warm-up and three timed fits each. The
[evaluation timer](../../src/linear_model/logistic.rs) covers the
objective and gradient together, including the penalty. In
[L-BFGS](../../src/lbfgs.rs) one call establishes the initial objective
and each accepted step takes one more. Subtract these from the call
count to get the number of extra line-search evaluations. This first
recording omitted individual durations. The [second profile](component-profiles.md#logistic-line-search)
records each trial on both clocks.

Times below are elapsed milliseconds. Each share is the median of
three within-fit fractions. Query means one native probability matrix
for all held-out rows. The Python wrapper, data loading and scoring
are outside these intervals.

| Split · train / query rows | Steps / calls | Extra evaluations | Share of fit | ms per evaluation, median [range] | Query ms |
|---|---:|---:|---:|---:|---:|
| Fraud · 227,845 / 56,962 | 18 / 22 | 3 | 99.46% | 38.77 [38.25, 66.26] | 3.07 |
| HAR · 7,352 / 2,947 | 123 / 140 | 16 | 99.17% | 85.93 [66.71, 290.21] | 27.08 |
| Santander · 160,000 / 40,000 | 8 / 9 | 0 | 95.32% | 58.50 [53.94, 109.38] | 17.63 |
| Porto Seguro · 476,169 / 119,043 | 14 / 15 | 0 | 98.51% | 141.99 [79.48, 168.25] | 18.00 |
| IEEE-CIS · 472,431 / 118,109 | 108 / 120 | 11 | 99.78% | 65.45 [49.64, 216.09] | 15.15 |
| CoverType · 464,809 / 116,203 | 188 / 198 | 9 | 99.91% | 364.79 [235.68, 392.66] | 80.81 |

All six probability digests and iteration counts matched v9 at `tol=1e-4`
and `max_iter=500`. The first CoverType attempt failed the combined
time and output check. Its original temporary results were unavailable
for diagnosis. We retained the first five complete cases and reran
CoverType with the same test binary, inputs and settings. The rerun
passed every timing check and reproduced all 813,421 probabilities.
The cause of the initial failure remains unknown.

Repeated objective evaluations dominate training even where there were
no rejected steps. Tightening the tolerance previously reduced ranking
differences while lowering Fraud AP in both engines
([stopping study](solver-stopping.md)). For prediction, the earlier
[wrapper comparison](logistic-query.md) reduced Santander's incremental
RSS but increased response time when only the block size changed.
Neither observation justifies changing the solver defaults.

The separate [native pilot](https://github.com/dmoliveira/scikit-learn-in-rust/commit/128b7ec4bc6967f8931bfb23ba896d26a9a910c9)
reuses one partial gradient on a single thread and gathers derivatives
once per eligible wide histogram node. We compared it with a control
using identical Python wrappers. The [boundary checks](../../benchmarks/benchatlas_pilot_checks.py)
matched on six weighted binary logistic fits, with and without an
intercept. We checked the objective, gradient and probabilities against
independent calculations.

### Single-thread gradients on the risk datasets

**Keep the previous implementation.** Bank used less CPU and elapsed
time to train in all six pairs. That result did not carry over to
IEEE-CIS, the most expensive fit. The pilot left all four ranking
deficits unchanged. In all 24 rounds each engine reproduced its own
v9 probabilities, scores and optimizer step counts.

The pilot keeps the same row groups and reduction order. A single
thread reuses one gradient across groups. On IEEE-CIS this reduces
the partial results from 64 arrays of 37 doubles (18,944 bytes for
losses and gradients) to one array of 36 doubles (288 bytes) and a
running loss. This saves little space relative to a 472,431 × 35
matrix. It also avoids scheduling the groups through Rayon.

Ratios below are **previous experimental Rust / pilot**, median
[range] of six pairs. Each engine used one warm-up and three timed
public calls per phase. Scores and steps read **Rust / scikit-learn**.

| Split · metric ↑ | Score | Steps | Fit CPU [range] | Fit elapsed [range] | Prediction CPU [range] | Prediction elapsed [range] |
|---|---:|---:|---:|---:|---:|---:|
| Fraud · AP | .737544 / .740412 | 18 / 22 | 1.068 [.982, 1.101] | 1.419 [.868, 3.573] | .959 [.889, 1.194] | .545 [.148, 2.226] |
| IEEE-CIS · AUC | .768767 / .770620 | 108 / 100 | .960 [.842, 1.108] | 1.039 [.286, 2.913] | .928 [.828, 1.364] | .768 [.352, 3.854] |
| Bank · AP | .410906 / .410914 | 12 / 12 | 1.063 [1.030, 1.107] | 2.176 [1.289, 3.531] | .982 [.762, 1.065] | .803 [.256, 3.737] |
| Home Credit · AUC | .737887 / .737893 | 20 / 21 | 1.006 [.911, 1.036] | 1.226 [.403, 2.543] | 1.027 [.837, 1.174] | .649 [.526, 1.290] |

The pilot used less CPU in 17 of 24 fit pairs and less elapsed time
in 16. The corresponding prediction counts were 11 and 7, although
the prediction code was unchanged. No phase crossed the two-clock
regression threshold against the previous wheel on these four splits.
The [short-call comparison](#short-logistic-fits-on-veterans) below did
find a regression. These results do not support a general speedup.

The first two columns below give **scikit-learn / pilot** paired
ratios. The memory columns are medians in MiB, in order **previous
Rust / pilot / scikit-learn**. Worker peak takes the larger sampled
phase peak in each round. Each increase uses its own starting RSS.

| Split | Fit CPU / elapsed | Prediction CPU / elapsed | Worker peak | Fit increase | Prediction increase |
|---|---:|---:|---:|---:|---:|
| Fraud | 1.066 / .966 | .901 / .068 | 206.17 / 207.00 / 202.17 | 64.48 / 62.70 / 15.02 | 4.23 / 4.40 / .44 |
| IEEE-CIS | .789 / .944 | .726 / .114 | 351.27 / 343.99 / 265.99 | 264.84 / 258.44 / 107.21 | 36.81 / 20.99 / 20.88 |
| Bank | 1.135 / .922 | 1.187 / .136 | 100.37 / 101.46 / 137.88 | 16.68 / 16.83 / 2.23 | 3.67 / 3.69 / .03 |
| Home Credit | 1.046 / .853 | .777 / .066 | 207.09 / 206.96 / 204.96 | 66.73 / 67.30 / 19.12 | 5.36 / 4.23 / .34 |

On IEEE-CIS, scikit-learn used less CPU in all six fits and queries.
Median training CPU was 1,499 ms versus 1,914 ms in the pilot. Its
prediction took 3.19 ms of CPU and 4.08 ms elapsed, versus 4.61 and
59.40 ms. Host contention makes the elapsed difference especially
hard to interpret. [All trials](parity-linear.jsonl) ·
[Stopping criteria and ranking quality](solver-stopping.md)

### Short logistic fits on Veterans

Each of five stratified subject folds uses mirrored training pairs.
The prediction call scores 27 or 28 held-out subjects. Each engine
reproduced its own v9 probability hashes and took eight optimizer
steps on every fold. The concordance index agreed across engines.
We used three timed batches of eight public fits and three of 512
public probability calls. A fresh worker per engine per round ran
the five folds in order. The 30 fold-round comparisons share six
engine orders and overlapping training subjects.

The first two ratios compare the previous experimental Rust wheel
with the serial-gradient pilot. The last two compare scikit-learn
with the pilot. All are paired medians of **process CPU time**;
brackets give the range across rounds.

| Fold · comparable test pairs | C-index ↑ | Rust fit [range] | Rust prediction [range] | scikit-learn fit | scikit-learn prediction |
|---|---:|---:|---:|---:|---:|
| 1 · 356 | .676966 | 1.238 [1.106, 1.354] | .985 [.909, 1.430] | 1.486 | 33.010 |
| 2 · 356 | .699438 | 1.278 [1.216, 1.364] | 1.085 [.649, 1.757] | 1.797 | 43.961 |
| 3 · 342 | .722222 | 1.297 [1.125, 1.416] | 1.058 [.986, 1.421] | 1.564 | 30.857 |
| 4 · 324 | .706790 | 1.196 [.841, 1.244] | .905 [.683, 1.108] | 1.653 | 36.077 |
| 5 · 328 | .762195 | 1.241 [1.119, 1.514] | .869 [.758, 1.325] | 1.595 | 35.875 |

The pilot used less training CPU in 29 of 30 pairs against previous
Rust, including all 12 for folds 1 and 5. It won 28 elapsed pairs.
Median fit CPU was 3.49–3.72 ms per call, including the public wrapper.
Converting the training matrix alone took 28–36 µs. For prediction,
converting the test matrix took .61–.69 µs, the native probability call
on owned rows .75–.82 µs, and the ordinary query 2.68–2.87 µs. These
are separate timings. Against scikit-learn, 29 of 30 prediction pairs
cleared 10× on both clocks. This result concerns tiny repeated queries;
large risk datasets exercise different memory and computation costs.

Fold 4 crossed the prediction regression threshold against previous
Rust: 10.47% more CPU and 14.41% more elapsed time at the paired
medians, with five CPU pairs slower. The absolute CPU medians were
2.66 and 2.87 µs. Fold 5 also had slower medians but only four slower
pairs on each clock. All five median worker peaks were higher on the
pilot (146.51–151.38 MiB) than on previous Rust (145.05–149.00 MiB).
Workers loaded both Python libraries for the Rust runs and retained
allocations between folds. Use the [recording](parity-veterans.jsonl)
to compare like phases within this study.

## Histogram boosting: gathering derivatives once

Only HAR, with 561 features, could use the new path. It packs the row
index, gradient and Hessian for nodes with 256–8,192 rows, at least 32
four-column blocks and nonconstant curvature. This uses at most 192 KiB
of scratch on this host. The existing binary-indicator loop still has
priority. The other six inputs have at most 50 features and serve as
controls. Each fit used 40 stages, 15 leaves at most, 64 bins and no
early stopping. All seven prediction hashes matched the previous Rust
wheel and v9.

The [native profile](iteration-parity.md#where-histogram-training-spends-time)
motivated this experiment. In separate checks the two wheels agreed on
20 classification and regression cases covering gain ties, missing values,
weights and the loop boundaries. Six more cases tested a child with 128
rows, varying its curvature sum across the `0.001` cutoff and the minimum
leaf size between 128 and 129. We checked both ordinary and binary
indicator blocks against the expected Newton step or unsplit prediction.
Two multiclass fits, using all 135 features or sampling 128 of 256,
matched at all five stages for both raw scores and probabilities. The
next four draws from each caller's random stream also matched.

Ratios are **control / pilot** in six reversed-order rounds with three
timed calls per phase. Brackets give the range. The fit and prediction
columns compare the two Rust builds. The last column uses scikit-learn
as the control and gives CPU ratios for fit / prediction.

| Case · Rust quality | Fit CPU [range] | Fit elapsed [range] | Prediction CPU | vs scikit-learn |
|---|---:|---:|---:|---:|
| HAR · macro F1 .928265 | 1.039 [.986, 1.069] | 1.322 [1.000, 1.615] | 1.201 | .704 / 4.990 |
| Fraud · AP .722263 | .950 [.898, .999] | .591 [.255, 1.058] | 1.013 | .552 / 1.572 |
| Breast Cancer · AUC .996362 | .999 [.909, 1.059] | .746 [.312, 1.178] | 1.130 | 4.017 / 6.427 |
| Concrete · RMSE 5.477883 | 1.053 [.822, 1.298] | .612 [.270, 1.413] | 1.068 | 5.315 / 2.534 |
| Bike · MAE 74.225283 | 1.020 [.813, 1.242] | 1.670 [.318, 9.990] | 1.215 | 1.274 / 4.466 |
| Housing · RMSE 56578.521862 | .974 [.578, 1.413] | .843 [.382, 3.946] | 1.041 | 1.470 / 4.200 |
| Bank · AP .460730 | 1.023 [.916, 1.116] | 1.486 [.681, 3.132] | 1.016 | .801 / 5.523 |

HAR fit CPU fell in four pairs. Its paired median reduction was 3.73%,
while scikit-learn still used less training CPU in **all six** pairs
and had macro F1 .927594. The median of each worker's larger phase
peak was 144.41 / 145.31 / 207.74 MiB (previous / pilot / scikit-learn).
Fit RSS increases were 38.82 / 38.62 / 33.63 MiB. The pilot used less
prediction CPU than scikit-learn in all 42 pairs across seven cases.
Prediction code was unchanged, so this comparison cannot establish a
benefit from packing derivatives.

The **Fraud control** triggered the regression rule: pilot / previous
fit time rose 5.31% on CPU and 69.51% on the elapsed clock at the
paired medians. All six CPU pairs slowed. The median worker peak fell
from 225.18 to 203.62 MiB but the median fit increase rose from 80.20
to 83.64 MiB. The new loop cannot run on these 30 columns. The experiment
cannot separate scheduling, compiler effects and the cost of testing
the branch. With a small HAR improvement and an unexplained control
regression, we kept the change experimental.
[All trials and phase measurements](parity-hist.jsonl)

## Components of a public call

The [runner](../../benchmarks/benchatlas_binding_costs.py) verifies the
input and target digests, source metadata, model settings and v9 Rust
prediction digest on each of 18 cases. A fresh process per case samples
RSS during a warm-up for each operation, then runs three calls without
the sampling thread. Tables give medians in **ms of process CPU**;
the first table also includes elapsed time. Each operation uses the
same worker after the previous one. Individual measurements can overlap
in what they compute and can reuse allocations. Do not add them or
subtract one timing from another to infer unmeasured costs.

### Ridge regression

| Train × columns / query | Public fit CPU / elapsed | Products or CSR preparation | Solve | Public response CPU / elapsed | Maximum reference error |
|---|---:|---:|---:|---:|---:|
| Bike · 13,903 × 7 / 3,476 | 0.688 / 1.756 | 0.563 | 0.003 | 0.028 / 0.028 | 1.30e−11 |
| Bike calendar · 13,903 × 75 / 3,476 | 8.523 / 9.156 | 8.324 | 0.034 | 0.165 / 0.164 | 1.18e−11 |
| Ames · 1,168 × 301 / 292 | 12.257 / 24.295 | 9.975 | 1.943 | 0.114 / 0.232 | 5.88e−13 |
| MovieLens · 80,000 × 2,593 / 20,000 | 165.098 / 294.726 | 0.407 | 163.045 | 0.211 / 0.210 | 1.26e−7 |

For dense inputs we timed `NormalEquations` construction and the solve
at penalty one separately. We checked each prediction against an
augmented least-squares solution. Constructing products cost more CPU
than solving in all three cases.

MovieLens has two indicators per training row. The triangular count
table would have 3,363,121 slots for 160,000 stored values. The
[indicator solver](../../src/linear_model/ridge/indicator.rs) therefore
falls back to the matrix-free solver. Here the solve column includes
that full fit on an owned input. The independent sparse reference took
30 preconditioned iterations on a Gram matrix with 162,593 entries.
Its maximum residual was `1.74e-12` or less. The public prediction
matched v9 (RMSE 0.953641) within the study's `1e-5` reference tolerance.
The original dense and sparse checks on the other eight Ridge cases
retain their stricter thresholds. [Measurements](parity-costs-ridge.jsonl)

The [two-indicator experiment](iteration-sparse.md) changes the storage
of the cross-products. It tests the same MovieLens split against both
the previous Rust fit and two scikit-learn solver settings.

### Ridge classification

Both 512-row and 2,048-row outer blocks reproduced every label and
margin across **70,603 queries**. The unblocked owned margins also
agreed with the exported coefficients and intercepts at relative and
absolute tolerance `1e-9`. First maximum uses NumPy on those margins.
It includes the mapping back to the original labels. Each outer block
calls the public API, which may further divide large arrays internally.

| Split · queries × columns | Public | Copy | Owned margins | First maximum | Owned labels | 512 / 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 · 10,000 × 192 | 2.378 | 0.395 | 1.719 | 0.139 | 1.769 | 4.488 / 1.984 |
| Fashion-MNIST · 10,000 × 784 | 9.485 | 3.825 | 7.571 | 0.191 | 7.358 | 10.371 / 8.793 |
| OGBN-Arxiv · 48,603 × 128 | 16.036 | 2.093 | 12.541 | 1.538 | 13.254 | 13.564 / 15.449 |
| ESC-50 · 400 × 128, median of five folds | 0.187 | 0.017 | 0.113 | 0.019 | 0.126 | 0.160 / 0.191 |

The larger block used less CPU on CIFAR and Fashion; the smaller block
used less on Arxiv. Every ESC fold fits in one block at either size, yet
its times varied. Keep the [existing block policy](ridge-query.md).
[Measurements](parity-costs-labels.jsonl)

#### When two products cancel

We found a two-feature example where switching between dense and CSR
queries changes the class. Fit `RidgeClassifier(fit_intercept=False)`
on the two rows of `np.eye(2)` with labels `[0, 1]`. The default penalty
is one. The two stored slopes have equal magnitude and opposite sign,
so the exact margin for `[3., 3.]` is zero.

| Build | Dense margin → label | CSR margin → label |
|---|---:|---:|
| Previous and proposed Rust | `5.55e-17` → 1 | `0` → 0 |
| scikit-learn 1.10.0 | `0` → 0 | `1.11e-16` → 1 |

Both libraries select class 1 only for a positive computed margin. A
product rounded before addition can cancel exactly, while a fused
multiply-add can retain the rounding error from the first product.
The result depends on the arithmetic used by each kernel and platform.
The [regression test](../../tests/test_prepared_input.py) checks that
preparation preserves each format's computed margins and labels, even
at large magnitudes. It also checks a zero row and points on either side
of the boundary. We kept the existing decision rule: applying a fixed
tolerance would also change some genuinely positive margins.

### Extra Trees

Each forest used 32 trees and depth limit 16. The copy control creates
a column-major NumPy array from the training matrix. We checked the
number of occupied leaves against `apply` and saved a digest of the
training leaf assignments together with every depth and leaf count.

| Split | Nodes | Copy | Public fit | Response | Fit / response RSS increase, MiB |
|---|---:|---:|---:|---:|---:|
| Bike | 272,038 | 0.146 | 372.235 | 9.619 | 17.03 / 0.22 |
| Housing | 293,462 | 0.326 | 951.971 | 24.763 | 19.69 / 0.19 |
| Bank | 109,224 | 4.373 | 1,091.789 | 20.044 | 23.67 / 3.66 |
| MolHIV | 24,024 | 12.610 | 1,041.645 | 7.894 | 34.34 / 3.95 |

The copy control was small compared with fitting. MolHIV took more
CPU to train than Bike despite having fewer than a tenth as many nodes.
Split scans and node allocation remain combined in the public timings.
These results cover four cases. The [native follow-up](component-profiles.md#extra-trees)
times both operations across all nine. [Measurements](parity-costs-trees.jsonl)

### Sparse text

| Split · train / query | Fit | Prepare train / owned fit | Response | Prepare query / owned response | Reference scores / softmax |
|---|---:|---:|---:|---:|---:|
| Newsgroups · 11,314 / 7,532 | 10.155 | 1.876 / 9.041 | 25.979 | 1.439 / 25.104 | 19.792 / 1.106 |
| IMDb · 25,000 / 25,000 | 13.076 | 5.831 / 6.860 | 14.545 | 4.576 / 7.507 | 20.195 / 1.172 |

These are canonical CSR matrices. Preparation covers validation and
transfer to Rust. The score products and softmax are independent SciPy
controls. On 20 Newsgroups the owned query still used 25.1 ms. On IMDb,
training and query transfer both warrant attention. Newsgroups had
224 empty query rows, IMDb none. Class order, counts, priors, feature
log probabilities and predictions matched between input modes. Rust
and scikit-learn tied on macro F1 (0.671604) and accuracy (0.818960),
respectively. [Measurements](parity-costs-text.jsonl) ·
[Duplicate and incremental tests](../../tests/test_prepared_input.py) ·
[Rust accumulation and normalization](component-profiles.md#sparse-text)

### What the memory sampler can resolve

We took four no-copy measurements per worker: one before training,
then one at each of ⅛, ½ and all query rows after the other operations.
Of 72 increases, 61 were 0.03125 MiB and nine were 0.046875 MiB. Two
initial measurements reached 0.1875 MiB (CIFAR) and 1.484375 MiB
(Fashion). The sampler and allocator both affect the observed change.

For dense float64, one owned payload uses `8 × rows × columns` bytes.
For CSR on a 64-bit host the arrays use `8 × (rows + 1 + 2 × nnz)`.
An IMDb training payload is 52.31 MiB; the public fit added 54.72 MiB.
Preparing all query rows later added 50.77 MiB, close to their 50.86 MiB
payload. Repeating the full copy after the size sweep added just 0.03
MiB. A small RSS increase cannot establish that a copy was avoided.
Each recording includes starting RSS, sampled peak and increase. The
size sweep shares a worker within a case. The next experiment starts
new workers at every size.

### Fresh workers at three sizes

We varied the first ⅛, ½ and all training rows for MolHIV Extra Trees
and the same fractions of the query for Amazon Ridge. The other matrix
stayed fixed. Each of six reversed-order rounds started three processes:
Rust, scikit-learn and a control. The control first returned a reference
to the existing matrix, then made a column-major copy for MolHIV or
prepared a Rust input for Amazon. Estimator processes never ran these
controls. Prediction starts after fitting in the same estimator process.
The [recording](parity-cold-rss.jsonl) contains 108 workers, each with
a sampled warm-up and three separate timed calls per phase.

All numbers are MiB. Payload is one float64 input of the indicated
size. The next three columns give sampled increases over the phase's
own start, median [range]. Worker peak is the median of the larger
fit and query peaks in each round.

| Phase · rows | Payload | Copy control | Rust | scikit-learn | Worker peak, Rust / scikit-learn |
|---|---:|---:|---:|---:|---:|
| MolHIV fit · 4,112 | 3.765 | 3.812 [3.812, 3.828] | 5.789 [5.703, 6.031] | 3.312 [2.891, 4.578] | 76.52 / 141.02 |
| MolHIV fit · 16,450 | 15.060 | 15.109 [14.984, 29.125] | 18.109 [17.422, 21.312] | 10.492 [9.844, 15.578] | 101.41 / 154.09 |
| MolHIV fit · 32,901 | 30.122 | 35.109 [30.172, 46.844] | 36.836 [34.031, 44.266] | 25.594 [21.562, 52.266] | 129.19 / 170.41 |
| Amazon query · 14,054 | .643 | .891 [.891, .906] | .188 [.188, .828] | .031 [.031, .047] | 76.32 / 130.96 |
| Amazon query · 56,216 | 2.573 | 2.922 [2.828, 3.172] | .188 [.188, .203] | .484 [.484, .922] | 79.21 / 133.99 |
| Amazon query · 112,433 | 5.147 | 6.062 [5.797, 6.109] | 5.367 [5.359, 6.094] | 1.016 [.484, 1.344] | 86.19 / 136.03 |

In 29 of 36 no-copy controls the measured increase was at most
.03125 MiB. The median was .03125 MiB and the maximum .4375 MiB.
These observations describe variation in this control. They cannot
bound short peaks missed by sampling. Even the isolated 30.12 MiB copy
had a 16.67 MiB spread. MolHIV's full training increase was higher for
Rust in four pairs, by a median 9.24 MiB across all six. The 4,113-row
probability matrix needs .063 MiB and belongs to the later query.

Amazon's full public query added **4.34 MiB more** in the median pair.
All six differences exceeded 4 MiB. The output alone needs .858 MiB.
The input copy is large enough to explain the difference, although the
experiment cannot attribute individual allocations. At half size the
direction reversed. Retained buffers and sampling make a direct
subtraction of payload sizes unreliable.

Both engines reproduced their full-size v9 output hashes. MolHIV ROC
AUC was .764042 / .757127 and Amazon NDCG@10 was .018625 for both.
The smaller inputs check scaling only. Full-size paired scikit-learn /
Rust CPU ratios were 1.393 [1.372, 1.625] for MolHIV training and 1.392
[1.126, 2.405] for Amazon prediction. Elapsed ratios were 1.704
[.604, 1.977] and 2.195 [1.122, 4.165]. The full Rust Amazon prediction
took .778 ms of CPU at the median. A longer batch would be needed
to support a timing decision.

## Why the short-row Lloyd change stayed experimental

The [pilot](https://github.com/dmoliveira/scikit-learn-in-rust/commit/e43bf6aa4db4428eb6adb9999f3452e4ea534833)
extended the matrix product in the unweighted Lloyd step to 32–255
features on one thread. In the [five-case comparison](parity-lloyd.jsonl),
both Rust builds reproduced their v9 labels, centers, inertia and
iteration counts. Scikit-learn returned exactly the same labels as
Rust on every case. The comparisons use identical starting centers,
one initialization, a limit of 30 steps and ten clusters. Each round
uses the median of three public calls.

The table gives paired **previous Rust / pilot** ratios across six
rounds, median [range]. Peak is the median of each round's larger
fit and prediction RSS, in MiB. The last column includes scikit-learn.

| Input · ARI ↑ | Steps | Fit CPU | Prediction CPU | Worker peak, previous / pilot / scikit-learn |
|---|---:|---:|---:|---:|
| Digits 42 · .515027 | 26 | 1.997 [1.681, 4.327] | .903 [.830, 2.290] | 66.18 / 68.27 / 130.06 |
| Digits 43 · .472154 | 17 | 2.147 [1.572, 3.519] | 1.085 [.787, 1.973] | 65.88 / 67.57 / 129.85 |
| Digits 44 · .533373 | 23 | 2.109 [1.706, 2.569] | .929 [.636, 1.065] | 66.10 / 68.30 / 119.84 |
| MNIST pixels · .403808 | 30 | .987 [.801, 1.144] | .903 [.678, 1.550] | 819.10 / 818.89 / 842.12 |
| MNIST PCA32 · .399322 | 30 | 1.966 [1.142, 2.303] | .933 [.655, 1.167] | 99.73 / 98.00 / 160.87 |

MNIST has 60,000 training rows and 10,000 test rows. The 784-pixel
case already used the wide path. Its training CPU ratios straddled
one. With 32 components the pilot used less training CPU in all six
rounds. Elapsed fit ratios were .904 [.461, 1.384] for pixels and
1.791 [.787, 7.720] for PCA32. Against scikit-learn, median fit CPU
ratios were .880 and 1.397, and prediction CPU ratios .645 and .798.

Both MNIST inputs raised prediction concerns. In the direction
**pilot / previous**, median CPU and elapsed increases were 10.7%
and 53.7% on pixels, 7.8% and 104.2% on PCA32. Five of six elapsed
pairs slowed on each. We compute increases from the six individual
ratios in that direction. With an even number of rounds, inverting a
median can give a different value. After the first run stopped, the
restart retained the three complete Digits cases byte for byte and
began again with MNIST pixels.

### Longer Digits calls

We retimed these short calls in batches of eight fits and 128 predictions
on 1,797 rows × 64 features. Each round takes the median of three batches.

Ratios are the median [minimum, maximum] of six paired **previous
Rust / pilot** times. Values above one favor the pilot. Worker peak
is the median of each round's larger sampled fit and response RSS.
The right column uses both clocks, as defined below.

| Seed · ARI ↑ | Fit CPU | Response CPU | Response elapsed | Worker peak MiB, previous / pilot | Response regression |
|---|---:|---:|---:|---:|---|
| 42 · .515027 | 2.038 [1.326, 2.460] | .995 [.765, 1.300] | .993 [.530, 26.249] | 141.71 / 146.40 | No |
| 43 · .472154 | 2.096 [2.024, 2.493] | .902 [.615, 1.052] | .616 [.150, 1.878] | 135.38 / 146.48 | Yes |
| 44 · .533373 | 1.341 [1.102, 2.288] | .769 [.614, 1.100] | .406 [.103, 1.821] | 132.91 / 143.22 | Yes |

The pilot used less CPU to fit in all 18 pairs. Prediction used more
CPU in five of six rounds on both seeds 43 and 44. We flagged a
regression if both median paired time increases exceeded 5% and at
least five of six pairs slowed on either clock. The optimization
changes training, and these builds also differ in their wrappers.
Host contention and build differences prevent attributing the slower
responses to the Lloyd loop. The evidence was sufficient to withhold
the change. [Longer batches](parity-lloyd-batches.jsonl)

### Repeating Lloyd with identical Python wrappers

**Keep the short-row change experimental.** On Digits seed 43, public
prediction took 5.54% more CPU and 9.96% more elapsed time at the paired
median. Four CPU pairs and five elapsed pairs slowed, meeting the rule
above. The elapsed changes ranged from −31.78% to +80.05%. The larger
batch check did not reproduce the increase. Only the training path changed,
so these measurements cannot identify the cause of the prediction result.

The [control](https://github.com/dmoliveira/scikit-learn-in-rust/commit/85c6de7da7fe2351bf449a6364030f04fe6334f9)
and [pilot](https://github.com/dmoliveira/scikit-learn-in-rust/commit/4a51197f73abe122070cec52a062ab972a2d763d)
share the checked Python source digest `1be78f864d4564c1…`. The release
extensions start `3b84ae8a6acde2b8…` and `e576bbd1b17ec37e…`. The pilot
permits blocked products for unweighted dense inputs with 32–255 features,
at least 1,024 rows and 8–64 centers on one macOS worker. Uncertain steps
fall back to the ordered scan. The 784-pixel case checks the existing wide path.

In the [public calls](lloyd-matched-public.jsonl), all three engines
agreed on the 25,391 assignments across five cases. Both Rust wheels
reproduced the v9 full-width center hashes, inertia and iteration counts.
The Digits rows are the full dataset, reused for scoring at three seeds.
MNIST uses its official split. The 32-component PCA fit used training
rows only and took place outside KMeans timing. The shared transform and
fit took 414 ms together. All four short-row fits beat scikit-learn on
both clocks in all six rounds. No prediction reached that standard.

Each pair below is **CPU / elapsed**. Fit ratios compare scikit-learn
to the pilot; larger is faster for the pilot. Percentage changes compare
the pilot to the Rust control, `100 × (pilot / control − 1)` within a
round. Each cell reports the median of six rounds. Peak is the median
of the larger sampled phase RSS per worker, in MiB.

| Case · ARI ↑ | Fit ratio vs scikit-learn | Fit change % | Prediction change % | Peak: control / pilot / scikit-learn |
|---|---:|---:|---:|---:|
| Digits 42 · .515027 | 1.598 / 1.605 | −62.60 / −61.05 | −4.33 / −2.43 | 66.55 / 68.01 / 130.12 |
| Digits 43 · .472154 | 1.549 / 1.477 | −54.49 / −49.42 | +5.54 / +9.96 | 66.52 / 69.20 / 130.29 |
| Digits 44 · .533373 | 1.698 / 1.695 | −64.24 / −64.47 | +4.13 / +5.72 | 66.20 / 66.48 / 129.30 |
| MNIST pixels · .403808 | 1.004 / 1.004 | −0.27 / −0.24 | +0.07 / +0.03 | 827.46 / 827.27 / 910.19 |
| MNIST PCA32 · .399322 | 1.789 / 1.788 | −57.72 / −57.60 | −4.29 / −2.72 | 98.59 / 98.83 / 160.28 |

The [longer runs](lloyd-matched-batches.jsonl) repeat eight fits and
128 predictions per timing, with three timings per phase. Median Digits
prediction changes for seeds 42, 43 and 44 were −0.49 / −0.65%,
−0.55 / −0.45% and −0.43 / −0.52%. On seed 43 the elapsed range still
spanned −5.76% to +27.12%. Fit CPU fell 58–62% across these batches.
Run the checker below for absolute times, ranges, slower-pair counts
and phase memory increases. The timing evidence comes from one M5 Pro.

#### Native short-row costs

The [native replay](lloyd-matched-native.jsonl) times the **control**
algorithm on each frozen short input. An ignored release test first
fits without timers, then checks each instrumented run against that fit.
The coordinator verifies the same label and center hashes as the wheel.
The first search allocates the assignments. Subsequent searches include
packing centers, scanning distances, checking for label changes and
reducing inertia. Updates accumulate rows and masses and form new centers.
The step counter includes a final check with no update on Digits.

Median **CPU / elapsed ms** across three runs, summing repeated phases
within a run. Input preparation, movement checks and output validation
are outside these intervals. Short intervals include timer overhead.
These separate runs do not decompose a public wheel time by subtraction.

| Case | Updates | Tolerance | First search | Center updates | Later searches | Query |
|---|---:|---:|---:|---:|---:|---:|
| Digits 42 | 25 | .549 / .547 | .356 / .355 | 1.277 / .955 | 8.259 / 8.184 | .276 / .270 |
| Digits 43 | 16 | .535 / .533 | .360 / .355 | .780 / .618 | 5.321 / 5.278 | .329 / .329 |
| Digits 44 | 22 | .172 / .172 | .127 / .132 | .461 / .329 | 2.583 / 2.562 | .120 / .115 |
| MNIST PCA32 | 30 | 2.844 / 2.842 | 1.959 / 1.951 | 7.519 / 7.507 | 58.407 / 58.239 | .328 / .328 |

Later searches dominated all four runs. On this 64-bit host, the assignment
buffer holds 28,752 bytes on Digits and 960,000 bytes on PCA32. Packed
centers and the update sums each hold 5,120 and 2,560 bytes respectively,
plus 80 bytes for the ten counts. Movement bounds were disabled. These
are individual buffer sizes; they need not be live together.

#### Reproduce the matched comparison

Use the [v9 environment](benchatlas-v9/README.md) including pandas and
PyArrow. Build both revisions with `maturin 1.17.1` and `--release --locked`.
Install each wheel in its own directory (`OLD`, `NEW`), then compile its
wrappers with `python -m compileall -f --invalidation-mode checked-hash`.
Use the current checkout for the recorder and release test. Set `TEST` to
the lib-test executable printed by Cargo; `SCRATCH` holds private, temporary
comparison buffers. `OUT` must have fresh destinations.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH="$NEW" python -B benchmarks/benchatlas.py "$ATLAS" --datasets digits mnist \
  --tol 1e-4 --three-way --baseline "$OLD" --check-bytecode --rounds 6 --repeats 3 \
  --old-revision 85c6de7da7fe2351bf449a6364030f04fe6334f9 \
  --new-revision 4a51197f73abe122070cec52a062ab972a2d763d \
  --verify-screen docs/research/benchatlas-v9/screen.jsonl --output "$OUT/lloyd-matched-public.jsonl"
python -B benchmarks/benchatlas_lloyd_batches.py "$ATLAS" --baseline "$OLD" --rust "$NEW" \
  --output "$OUT/lloyd-matched-batches.jsonl"
cargo test --release --locked --lib --no-run
python -B benchmarks/benchatlas_short_rows.py "$ATLAS" --test "$TEST" --scratch "$SCRATCH" \
  --output "$OUT/lloyd-matched-native.jsonl"
python3 -SB benchmarks/benchatlas_short_rows_report.py "$OUT"
```

An interrupted attempt lacked the two optional package versions and was
excluded. A fresh run stopped when the dataset volume disconnected.
The [resume command](#reproduction) validated its three complete Digits
records and kept them byte for byte. Both MNIST cases then ran in full.
Omit `"$OUT"` from the last command to check the published files offline.

## Reproduction

Use the [v9 environment](benchatlas-v9/README.md#measure-the-wheels)
and separate release installations with checked-hash bytecode. Supply
`ATLAS`, `SCRATCH` and `OUT` as in the
[parity protocol](iteration-parity.md#reproducing-the-diagnostics).
First, validate the aggregate recordings without the data:

```sh
python3 -SB benchmarks/benchatlas_parity_report.py phases docs/research/parity-logistic-phases.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py linear docs/research/parity-linear.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py hist docs/research/parity-hist.jsonl
python3 -SB benchmarks/benchatlas_veterans.py docs/research/parity-veterans.jsonl
python3 -SB benchmarks/benchatlas_cold_rss.py docs/research/parity-cold-rss.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py cluster docs/research/parity-lloyd.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py batches docs/research/parity-lloyd-batches.jsonl
for study in ridge labels trees text; do
  python3 -SB benchmarks/benchatlas_parity_report.py costs "docs/research/parity-costs-$study.jsonl"
done
```

Set `OLD` to the installation for `d5d955f8`, `NEW` to `7260e4da`,
`LLOYD` to `e43bf6aa` and `PILOT` to `128b7ec4`. The component studies used the `e43bf6aa`
estimator code (native digest prefix `7c018d33`). The paired Digits
and snapshot measurements used a build with the Lloyd change
(`18589e90`); the gradient and histogram trial used `e72af67e`.
These last two builds predate two weight checks in `metrics.py` and
used identical wrappers. The workers score via the pinned scikit-learn
package. Rebuild both paired wheels with the same wrappers. Binary
hashes can differ across rebuilds; never mix builds within a study.

The first 16 hexadecimal characters of each SHA-256 identify the
artifacts used here. The wrapper digest covers sorted relative paths
and file contents as in the [worker check](../../benchmarks/atlas/builds.py).
The control and proposed release rows refer to estimator sources;
benchmark drivers and reports are run from this branch.

| Role | Estimator revision | Wheel | Native extension | Wrappers |
|---|---|---|---|---|
| Screen control | `19ceb163` | `af3a7ef34f88fc01` | `d7006e62545c846a` | `383fdb1f31a09268` |
| Previous Rust | `d5d955f8` | `619687a7a6d13e2f` | `00b65293c7e13100` | `8ac07c3169ca50cc` |
| Proposed release | `7260e4da` | `5aab926bfc150ff8` | `a1e13cf855582bba` | `82375cfbcc335770` |
| Forest, time, snapshot and Lloyd studies | `e43bf6aa`¹ | `1be7596f76d892b2` | `18589e90e80d437d` | `944094e7ce7714ae` |
| Component studies | `e43bf6aa` | `c305ed0e2f0a790b` | `7c018d338834b1c0` | `82375cfbcc335770` |
| Gradient and histogram pilot | `128b7ec4`¹ | `2fb92bb9399017ea` | `e72af67e0ea6242c` | `944094e7ce7714ae` |
| Sparse Ridge pilot | `0015fda3` | `9ac849a5b22b9d1d` | `4af704f35682af06` | `82375cfbcc335770` |

¹ In the measured wrappers, `_classification_mass` rejected zero total
weight only for normalized results, and `confusion_matrix` called
`_mass(w)` without checking for a zero return. The committed wrappers
reject both cases. The release profile instrumentation is compiled
only into the library test binary. The original profile binary digest
starts `718e6d0cadbcdd43`; rebuilding the release produced a different
test binary. Use the recorded identity when auditing existing timings.

```sh
export TMPDIR="$SCRATCH"
PYTHONPATH="$NEW" python -B benchmarks/benchatlas_cold_rss.py "$OUT/cold-rss.jsonl" --atlas "$ATLAS"
for study in ridge labels trees text; do
  PYTHONPATH="$LLOYD" python -B benchmarks/benchatlas_binding_costs.py "$ATLAS" "$study" \
    --output "$OUT/costs-$study.jsonl"
done
python -B benchmarks/benchatlas_lloyd_batches.py "$ATLAS" --baseline "$OLD" \
  --rust "$LLOYD" --output "$OUT/batches.jsonl"
python -B benchmarks/benchatlas_pilot_checks.py --baseline "$LLOYD" --candidate "$PILOT"
python -B benchmarks/benchatlas_veterans.py "$OUT/veterans.jsonl" \
  --atlas "$ATLAS" --baseline "$LLOYD" --rust "$PILOT"
```

For a three-engine paired study use these commands. The first comparison
is against the preceding release wheel; the last two isolate the added
native changes on top of the Lloyd pilot.

```sh
compare() {
  name=$1 old=$2 new=$3 base=$4 candidate=$5
  shift 5
  PYTHONPATH="$new" python -B benchmarks/benchatlas.py "$ATLAS" --tol 1e-4 \
    --three-way --baseline "$old" --check-bytecode --rounds 6 --repeats 3 \
    --old-revision "$base" --new-revision "$candidate" \
    --verify-screen docs/research/benchatlas-v9/screen.jsonl --output "$OUT/$name.jsonl" "$@"
  python3 -SB benchmarks/benchatlas_parity_report.py "$name" "$OUT/$name.jsonl"
}
compare cluster "$OLD" "$LLOYD" d5d955f8 e43bf6aa --datasets digits mnist
compare hist "$LLOYD" "$PILOT" e43bf6aa 128b7ec4 --datasets har fraud cancer concrete bike housing bank --models hist
compare linear "$LLOYD" "$PILOT" e43bf6aa 128b7ec4 --datasets fraud ieee bank credit --models linear
```

After an interruption, preserve the original file. The
[resume command](../../benchmarks/benchatlas_parity_resume.py) checks
the closed prefix, the two installed builds and the seeded order,
then writes a fresh file. It restarts the first unfinished case from
the beginning. The `prepared` study uses one installation and omits
`--baseline`.

```sh
PYTHONPATH="$LLOYD" python -B benchmarks/benchatlas_parity_resume.py \
  "$ATLAS" cluster "$OUT/cluster.jsonl" --baseline "$OLD" --output "$OUT/cluster-resumed.jsonl"
```
