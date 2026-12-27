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

## Logistic regression

The [native profile](parity-logistic-phases.jsonl) covers six complete
splits, with a warm-up and three timed fits each. The
[evaluation timer](../../src/linear_model/logistic.rs) covers the
objective and gradient together, including the penalty. In
[L-BFGS](../../src/lbfgs.rs) one call establishes the initial objective
and each accepted step takes one more. Subtract these from the call
count to get the number of extra line-search evaluations. Their
individual durations were not recorded.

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
matched for 20 histogram cases, ten staged outputs and six binary
logistic fits. They include weighted fits, missing entries, gain ties,
and independent calculations of the objective, gradient and probabilities.
The [native histogram profile](iteration-parity.md#where-histogram-training-spends-time)
explains the choice of experiment.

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
These results cover four cases; a change to tree construction would
need comparisons across all nine. [Measurements](parity-costs-trees.jsonl)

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
[Duplicate and incremental tests](../../tests/test_prepared_input.py)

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
size sweep shares a worker within a case; fresh processes at each size
would be needed to isolate allocator reuse.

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

## Reproduction

Use the [v9 environment](benchatlas-v9/README.md#measure-the-wheels)
and separate release installations with checked-hash bytecode. Supply
`ATLAS`, `SCRATCH` and `OUT` as in the
[parity protocol](iteration-parity.md#reproducing-the-diagnostics).
First, validate the aggregate recordings without the data:

```sh
python3 -SB benchmarks/benchatlas_parity_report.py phases docs/research/parity-logistic-phases.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py cluster docs/research/parity-lloyd.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py batches docs/research/parity-lloyd-batches.jsonl
for study in ridge labels trees text; do
  python3 -SB benchmarks/benchatlas_parity_report.py costs "docs/research/parity-costs-$study.jsonl"
done
```

Set `OLD` to the installation for `d5d955f8`, `LLOYD` to `e43bf6aa`,
and `PILOT` to `128b7ec4`. The component studies used the `e43bf6aa`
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
for study in ridge labels trees text; do
  PYTHONPATH="$LLOYD" python -B benchmarks/benchatlas_binding_costs.py "$ATLAS" "$study" \
    --output "$OUT/costs-$study.jsonl"
done
python -B benchmarks/benchatlas_lloyd_batches.py "$ATLAS" --baseline "$OLD" \
  --rust "$LLOYD" --output "$OUT/batches.jsonl"
python -B benchmarks/benchatlas_pilot_checks.py --baseline "$LLOYD" --candidate "$PILOT"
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
