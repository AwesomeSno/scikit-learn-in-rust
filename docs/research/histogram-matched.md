# Matched release wheels for sampled histogram cuts

[Issue #667](https://github.com/dmoliveira/scikit-learn-in-rust/issues/667)
· [Earlier sample experiment](histogram-sample.md)
· [Seven-case recording](parity-hist-matched.jsonl)
· [Native search profile](parity-hist-matched-phases.jsonl)

**Keep the sampled-cut change experimental.** The new release-wheel
comparison reproduced all seven frozen Rust response hashes. Fraud fit
CPU fell 10.11% at the paired median, but Bank prediction met the
predeclared regression rule: its paired median rose 5.75% on CPU and
50.27% elapsed, with five of six rounds slower on both clocks. The
candidate's sampled-cut path cannot run on Bank. This observation does
not identify a cause: short calls, scheduling, and differences between
compiled wheels can all affect the comparison. High and variable host
load makes the elapsed results particularly uncertain.

## Seven frozen cases

The control wheel was built from `85c6de7da7fe2351bf449a6364030f04fe6334f9`;
the [pilot](https://github.com/dmoliveira/scikit-learn-in-rust/commit/3de8f2acc4b4a3d444b59891bf4ef8f23dc63fee)
was built from `3de8f2acc4b4a3d444b59891bf4ef8f23dc63fee`.
Their Python wrapper digests matched; the native extension digests are in
every round of the recording. Both wheels used the same frozen inputs,
targets, provenance and estimator options. All seven recorded Rust
responses and primary quality scores matched the baseline and v9. The
independent scikit-learn result is shown separately, not assumed identical.

On an Apple M5 Pro with one thread and scikit-learn 1.10.0, six
fresh-worker rounds reversed engine order in each pair. Each phase has
one memory-sampled warm-up and three timed public calls. The percentages
are medians of `100 × (pilot / baseline − 1)` **within rounds**;
negative means lower cost. Quality reads Rust / scikit-learn. RSS reads
baseline / pilot / scikit-learn: for each worker take the larger sampled
fit or response peak, then take the median across workers. It includes
resident imports and input data, not just estimator allocations.

| Case · training rows × features / queries | Quality, Rust / scikit-learn | Fit Δ CPU / elapsed | Response Δ CPU / elapsed | Worker peak MiB |
|---|---:|---:|---:|---:|
| Har · 7,352 × 561 / 2,947 | Macro F1 ↑ 0.928265 / 0.927594 | +1.22% / -5.53% | +1.50% / -0.19% | 158.91 / 158.48 / 209.45 |
| Fraud · 227,845 × 30 / 56,962 | AP ↑ 0.722263 / 0.722263 | -10.11% / -19.88% | +0.89% / +42.22% | 233.33 / 231.16 / 280.25 |
| Cancer · 455 × 30 / 114 | ROC AUC ↑ 0.996362 / 0.996362 | +0.98% / +35.08% | +8.56% / +8.65% | 63.95 / 63.74 / 127.90 |
| Concrete · 824 × 8 / 206 | RMSE ↓ 5.477883 / 5.477883 | -25.82% / -50.58% | -0.08% / +0.14% | 63.53 / 63.53 / 127.61 |
| Bike · 13,903 × 7 / 3,476 | MAE ↓ 74.225283 / 74.225283 | -0.35% / +3.97% | -3.28% / -1.24% | 66.99 / 66.51 / 128.42 |
| Housing · 16,512 × 13 / 4,128 | RMSE ↓ 56578.521862 / 56578.521866 | +0.26% / +9.31% | +4.13% / -3.19% | 69.95 / 69.74 / 130.23 |
| Bank · 36,168 × 50 / 9,043 | AP ↑ 0.460730 / 0.460730 | +0.86% / -16.32% | +5.75% / +50.27% | 105.57 / 105.46 / 153.39 |

Only Fraud satisfies the sampled path's training-row and input-size
limits. Its fit CPU improved in all six rounds (7.7–12.2% less), but
elapsed changes ranged from 32.8% less to 10.0% more. Concrete cannot
use that path despite a large apparent fit improvement; do not attribute
that control difference to the algorithm. Bank's prediction changes
ranged from −0.5% to +101.2% CPU and −8.8% to +1,978.6% elapsed.
The rule flags a phase only if the median pilot/baseline cost exceeds
1.05 on **both** clocks and at least five rounds are slower on either
clock. These are measurements on one loaded host, not a significance
claim or a substitute for a quieter-host replication.

The previous [sample study](histogram-sample.md) used different wheel
revisions and two calls per phase. It identified Bike and Concrete
response risks in separate checks. This newer recording must not be
pooled as identical builds or presented as a clean confirmation of
those particular results. Together they support retaining the pilot
outside main until the response behavior is understood.

## Where the native fit spends time

The [instrumented native profile](parity-hist-matched-phases.jsonl)
timed one warm-up and six subsequent fits per dataset. Each measured
fit retained the warm-up thresholds and every tree node; the complete
warm-up model state also matched the earlier frozen control. Numbers are
medians of within-fit elapsed fractions, with ranges across six calls.
The phases are binning, histogram accumulation and cut scoring:

| Case | Binning | Accumulation | Cut scoring |
|---|---:|---:|---:|
| HAR | 1.79% (0.99–2.36%) | 85.52% (84.89–87.21%) | 10.94% (9.80–11.61%) |
| Fraud | 9.65% (4.04–14.37%) | 76.46% (73.23–83.82%) | 0.46% (0.39–0.70%) |

These are fractions of an instrumented pilot fit, not paired savings;
load and instrumentation affect both numerator and denominator. An
additional [legacy binning-only recording](parity-hist-matched-legacy-phases.jsonl)
was captured with the older runner and is validated separately. It is not
a search-phase recording and is not combined with the table above.

## Check the evidence without the datasets

```sh
python3 -SB benchmarks/benchatlas_parity_report.py hist docs/research/parity-hist-matched.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py phases docs/research/parity-hist-matched-phases.jsonl
python3 -SB benchmarks/benchatlas_parity_report.py legacy_hist_phases docs/research/parity-hist-matched-legacy-phases.jsonl
python3 -SB -m unittest discover -s benchmarks -p test_benchatlas_parity.py
```

The checks reject altered case identities, frozen inputs, scores, wheel
identities, round order, cached timing medians and profile states. The
recordings contain hashes and aggregate timings, not the dataset files.
The frozen v9 ledger remains unchanged.

## Measure again

Use the [pinned dependencies and prepared BenchAtlas data](benchatlas-v9/README.md),
release wheels for the two revisions above, and the pilot checkout's
unchanged recorder. Set `ATLAS` to the verified data checkout and
`OLD_SITE` to the control wheel's installation directory; activate an
environment containing the pilot wheel and pinned optional dependencies.
Choose new output paths; the runners create them exclusively. Set
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
`MKL_NUM_THREADS` and `RAYON_NUM_THREADS` to `1`.

```sh
python -B benchmarks/benchatlas.py "$ATLAS" --datasets har fraud cancer concrete bike housing bank \
  --models hist --three-way --baseline "$OLD_SITE" \
  --old-revision 85c6de7da7fe2351bf449a6364030f04fe6334f9 \
  --new-revision 3de8f2acc4b4a3d444b59891bf4ef8f23dc63fee \
  --verify-screen docs/research/benchatlas-v9/screen.jsonl --check-bytecode \
  --rounds 6 --repeats 3 --output "$OUT"
python -B benchmarks/benchatlas_solver_phases.py "$ATLAS" hist \
  --test "$PROFILE_TEST" --scratch "$SCRATCH" --output "$PHASE_OUT"
```

`PROFILE_TEST` is the instrumented release library test executable built
from the pilot checkout; `SCRATCH` is a private directory with room for
the prepared training data. Profiling is separate from wheel timing.
