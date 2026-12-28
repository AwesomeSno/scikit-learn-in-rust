# Fitted covariance log coordinates

This native transform turns one symmetric covariance matrix per cycle into a
fixed row of coordinates. It fits its reference on the matrices the caller
supplies; it does not choose calibration groups or inspect labels.

For calibration matrices \(C_1,\ldots,C_n\), the default reference is their
arithmetic mean \(R\). A checked symmetric eigensolve constructs
\(W=R^{-1/2}\), without forming a generic inverse. Each query is mapped to
\(L=\log(WCW^\mathsf{T})\) using another symmetric eigensolve. The upper
triangle is emitted in row order, with each off-diagonal multiplied by
\(\sqrt2\). Consequently, the dot product of two output rows equals the
Frobenius inner product of their symmetric log matrices up to floating-point
roundoff. In general,
\(\log(WCW^\mathsf{T})\) is **not** \(\log(C)-\log(R)\).

```rust
use sklearn_rust::{array, covariance::CovarianceLogTransform};

fn main() -> sklearn_rust::Result<()> {
    let calibration = [
        array![[2.5, 1.], [1., 1.5]],
        array![[1.5, 1.], [1., 2.5]],
    ];
    let fitted = CovarianceLogTransform::new().fit(&calibration)?;
    let features = fitted.transform(&[array![[4., 0.], [0., 1.]]])?;
    assert_eq!(features.dim(), (1, 3));
    Ok(())
}
```

`fit_reference` accepts a reference without fitting on a stack. In strict
mode it gives the same result as supplying the arithmetic mean directly.
The optional `eigenvalue_floor` is in the **input covariance's units**. It
clips each calibration matrix before averaging, and clips the explicit
reference or each query before use. Thus, with a floor, the reference is the
arithmetic mean of the individually clipped calibration matrices; clipping a
raw mean instead can give a different result. Passing `fitted.reference()` to
`fit_reference` reproduces the fitted map up to numerical roundoff.

The default floor is absent: a non-positive eigenvalue is rejected. An
explicit floor also clips negative eigenvalues, so it can conceal an invalid
covariance if chosen without care. Strict scale invariance applies when
calibration and queries are multiplied by the same positive scalar, subject
to finite-precision limits. A fixed absolute floor does not have that
invariance. The default relative entrywise symmetry tolerance is `1e-12`;
accepted asymmetric pairs are averaged. Nonfinite, nonsquare, mismatched,
empty-calibration and overflowing shapes are rejected.

The fitted object owns the reference and whitener, not the calibration
stack. A `CovarianceLogWorkspace` reuses three \(p\times p\) buffers and
retains their last intermediate values, not the query stack. Its
`retained_bytes()` counts matrix elements only; eigensolver allocations are
transient and the returned \(n\times p(p+1)/2\) features are separate. A
failed call returns no result, and the workspace can be reused after an
error. With `serde`, a checkpoint stores the reference and configuration,
validates them on load and recomputes the whitener.

## Independent checks and group separation

The [native tests](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/covariance_log.rs) cover the supplied
noncommuting two-sensor example, exact reference, repeated eigenvalues,
one-dimensional inputs, sign changes, independent 2×2 Frobenius products,
query permutations, checkpoint corruption, invalid matrices and scale
changes from \(10^{-150}\) to \(10^{150}\). An
[additional test](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/covariance_log_extremes.rs)
checks the supplied query at common scales from \(10^{-300}\) to \(10^{300}\).
The [checkpoint test](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/covariance_log_checkpoint.rs)
also round-trips serialized JSON bytes in strict and floored modes.
The
[NumPy checker](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_covariance_log.py) independently
compares fitted and explicit references on invented matrices; use the
`covariance_log_probe` example as its executable.

The [machine-held-out example](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/examples/covariance_log_folds.rs)
fits a new reference on the training machines inside each fold and compares
a ridge classifier with a mean log-power baseline. Its labels are deliberately
encoded in a covariance off-diagonal, so the example illustrates separation
and leakage boundaries; it does not establish predictive performance on real
sensors.

## Small resource sanity check

On one Apple M5 Pro, a default-feature release build processed 50 invented
5×5 calibration matrices and 40 new queries. These are six calls in one
warmed process, not independent fresh-process rounds or a comparison with
another implementation. The one-minute load average was about 15.52 before
and after this short run; contention limits interpretation.

| Phase | Process CPU, median (range) | Elapsed, median (range) | Maximum tracked peak above baseline | Retained above baseline |
|---|---:|---:|---:|---:|
| Fit | 73.0 µs (72–75) | 71.94 µs (71.38–74.33) | 2,080 B | 400 B |
| Transform, reused workspace | 137.5 µs (128–149) | 141.35 µs (126.67–199.00) | 5,440 B | 4,800 B |

The allocation tracker adds instrumentation overhead and observes allocations
through Rust's global allocator, not RSS or allocations outside it. Input
matrices, the warm model and the warmed workspace are outside the measurement
baseline; the returned features are included. The workspace retains 600 B of
matrix elements, and the 40×15 output contains 4,800 B. These results are a
size and timing sanity check, not a general speedup claim.

The [recording](covariance-log-profile-v1.json) and
[source-pinned manifest](covariance-log-profile-v1-manifest.json) retain the
individual samples, thread limits, compiler versions and load averages. The
invented matrix recipe is pinned by its source hash; the matrices themselves
are not saved as a dataset. The source snapshot used for the recording is
commit `39c5611abacc0fd5c845343cf888a468aefe6a11`: its parent is the manifest's
base revision, and the commit contains the measured, then-uncommitted source
bytes. Verify source pins against that snapshot, not against a later working
tree whose source files may legitimately have changed.
The independent release checker matched 120 invented cases against NumPy
2.3.5, with maximum coordinate error `8.72e-15`; the deliberately incorrect
log-difference shortcut missed by `0.115` on the noncommuting control.

## Reproduce

```sh
cargo test --locked --test covariance_log --test covariance_log_extremes
cargo test --locked --features full,serde \
  --test covariance_log --test covariance_log_extremes --test covariance_log_checkpoint
cargo build --locked --release --example covariance_log_probe
python benchmarks/check_covariance_log.py --exe target/release/examples/covariance_log_probe
cargo run --locked --release --example covariance_log_folds
python -m pytest -q tests/test_covariance_log_profile.py

# Choose fresh paths in an approved evidence directory; existing files are not overwritten.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python benchmarks/record_covariance_log_profile.py \
  --recording "$EVIDENCE_DIR/covariance-log-profile.json" \
  --manifest "$EVIDENCE_DIR/covariance-log-manifest.json"
```

To check the published recording and its original source hashes after later
source changes, choose a fresh path for `PROFILE_SOURCE_DIR` and run:

```sh
git worktree add --detach "$PROFILE_SOURCE_DIR" 39c5611abacc0fd5c845343cf888a468aefe6a11
(
  cd "$PROFILE_SOURCE_DIR"
  python benchmarks/verify_covariance_log_profile.py \
    docs/research/covariance-log-profile-v1.json docs/research/covariance-log-profile-v1-manifest.json
)
```
