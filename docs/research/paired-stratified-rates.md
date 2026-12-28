# Paired rates resampled by groups within strata

`PairedStratifiedRateBootstrap` compares two pooled binomial rates on fixed
group-level counts. Each input row contains
`[successes_a, trials_a, successes_b, trials_b]`, with a stratum key in a
separate, equally long slice. Input order defines group indices and the
positions in multiplicity vectors. Combine multiple records from the same
group before constructing the plan.

For each draw, sample with replacement within every stratum, using the
original number of groups in that stratum. Apply the same group
multiplicities to all four counters, sum them across strata, and only then
divide:

```text
sum(successes_a) / sum(trials_a) - sum(successes_b) / sum(trials_b)
```

The two trial totals may differ. This is a ratio of sums, not an average of
group or stratum rates. Zero-exposure groups remain eligible for sampling.
A draw with a zero denominator for either system is undefined, counted and
excluded from quantiles; it is not silently redrawn. Both original pooled
denominators must be positive.

## Example and exact check

```rust
use sklearn_rust::{metrics::PairedStratifiedRateBootstrap, Result};

fn main() -> Result<()> {
    let machines = [
        [1, 1, 0, 1], [0, 9, 3, 9], [0, 0, 0, 0],
        [1, 2, 1, 2], [0, 0, 0, 0],
    ];
    let plan = PairedStratifiedRateBootstrap::new(&machines, &[17, 17, 17, 42, 42])?;
    assert!((plan.observed() + 1. / 6.).abs() < 1e-14);
    let replay = plan.resample_indices([[0, 1, 2, 3, 4], [2, 2, 2, 4, 4]])?;
    assert_eq!((replay.valid, replay.undefined), (1, 1));
    let sampled = plan.sample(2_000, 811)?;
    assert_eq!(sampled.valid + sampled.undefined, 2_000);
    Ok(())
}
```

Enumerating all 108 ordered draws on these invented machines gives observed
`-1/6`, 28 wins, 3 ties, 76 losses and 1 undefined draw. The median of the
107 defined differences is `-1/6`; their minimum and maximum are `-1/3`
and `1`. Interchanging systems swaps wins and losses and changes the sign.
The unweighted average of the three defined machine differences is `2/9`,
which is a different estimand.

[`resample_indices`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/src/metrics/paired_rate_bootstrap.rs)
replays indices in the original group order. `resample` instead accepts
group multiplicity vectors; both validate stratum counts. `sample` uses a
seeded MT19937 generator, with strata visited in first-appearance order.
Reordering input groups can therefore change the sequence for a given seed.

The [native tests](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/paired_stratified_rate_bootstrap.rs)
cover the exhaustive oracle, regrouped split records, zero exposure,
reversed systems, invalid draws, equal rates with unequal denominators and
distinct rates that round to the same `f64`. A separate
[Python fraction checker](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_paired_stratified_rates.py)
compares replayed draws and rejection controls with exact rational results.
On a local one-thread release build it matched 161 invented cases, including
40 with large counts, and rejected seven invalid controls. The maximum
absolute difference in the returned observations or quantiles was
`6.106e-16`, below the check's `1e-12` tolerance. These cases validate the
arithmetic and replay rules, not real-world forecasting quality.

## Arithmetic and interpretation

Successes and trials are nonnegative `u64` values; a numerator above its
denominator is rejected. Aggregated counts and cross-products use checked
`u128` arithmetic. The comparison sign is determined before conversion to
`f64`, avoiding a false tie from subtracting two rounded rates. If a count
or required cross-product does not fit, the call returns an error.
Differences and quantiles are returned as `f64`; quantiles interpolate
linearly between sorted valid differences.

For `G` groups and `B` draws, preprocessing uses O(G) stored group and
stratum entries, with expected O(G) work for hashing. Seeded sampling takes
expected O(BG + B log B) time, including sorting, and O(G + B) space
including its returned differences. No individual trial rows or full draw
table are expanded. These are algorithmic bounds, not a measured comparison
with another implementation.

This bootstrap describes sensitivity to resampling the specified groups
within fixed strata, conditional on the supplied outcomes. It does **not**
represent model-selection, fitting or data-collection uncertainty.

## Resource sanity check

On one Apple M5 Pro, a default-feature, one-thread release build processed
10,000 invented groups in 10 strata and sampled 2,000 draws. These are six
calls in one warmed process using the same seed, not independent fresh
processes or a comparison with another implementation. The one-minute load
average was about 55.60 before and after the run; contention especially limits
interpretation of elapsed time.

| Phase | Process CPU, median (range) | Elapsed, median (range) | Maximum tracked peak above baseline | Retained above baseline |
|---|---:|---:|---:|---:|
| Preprocessing | 0.275 ms (0.258–0.410) | 0.283 ms (0.258–1.323) | 562,584 B | 562,304 B |
| Sampling 2,000 draws | 261.78 ms (248.10–307.13) | 515.19 ms (468.58–771.43) | 96,384 B | 16,384 B |

The allocation tracker adds overhead and measures allocations through Rust's
global allocator, not RSS or memory allocated outside it. Input group counts
and the warm model are outside the baseline. The newly fitted model or
returned draw report is included for the corresponding phase. No expanded
trial rows or full draw table are allocated. These measurements are a
contended single-host sanity check, not a speedup claim.

The invented input recipe produced observed difference approximately
`0.0005275` and, for the repeated seed, 1,246 wins, 754 losses, no ties and
no undefined draws.
These descriptive counts are not real-world performance evidence. The
[recording](paired-stratified-rates-profile-v1.json) and
[source-pinned manifest](paired-stratified-rates-profile-v1-manifest.json)
retain individual samples, environment and hashes. The input group counts are
generated in memory from the recorded source recipe, not saved as a dataset.
The recording and manifest SHA-256 digests are
`8a009495f7d14f4e72be53f923b0349c886b395cd7bc5edd231701fc100b077f`
and `e27789f3bd748cc50c489b78b64f56ce4de578690c61f84f8f8fc0ddc407c366`.

## Reproduce the correctness checks

```sh
cargo test --locked --test paired_stratified_rate_bootstrap
cargo test --locked --features full,serde --test paired_stratified_rate_bootstrap
cargo build --locked --example paired_stratified_rate_probe
python benchmarks/check_paired_stratified_rates.py --exe target/debug/examples/paired_stratified_rate_probe
python -m pytest -q tests/test_paired_stratified_rate_profile.py tests/test_paired_ap_manifest.py
```

The profile was recorded from clean source commit
`1e90cadaa0e7273f962df0a995d5883f481629a9`. To verify the historical source
hashes after later code changes, choose a fresh `PROFILE_SOURCE_DIR` and run
from the repository root:

```sh
git worktree add --detach "$PROFILE_SOURCE_DIR" 1e90cadaa0e7273f962df0a995d5883f481629a9
python "$PROFILE_SOURCE_DIR/benchmarks/verify_paired_stratified_rate_profile.py" \
  docs/research/paired-stratified-rates-profile-v1.json \
  docs/research/paired-stratified-rates-profile-v1-manifest.json
```

To make a new recording, use a clean source snapshot, fresh paths on an
approved evidence directory and all four thread limits:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python "$PROFILE_SOURCE_DIR/benchmarks/record_paired_stratified_rate_profile.py" \
  --recording "$EVIDENCE_DIR/paired-rate-profile.json" \
  --manifest "$EVIDENCE_DIR/paired-rate-manifest.json"
```
