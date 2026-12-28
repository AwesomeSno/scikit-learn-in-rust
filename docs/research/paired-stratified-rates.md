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

## Reproduce the correctness checks

```sh
cargo test --locked --test paired_stratified_rate_bootstrap
cargo test --locked --features full,serde --test paired_stratified_rate_bootstrap
cargo build --locked --example paired_stratified_rate_probe
python benchmarks/check_paired_stratified_rates.py --exe target/debug/examples/paired_stratified_rate_probe
python -m pytest -q tests/test_paired_stratified_rate_profile.py tests/test_paired_ap_manifest.py
```
