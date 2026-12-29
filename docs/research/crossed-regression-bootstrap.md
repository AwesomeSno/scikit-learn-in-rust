# Paired regression changes across two group axes

`CrossedPairedRegressionBootstrap` compares two fixed forecast vectors while
sampling two group axes independently. For example, the axes might identify
buildings and weather stations. Several sessions can share one intersection;
some intersections can have no observations at all.
Sampling observed pairs independently would define a different design and
would not preserve the shared group effects on each axis.

The plan keeps separate ascending key orders for the two axes and caches
paired loss totals for **observed** intersections only. For each selected
intersection, its totals are multiplied by
`left_multiplicity × right_multiplicity`. Sessions are pooled across those
weighted intersections before calculating the incumbent-minus-candidate MAE
and RMSE changes. RMSE square roots are taken after pooling. Positive changes
mean the candidate has lower loss.

Each multiplicity vector must sum to the number of distinct keys on its own
axis. Equal numeric keys on opposite axes remain separate. A valid choice
that selects no observed sessions returns `None`; that is different from an
invalid vector or a supported zero change.

## Invented nine-session example

```rust
use sklearn_rust::{array, metrics::CrossedPairedRegressionBootstrap, Result};

fn main() -> Result<()> {
    let actual = array![30., 30., 30., 30., 30., 30., 30., 30., 30.];
    let incumbent = array![35., 35., 34., 31., 31., 33., 31., 31., 31.];
    let candidate = array![32., 32., 32., 32., 32., 32., 32., 32., 32.];
    let left = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    let right = [0, 0, 1, 0, 1, 2, 1, 2, 2];
    let plan = CrossedPairedRegressionBootstrap::new(
        &actual, &incumbent, &candidate, &left, &right,
    )?;
    assert_eq!(plan.observed_intersections(), 7);
    assert!((plan.observed().mae - 4. / 9.).abs() < 1e-12);
    let draw = plan.difference(&[2, 0, 1], &[0, 1, 2])?.unwrap();
    assert!((draw.mae + 1. / 7.).abs() < 1e-12);
    assert_eq!(plan.difference(&[3, 0, 0], &[0, 0, 3])?, None);
    Ok(())
}
```

In this example, including every key once gives an MAE gain of `4/9` and an
RMSE gain of `sqrt(80/9) - 2`. The shown draw has seven sessions, an MAE
gain of `-1/7`, and an RMSE gain of `sqrt(37/7) - 2`: the two metrics
favor different forecasts.

Enumerating all 729 ordered pairs of three-key draws produces 6,561 pooled
sessions, including two empty draws. Across the 727 supported draws, the
joint table below orders each axis as candidate worse, tied, better:

| MAE \\ RMSE | Worse | Tied | Better |
|---|---:|---:|---:|
| Worse | 217 | 9 | 63 |
| Tied | 0 | 0 | 15 |
| Better | 0 | 0 | 423 |

Of the draws, 216 have seven observed pair copies and can also be evaluated
by the existing one-way paired regression plan. The
[tests](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/tests/crossed_regression_bootstrap.rs)
compare every draw with literal session repetition, check those 216 against
the one-way plan, and exercise axis swaps, relabeling, sparse grids and
numerical edge cases.

An independent [Python checker](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_crossed_regression.py)
compared 4,516 draws across 54 invented datasets: four variants of the
nine-session example and 50 deterministic small cases. It also checked five
rejection controls. A local one-thread debug run had maximum absolute error
`5.329e-15` against a `1e-12` tolerance. These examples check the
calculation, not real-world forecast quality.

## What if one observed intersection is removed?

Two nonadjacent sessions below share depot 0 and vehicle 0. Every single-axis
omission still favors the candidate, but excluding that whole intersection
reverses both changes:

```rust
use sklearn_rust::{array, metrics::CrossedPairedRegressionBootstrap, Result};

fn main() -> Result<()> {
    let actual = array![30.,30.,30.,30.,30.,30.,30.];
    let incumbent = array![37.,32.,32.,37.,32.,32.,37.];
    let candidate = array![32.,36.,36.,32.,32.,32.,32.];
    let left = [0,0,1,1,1,2,0];
    let right = [0,1,0,1,2,1,0];
    let plan = CrossedPairedRegressionBootstrap::new(
        &actual, &incumbent, &candidate, &left, &right,
    )?;
    assert_eq!(plan.observed().mae, 1.);
    let omitted = plan.leave_one_intersection_out().next().unwrap()?;
    assert_eq!((omitted.left_key, omitted.right_key), (0, 0));
    assert_eq!((omitted.omitted_rows, omitted.retained_rows), (2, 5));
    let change = omitted.change.unwrap();
    assert!((change.mae + 3. / 5.).abs() < 1e-14 && change.rmse < 0.);
    Ok(())
}
```

| Retained sessions | Rows | MAE change | RMSE change |
|---|---:|---:|---:|
| All | 7 | +1.000000 | +1.200219 |
| Exclude depot 0 | 4 | +0.250000 | +0.441023 |
| Exclude vehicle 0 | 4 | +0.250000 | +0.441023 |
| Exclude only (0, 0) | 5 | −0.600000 | −0.493229 |

`leave_one_intersection_out` walks only observed cells, ordered by their
original left and right keys. `leave_one_left_out` and `leave_one_right_out`
walk the respective ascending axis keys. Each fallible iterator item
contains omitted and retained row counts and an optional change; an empty
remainder is `None`, while a nonrepresentable nonempty change is an error.
Each output keeps one copy of every other session.

The plan retains exact totals for the whole sample and each observed cell.
Axis iterators aggregate those cells once into per-axis scratch. Each
omission subtracts exact totals before converting, using memory proportional
to observed cells and axes rather than a Cartesian grid. This is a
fixed-forecast sensitivity check; it does not estimate what retraining after
an omission would do.
[Independent filtering checks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_crossed_omissions.py)
compare every reported omission on invented rows.

## Arithmetic and interpretation

Finite inputs are accumulated in exact binary units, reusing the numerical
protections of `PairedRegressionBootstrap`. Axis multiplicities and pooled
session counts use checked integer arithmetic; an overflow returns an error.
The plan retains no raw input rows and does not allocate the Cartesian
product of the two axes.

These draws describe sensitivity to group composition for the supplied
fixed forecasts. They do **not** capture training, model selection or
data-collection uncertainty. This is a separate two-axis operation; the
existing one-way API and its multiplicity contract are unchanged.

```sh
cargo test --locked --test crossed_regression_bootstrap
cargo test --locked --features full,serde --test crossed_regression_bootstrap
cargo test --locked --lib regression_bootstrap
cargo build --locked --example crossed_regression_probe
python benchmarks/check_crossed_regression.py --exe target/debug/examples/crossed_regression_probe
```
