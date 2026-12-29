# What did a shortlist actually cost?

A selector can choose an optimal action more often yet have a much higher
total cost. These five invented jobs choose among three methods; lower
realized cost is better. The fixed method is selected before evaluation.

```rust
use sklearn_rust::{
    array,
    metrics::{DecisionScoreOrder, ranked_decision_costs},
};

fn main() -> sklearn_rust::Result<()> {
    let cost = array![
        [10.,11.,17.], [6.,5.,12.], [8.,9.,3.], [4.,4.,8.], [20.,100.,19.]
    ];
    let ranking = array![
        [3.,1.,2.], [1.,3.,2.], [1.,2.,3.], [2.,2.,1.], [1.,3.,2.]
    ];
    let report = ranked_decision_costs(
        &cost, &ranking, &[1, 2, 3], DecisionScoreOrder::HigherFirst, None,
    )?;
    assert_eq!(report.cutoffs[0].realized_cost, 122.);
    assert_eq!(report.cutoffs[0].excess_cost, 81.);
    assert_eq!(report.cutoffs[0].optimal_rows, 4);
    assert_eq!(report.cutoffs[1].realized_cost, 41.);
    assert_eq!(report.cutoffs[1].excess_cost, 0.);
    Ok(())
}
```

| Shortlist k | Fixed cost | Ranked cost | Fixed excess | Ranked excess |
|---|---:|---:|---:|---:|
| 1 | 48 | 122 | 7 | 81 |
| 2 | 47 | 41 | 6 | 0 |
| 3 | 41 | 41 | 0 | 0 |

All columns are eligible actions. Within a row, rank the supplied scores
in the requested direction; ties, including signed zero, prefer the higher
column index. Among the first `k` actions, the retained action is the
highest-ranked action having the minimum realized cost. Equal realized
costs therefore allow multiple optimal actions. A cutoff must be between
one and the number of columns. The result preserves cutoff order, including
duplicates.

Each cutoff reports the weighted sums of retained, oracle and excess cost,
weighted mean excess, unweighted optimal-row count, weighted optimal mass
and implied number of shortlisted actions (`rows × k`). This is a count,
not measured execution or CPU time; computing the oracle reads all supplied
costs. Without weights, each
row has weight one. Zero-weight rows still appear in the unweighted count,
per-row arrays and action count. The report retains the original rows'
oracle costs, selected action indices, retained costs and excesses for a
paired analysis; it does not multiply those per-row arrays by weights.

Costs and scores must be finite and the matrices must be nonempty with
identical shapes. Weights must be finite and nonnegative with positive
finite total mass. Finite negative costs are allowed. Per-row excesses are
computed as `f64`; weighted totals accumulate those rounded values and
weighted costs as exact binary integers before conversion back to `f64`.
The weighted mean is formed before converting its numerator, so an
underflowed total does not automatically erase a representable mean. If a
per-row excess, a weight total or a requested aggregate cannot be
represented as a finite `f64`, the operation returns an error. Rounded
totals need not subtract to exactly the reported excess total.

Each row is sorted once, taking O(actions log actions) comparisons.
Per-row outputs occupy O(rows × requested cutoffs) space; exact integer
accumulators also depend on the exponent range of the supplied values.

The reported retained cost excludes the extra compute needed to evaluate
the `k` actions. The oracle is a diagnostic using realized outcomes after
predictions are frozen; it is not available to choose a policy. Select the
fixed strategy and train any selector without using the evaluation rows.
[Direct-enumeration checks](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/benchmarks/check_decision_cost.py)
use invented inputs and exact fractions.
