//! Realized shortlist costs and per-row excess over the observed oracle.
use num_bigint::BigInt;

use crate::{
    Matrix, Result, Vector,
    binary_units::{common_unit, integer, scaled},
    finite_matrix,
    sample_weight::{self, Rules},
};

/// Whether smaller predicted costs or larger preferences rank first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionScoreOrder {
    HigherFirst,
    LowerFirst,
}

/// Fixed-prediction outcomes for one requested shortlist size.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionCostCutoff {
    pub cutoff: usize,
    /// Implied shortlist executions, `rows * cutoff`, including zero-weight
    /// rows. The diagnostic reads all supplied costs to determine the oracle.
    pub evaluated_actions: usize,
    /// Weighted sum of the retained realized costs.
    pub realized_cost: f64,
    /// Weighted sum of the minimum observed cost in every row.
    pub oracle_cost: f64,
    /// Weighted sum of the rounded per-row excesses.
    pub excess_cost: f64,
    /// Exact weighted excess divided by exact total weight, rounded to `f64`.
    pub weighted_mean_excess: f64,
    /// Number of rows with an optimal retained cost, including zero-weight rows.
    pub optimal_rows: usize,
    /// Sum of weights for rows with an optimal retained cost.
    pub weighted_optimal_rows: f64,
    /// Original action-column indices of the retained outcomes.
    pub chosen_actions: Vec<usize>,
    /// Unweighted retained cost for each original row.
    pub chosen_costs: Vec<f64>,
    /// Unweighted excess over that row's oracle for each original row.
    pub row_excesses: Vec<f64>,
}

/// Per-row oracle costs and results in the requested cutoff order.
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionCostReport {
    pub total_weight: f64,
    pub oracle_costs: Vec<f64>,
    pub cutoffs: Vec<DecisionCostCutoff>,
}

// Reject exact magnitudes above MAX even when a rounded conversion could
// otherwise hide the overflow. `unit` can be finer or coarser than MAX's.
fn finite_value(total: &BigInt, unit: i32) -> Result<f64> {
    let boundary = integer(f64::MAX, unit.min(971));
    let magnitude = total.magnitude() << (unit - 971).max(0) as usize;
    if &magnitude > boundary.magnitude() {
        return Err("decision cost aggregate exceeds finite f64");
    }
    let value = scaled(total, unit);
    if !value.is_finite() {
        return Err("decision cost aggregate exceeds finite f64");
    }
    Ok(value)
}

fn weighted_sum(values: &[f64], weights: &[f64], value_unit: i32, weight_unit: i32) -> BigInt {
    let mut total = BigInt::from(0);
    for (&value, &weight) in values.iter().zip(weights) {
        if value != 0. && weight != 0. {
            total += integer(value, value_unit) * integer(weight, weight_unit);
        }
    }
    total
}

// The mean is bounded by the largest finite nonnegative row excess.
// Normalize before dividing so a tiny total does not round to zero first.
fn mean_excess(total: &BigInt, total_unit: i32, weight: &BigInt, weight_unit: i32) -> f64 {
    if total.bits() == 0 {
        return 0.;
    }
    let num_bits = total.bits() as i32;
    let den_bits = weight.bits() as i32;
    let ratio = scaled(total, -num_bits) / scaled(weight, -den_bits);
    let value = libm::scalbn(ratio, total_unit - weight_unit + num_bits - den_bits);
    if value.is_infinite() { f64::MAX } else { value }
}

/// Audit retained cost and excess for each requested shortlist size.
///
/// Every matrix column is eligible. Both matrices must be finite, nonempty,
/// and identically shaped. Every cutoff must be in `1..=actions`; results
/// preserve cutoff order and duplicates. Scores tied numerically, including
/// signed zeros, prefer the higher action-column index. If multiple shortlisted
/// actions have the same minimum realized cost, retain the highest-ranked.
///
/// Weights are finite and nonnegative with positive finite mass; `None` means
/// one per row. Zero-weight rows remain in all per-row outputs and the
/// unweighted counts. Per-row excesses are rounded in `f64`; their weighted
/// sums and the cost sums use exact binary accumulation before final rounding.
/// Nonrepresentable per-row excesses or aggregates return an error.
///
/// The results describe fixed predictions and omit the cost of executing
/// additional actions. The oracle uses realized outcomes and is a diagnostic,
/// not information available to a policy before evaluation.
///
/// ```
/// use sklearn_rust::{array, metrics::{DecisionScoreOrder, ranked_decision_costs}};
/// let cost = array![[1., 8.], [3., 2.]];
/// let score = array![[0., 1.], [0., 1.]];
/// let report = ranked_decision_costs(&cost, &score, &[1, 2],
///     DecisionScoreOrder::HigherFirst, None)?;
/// assert_eq!(report.cutoffs[0].realized_cost, 10.);
/// assert_eq!(report.cutoffs[0].row_excesses, [7., 0.]);
/// assert_eq!(report.cutoffs[1].excess_cost, 0.);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub fn ranked_decision_costs(
    costs: &Matrix,
    scores: &Matrix,
    cutoffs: &[usize],
    order: DecisionScoreOrder,
    weights: Option<&Vector>,
) -> Result<DecisionCostReport> {
    let (rows, actions) = costs.dim();
    if costs.is_empty() || scores.dim() != costs.dim() {
        return Err("expected nonempty, equally shaped cost and score matrices");
    }
    if !finite_matrix(costs.view()) || !finite_matrix(scores.view()) {
        return Err("expected finite realized costs and scores");
    }
    if cutoffs.is_empty() || cutoffs.iter().any(|&k| k == 0 || k > actions) {
        return Err("expected nonempty cutoffs between one and the number of actions");
    }
    rows.checked_mul(cutoffs.len())
        .and_then(|count| count.checked_mul(3))
        .ok_or("decision result size overflow")?;
    sample_weight::check(weights, rows, Rules::FINITE_MASS)?;
    let weights: Vec<f64> = weights.map_or_else(|| vec![1.; rows], |w| w.iter().copied().collect());
    let weight_unit = common_unit(weights.iter().copied()).unwrap();
    let weight_total = weights
        .iter()
        .map(|&w| integer(w, weight_unit))
        .sum::<BigInt>();
    let total_weight = finite_value(&weight_total, weight_unit)?;

    let mut ordered_cutoffs: Vec<_> = cutoffs.iter().copied().enumerate().collect();
    ordered_cutoffs.sort_unstable_by_key(|&(index, cutoff)| (cutoff, index));
    let mut reports = cutoffs
        .iter()
        .map(|&cutoff| {
            Ok(DecisionCostCutoff {
                cutoff,
                evaluated_actions: rows.checked_mul(cutoff).ok_or("action count overflow")?,
                realized_cost: 0.,
                oracle_cost: 0.,
                excess_cost: 0.,
                weighted_mean_excess: 0.,
                optimal_rows: 0,
                weighted_optimal_rows: 0.,
                chosen_actions: Vec::with_capacity(rows),
                chosen_costs: Vec::with_capacity(rows),
                row_excesses: Vec::with_capacity(rows),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut oracle_costs = Vec::with_capacity(rows);
    let mut ranking: Vec<_> = (0..actions).collect();
    for row in 0..rows {
        let mut oracle = costs[(row, 0)];
        for action in 1..actions {
            if costs[(row, action)] < oracle {
                oracle = costs[(row, action)];
            }
        }
        oracle_costs.push(oracle);
        ranking.sort_unstable_by(|&a, &b| {
            let comparison = scores[(row, a)].partial_cmp(&scores[(row, b)]).unwrap();
            let comparison = match order {
                DecisionScoreOrder::HigherFirst => comparison.reverse(),
                DecisionScoreOrder::LowerFirst => comparison,
            };
            comparison.then_with(|| b.cmp(&a))
        });
        let (mut selected, mut next) = (ranking[0], 0);
        for (rank, &action) in ranking.iter().enumerate() {
            if costs[(row, action)] < costs[(row, selected)] {
                selected = action;
            }
            while next < ordered_cutoffs.len() && ordered_cutoffs[next].1 == rank + 1 {
                let chosen = costs[(row, selected)];
                let excess = if chosen == oracle {
                    0.
                } else {
                    chosen - oracle
                };
                if !excess.is_finite() {
                    return Err("per-row decision excess exceeds finite f64");
                }
                let report = &mut reports[ordered_cutoffs[next].0];
                report.optimal_rows += usize::from(chosen == oracle);
                report.chosen_actions.push(selected);
                report.chosen_costs.push(chosen);
                report.row_excesses.push(excess);
                next += 1;
            }
        }
    }

    let value_unit = common_unit(
        costs.iter().copied().chain(
            reports
                .iter()
                .flat_map(|report| report.row_excesses.iter().copied()),
        ),
    )
    .unwrap();
    let product_unit = value_unit + weight_unit;
    let oracle_total = finite_value(
        &weighted_sum(&oracle_costs, &weights, value_unit, weight_unit),
        product_unit,
    )?;
    for report in &mut reports {
        report.oracle_cost = oracle_total;
        report.realized_cost = finite_value(
            &weighted_sum(&report.chosen_costs, &weights, value_unit, weight_unit),
            product_unit,
        )?;
        let excess = weighted_sum(&report.row_excesses, &weights, value_unit, weight_unit);
        report.excess_cost = finite_value(&excess, product_unit)?;
        report.weighted_mean_excess =
            mean_excess(&excess, product_unit, &weight_total, weight_unit);
        let optimal_weight = report
            .chosen_costs
            .iter()
            .zip(&oracle_costs)
            .zip(&weights)
            .filter(|((chosen, oracle), _)| chosen == oracle)
            .map(|(_, &weight)| integer(weight, weight_unit))
            .sum::<BigInt>();
        report.weighted_optimal_rows = finite_value(&optimal_weight, weight_unit)?;
    }
    Ok(DecisionCostReport {
        total_weight,
        oracle_costs,
        cutoffs: reports,
    })
}
