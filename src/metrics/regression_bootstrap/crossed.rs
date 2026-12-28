//! Paired regression changes from independently sampled crossed group axes.
use super::{RegressionChange, Totals};
use crate::binary_units::{common_unit, integer};
use crate::{Result, Vector};
use num_bigint::BigInt;
use std::collections::BTreeMap;

#[derive(Debug)]
struct Cell {
    left: usize,
    right: usize,
    totals: Totals,
}

/// Paired MAE and RMSE changes for two independently resampled group axes.
///
/// Only observed intersections are retained. Each sampled intersection is
/// weighted by the product of its left and right multiplicities, and each
/// observation within it contributes once per copy. Losses are pooled over
/// sessions before the MAE difference and RMSE square roots are calculated.
/// Positive changes mean the candidate has lower loss.
///
/// This describes sensitivity to group composition for fixed forecasts; it
/// does not include training or model-selection uncertainty. Left and right
/// keys occupy separate namespaces, even when their numeric values coincide.
#[derive(Debug)]
pub struct CrossedPairedRegressionBootstrap {
    left_keys: Vec<usize>,
    right_keys: Vec<usize>,
    cells: Vec<Cell>,
    unit: i32,
    observed: RegressionChange,
}

impl CrossedPairedRegressionBootstrap {
    /// Fit on one finite target, two forecasts and one key per axis per row.
    /// Keys can be sparse and unordered; only observed intersections are
    /// stored. No individual rows or dense Cartesian grid are retained.
    pub fn new(
        y: &Vector,
        incumbent: &Vector,
        candidate: &Vector,
        left: &[usize],
        right: &[usize],
    ) -> Result<Self> {
        if y.is_empty()
            || [incumbent.len(), candidate.len(), left.len(), right.len()] != [y.len(); 4]
        {
            return Err("expected one target, two forecasts and two group keys per row");
        }
        let unit = common_unit(y.iter().chain(incumbent).chain(candidate).copied())
            .ok_or("expected finite targets and forecasts")?;
        let mut left_keys = left.to_vec();
        left_keys.sort_unstable();
        left_keys.dedup();
        let mut right_keys = right.to_vec();
        right_keys.sort_unstable();
        right_keys.dedup();
        let mut by_cell = BTreeMap::<(usize, usize), Totals>::new();
        for i in 0..y.len() {
            let totals = by_cell.entry((left[i], right[i])).or_default();
            let target = integer(y[i], unit);
            let a = integer(incumbent[i], unit) - &target;
            let b = integer(candidate[i], unit) - target;
            totals.rows = totals.rows.checked_add(1).ok_or("session count overflow")?;
            totals.squared[0] += &a * &a;
            totals.squared[1] += &b * &b;
            totals.absolute_gap += BigInt::from(a.into_parts().1) - BigInt::from(b.into_parts().1);
        }
        let mut all = Totals::default();
        let mut cells = Vec::with_capacity(by_cell.len());
        for ((left, right), totals) in by_cell {
            add_checked(&mut all, &totals, 1)?;
            cells.push(Cell {
                left: left_keys.binary_search(&left).expect("observed left key"),
                right: right_keys
                    .binary_search(&right)
                    .expect("observed right key"),
                totals,
            });
        }
        let observed = all.change(unit)?;
        Ok(Self {
            left_keys,
            right_keys,
            cells,
            unit,
            observed,
        })
    }

    /// Ascending left-axis keys, the order for left multiplicities.
    pub fn left_groups(&self) -> &[usize] {
        &self.left_keys
    }

    /// Ascending right-axis keys, the order for right multiplicities.
    pub fn right_groups(&self) -> &[usize] {
        &self.right_keys
    }

    /// Number of observed intersections retained, not the dense grid size.
    pub fn observed_intersections(&self) -> usize {
        self.cells.len()
    }

    /// Changes on the original sessions with each axis key included once.
    pub fn observed(&self) -> RegressionChange {
        self.observed
    }

    /// Evaluate one pair of axis multiplicity vectors.
    ///
    /// Each vector must sum to the number of original keys on its own axis.
    /// A valid selection with no observed sessions returns `None`. Invalid
    /// counts, arithmetic overflow and nonfinite changes return an error.
    pub fn difference(&self, left: &[usize], right: &[usize]) -> Result<Option<RegressionChange>> {
        super::super::cluster_bootstrap::validate_counts(left, self.left_keys.len())?;
        super::super::cluster_bootstrap::validate_counts(right, self.right_keys.len())?;
        let mut total = Totals::default();
        for cell in &self.cells {
            let count = pair_weight(left[cell.left], right[cell.right])?;
            if count != 0 {
                add_checked(&mut total, &cell.totals, count)?;
            }
        }
        if total.rows == 0 {
            Ok(None)
        } else {
            total.change(self.unit).map(Some)
        }
    }
}

fn pair_weight(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or("crossed multiplicity overflow")
}

fn add_checked(total: &mut Totals, cell: &Totals, count: usize) -> Result<()> {
    let rows = cell
        .rows
        .checked_mul(count)
        .ok_or("resampled session count overflow")?;
    total
        .rows
        .checked_add(rows)
        .ok_or("resampled session count overflow")?;
    // The existing addition is exact for losses; its row arithmetic is safe
    // after the checks above.
    total.add(cell, count);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_weight_and_session_boundaries() {
        assert!(pair_weight(usize::MAX, 2).is_err());
        assert_eq!(pair_weight(usize::MAX, 1), Ok(usize::MAX));
        let cell = Totals {
            rows: 2,
            ..Default::default()
        };
        let mut total = Totals::default();
        assert!(add_checked(&mut total, &cell, usize::MAX).is_err());
        let mut total = Totals {
            rows: usize::MAX,
            ..Default::default()
        };
        assert!(add_checked(&mut total, &cell, 1).is_err());
    }
}
