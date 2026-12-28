use super::binary_units::{common_unit, integer, mean};
use crate::{Matrix, Result, Vector};
use num_bigint::{BigInt, BigUint};

/// Exact one-sided sign flips of fixed, paired changes. Give each independent
/// item one row and each candidate one column, using the same loss and units.
/// Larger values indicate better outcomes. Flip the entire row together.
///
/// The reference assumes independent item vectors, each jointly invariant
/// under sign reversal under the null. Zero mean alone does not imply this.
/// Related folds, overlapping training data, asymmetric changes or unrecorded
/// tuning can invalidate the interpretation. These counts do not guarantee
/// future performance or strong family-wise error control under partial nulls.
///
/// ```
/// use sklearn_rust::metrics::SignFlipReport;
/// let report = SignFlipReport::from_rows(&[[1., -1.], [1., -1.]])?;
/// assert_eq!(report.assignments, 4);
/// assert_eq!(report.individual, [1, 4]);
/// assert_eq!(report.maximum, [2, 4]);
/// assert_eq!(report.global, 2);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug, PartialEq)]
pub struct SignFlipReport {
    /// Observed mean per candidate, in input order.
    pub observed: Vector,
    /// Assignments where each column meets or exceeds its own observed mean.
    pub individual: Vec<usize>,
    /// Assignments where any column meets or exceeds each observed mean.
    pub maximum: Vec<usize>,
    /// Assignments whose maximum meets or exceeds the largest observed mean.
    pub global: usize,
    /// All `2^items` assignments, including the original signs and all ties.
    pub assignments: usize,
}

impl SignFlipReport {
    /// Enumerate 1–16 items. Require at least one candidate, finite values,
    /// and all possible signed sums within the finite `f64` range. Compare
    /// sums exactly before rounding the displayed means.
    pub fn exact(changes: &Matrix) -> Result<Self> {
        Self::evaluate(changes.nrows(), changes.ncols(), |i, j| changes[[i, j]])
    }

    /// As [`Self::exact`], accepting rectangular rows without making a matrix.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self> {
        Self::check_items(rows.len())?;
        let columns = rows[0].as_ref().len();
        if rows.iter().any(|row| row.as_ref().len() != columns) {
            return Err("expected the same candidates for every item");
        }
        Self::evaluate(rows.len(), columns, |i, j| rows[i].as_ref()[j])
    }

    fn check_items(items: usize) -> Result<()> {
        if !(1..=16).contains(&items) {
            return Err("exact sign flips require 1 to 16 items");
        }
        Ok(())
    }

    fn evaluate(items: usize, columns: usize, get: impl Fn(usize, usize) -> f64) -> Result<Self> {
        Self::check_items(items)?;
        if columns == 0 {
            return Err("expected at least one candidate");
        }
        let get = &get;
        let unit = common_unit((0..items).flat_map(|i| (0..columns).map(move |j| get(i, j))))
            .ok_or("expected finite paired changes")?;
        let limit = integer(f64::MAX, unit);
        let mut original = vec![BigInt::default(); columns];
        let mut absolute = vec![BigUint::default(); columns];
        let mut twice = Vec::with_capacity(items);
        for i in 0..items {
            let mut row = Vec::with_capacity(columns);
            for j in 0..columns {
                let x = integer(get(i, j), unit);
                // A column can attain its sum of absolute values by aligning signs.
                absolute[j] += x.magnitude();
                if &absolute[j] > limit.magnitude() {
                    return Err("signed sum overflow; rescale all changes together");
                }
                original[j] += &x;
                row.push(x << 1_usize);
            }
            twice.push(row);
        }

        let assignments = 1_usize << items;
        let mut individual = vec![0; columns];
        let mut maximum = vec![0; columns];
        let mut sums = original.clone();
        for step in 0..assignments {
            if step != 0 {
                // Adjacent binary reflected Gray codes differ in exactly one
                // bit. Update every candidate with that same item's sign.
                let i = step.trailing_zeros() as usize;
                let negative = (step ^ (step >> 1)) & (1 << i) != 0;
                for (sum, change) in sums.iter_mut().zip(&twice[i]) {
                    if negative {
                        *sum -= change;
                    } else {
                        *sum += change;
                    }
                }
            }
            let best = sums.iter().max().unwrap();
            for (j, threshold) in original.iter().enumerate() {
                individual[j] += usize::from(&sums[j] >= threshold);
                maximum[j] += usize::from(best >= threshold);
            }
        }
        // The largest threshold has the fewest inclusive maximum matches.
        let global = *maximum.iter().min().unwrap();
        Ok(Self {
            observed: Vector::from_iter(original.iter().map(|sum| mean(sum, unit, items))),
            individual,
            maximum,
            global,
            assignments,
        })
    }
}
