//! Pool fixed forecast errors by item, then resample the items together.
use super::cluster_bootstrap::{sampled, validate_counts};
use crate::{Result, Vector};
use libm::{frexp, scalbn};
use num_bigint::{BigInt, Sign};
use std::{cmp::Ordering, collections::BTreeMap};

#[cfg(test)]
mod tests;

/// Incumbent loss minus candidate loss. Positive means lower candidate loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegressionChange {
    pub mae: f64,
    pub rmse: f64,
}

/// Sensitivity of two fixed prediction vectors to sampling whole items.
/// This excludes training and model selection variability.
#[derive(Debug, PartialEq)]
pub struct RegressionBootstrapReport {
    pub items: usize,
    pub observed: RegressionChange,
    pub attempted: usize,
    /// Equal to `attempted`: the first invalid draw fails the entire operation.
    pub defined: usize,
    /// Rows: MAE change. Columns: RMSE change. Both axes are ordered
    /// candidate worse, tied, better, using the signs of the returned changes.
    pub joint: [[usize; 3]; 3],
    draws: Vec<RegressionChange>,
}

impl RegressionBootstrapReport {
    /// Paired changes in draw order. Both entries share the same sampled items.
    pub fn draws(&self) -> &[RegressionChange] {
        &self.draws
    }

    /// Marginal inverse empirical CDFs, without interpolation. Select rank
    /// `max(1, ceil(p * defined))` in each sorted column, comparing `p`
    /// with the empirical CDF steps `rank / defined` in `f64`. The two
    /// quantiles can come from different draws.
    pub fn quantile(&self, p: f64) -> Result<RegressionChange> {
        if !(0.0..=1.0).contains(&p) {
            return Err("expected a quantile probability in [0, 1]");
        }
        // Find the first step reaching p. Multiplication can move a jump
        // one rank to the right, e.g. 0.14 * 100 = 14.000000000000002.
        let n = self.draws.len();
        let (mut lo, mut hi) = (1, n);
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            if mid as f64 / (n as f64) < p {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let index = lo - 1;
        let mut values = self.draws.clone();
        let mae = values
            .select_nth_unstable_by(index, |a, b| a.mae.total_cmp(&b.mae))
            .1
            .mae;
        let rmse = values
            .select_nth_unstable_by(index, |a, b| a.rmse.total_cmp(&b.rmse))
            .1
            .rmse;
        Ok(RegressionChange { mae, rmse })
    }
}

// Each finite input is exactly an integer times a power of two. Use the
// finest unit present in this sample; ordinary small integers stay small.
// Exact totals make ties and row permutations independent of summation order.
fn parts(x: f64) -> (i64, i32) {
    let (fraction, exponent) = frexp(x);
    let m = (fraction * (1_u64 << 53) as f64) as i64;
    let zeros = m.trailing_zeros().min(53);
    (m >> zeros, exponent - 53 + zeros as i32)
}

#[derive(Default, Debug)]
struct Totals {
    rows: usize,
    absolute_gap: BigInt,
    squared: [BigInt; 2],
}

// Scale only the high bits for conversion to f64. The integer itself may
// be far outside the floating-point range, even for an ordinary mean.
fn scaled(x: &BigInt, exponent: i32) -> f64 {
    let shift = x.bits().saturating_sub(63) as usize;
    let high = u64::try_from(x.magnitude() >> shift).unwrap();
    let value = scalbn(high as f64, exponent + shift as i32);
    if x.sign() == Sign::Minus {
        -value
    } else {
        value
    }
}

impl Totals {
    fn add(&mut self, item: &Self, count: usize) {
        self.rows += item.rows * count;
        let add = |total: &mut BigInt, value: &BigInt| {
            if count == 1 {
                *total += value;
            } else {
                *total += value * count;
            }
        };
        add(&mut self.absolute_gap, &item.absolute_gap);
        for (total, value) in self.squared.iter_mut().zip(&item.squared) {
            add(total, value);
        }
    }

    fn change(&self, unit: i32) -> Result<RegressionChange> {
        let n = self.rows as f64;
        let bits = self.absolute_gap.bits() as i32;
        let mae = scalbn(scaled(&self.absolute_gap, -bits) / n, unit + bits);
        let [a, b] = &self.squared;
        let gap = a - b;
        // sqrt(A/n) - sqrt(B/n) = ((A-B)/n) / (sqrt(A/n) + sqrt(B/n)).
        // Normalize the numerator and pooled roots separately. Subtracting
        // two rounded roots could lose a small improvement (or overflow).
        let rmse = if gap.bits() == 0 {
            0.
        } else {
            let k = a.bits().max(b.bits()) as i32 / 2;
            let root = |s| (scaled(s, -2 * k) / n).sqrt();
            let d = gap.bits() as i32;
            scalbn((scaled(&gap, -d) / n) / (root(a) + root(b)), unit + d - k)
        };
        // Near MAX, rounding in either division can cause a false overflow,
        // or conceal a true one. Compare the exact totals at that boundary.
        if mae.abs().max(rmse.abs()) >= f64::MAX * (1. - 16. * f64::EPSILON) {
            return self.check_limit(unit, mae, rmse);
        }
        Ok(RegressionChange { mae, rmse })
    }

    #[cold]
    fn check_limit(&self, unit: i32, mae: f64, rmse: f64) -> Result<RegressionChange> {
        let limit = BigInt::from((1_u64 << 53) - 1) << (971 - unit) as usize;
        let absolute = &limit * self.rows;
        let squared = &absolute * limit;
        let [a, b] = &self.squared;
        let (high, low) = (a.max(b), a.min(b));
        // sqrt(high) - sqrt(low) > sqrt(squared) iff the excess is
        // positive and its square exceeds 4 * low * squared.
        let excess = high - low - &squared;
        let root_cmp = if excess.sign() == Sign::Minus {
            Ordering::Less
        } else {
            (&excess * &excess).cmp(&(low * squared * 4_u8))
        };
        let bounded = |v: f64, cmp| match cmp {
            Ordering::Greater => Err("regression change overflow; rescale targets and forecasts"),
            Ordering::Equal => Ok(f64::MAX.copysign(v)),
            Ordering::Less => Ok(v.clamp(-f64::MAX, f64::MAX)),
        };
        Ok(RegressionChange {
            mae: bounded(mae, self.absolute_gap.magnitude().cmp(absolute.magnitude()))?,
            rmse: bounded(rmse, root_cmp)?,
        })
    }
}

/// Paired MAE and RMSE reductions for **fixed** incumbent and candidate
/// forecasts. Every item has equal draw probability. An item contributes
/// all of its rows on every appearance. Divide by the number of sampled
/// rows, and take the square roots after pooling squared errors.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedRegressionBootstrap};
/// let plan = PairedRegressionBootstrap::new(
///     &array![0., 0., 0.], &array![6., 1., 1.], &array![2., 2., 2.], &[2, 17, 17])?;
/// assert!(plan.observed().mae > 0.);
/// assert_eq!(plan.leave_one_out(2)?.mae, -1.);
/// let report = plan.sample(2_000, 42)?;
/// assert_eq!(report.defined, 2_000);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedRegressionBootstrap {
    keys: Vec<usize>,
    items: Vec<Totals>,
    unit: i32,
    observed: RegressionChange,
}

impl PairedRegressionBootstrap {
    /// Supply one item key per row. Keys may be nonconsecutive. Finite inputs
    /// are accumulated in exact binary units before converting the reductions
    /// to `f64`. A nonfinite change is an error. Only per-item totals are kept.
    pub fn new(y: &Vector, incumbent: &Vector, candidate: &Vector, keys: &[usize]) -> Result<Self> {
        if y.is_empty() || [incumbent.len(), candidate.len(), keys.len()] != [y.len(); 3] {
            return Err("expected one target, two forecasts and one item key per row");
        }
        // MAX = (2^53 - 1) * 2^971 must also have an integral representation.
        let mut unit = 971;
        for &x in y.iter().chain(incumbent).chain(candidate) {
            if !x.is_finite() {
                return Err("expected finite targets and forecasts");
            }
            if x != 0. {
                unit = unit.min(parts(x).1);
            }
        }
        let integer = |x| {
            let (m, e) = parts(x);
            BigInt::from(m) << (e - unit).max(0) as usize
        };
        let mut by_item = BTreeMap::<_, Totals>::new();
        for (i, &key) in keys.iter().enumerate() {
            let item = by_item.entry(key).or_default();
            let target = integer(y[i]);
            let a = integer(incumbent[i]) - &target;
            let b = integer(candidate[i]) - target;
            item.rows += 1;
            item.squared[0] += &a * &a;
            item.squared[1] += &b * &b;
            item.absolute_gap += BigInt::from(a.into_parts().1) - BigInt::from(b.into_parts().1);
        }
        let (keys, items): (Vec<_>, Vec<_>) = by_item.into_iter().unzip();
        let mut all = Totals::default();
        for item in &items {
            keys.len()
                .checked_mul(item.rows)
                .ok_or("resampled row count overflow")?;
            all.add(item, 1);
        }
        Ok(Self {
            keys,
            items,
            unit,
            observed: all.change(unit)?,
        })
    }

    /// Ascending item keys, the order for explicit multiplicities.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Changes on the full sample with each item included once.
    pub fn observed(&self) -> RegressionChange {
        self.observed
    }

    /// Remove all readings of one known item. Requires at least two items.
    pub fn leave_one_out(&self, key: usize) -> Result<RegressionChange> {
        let omit = self
            .keys
            .binary_search(&key)
            .map_err(|_| "unknown item key")?;
        if self.keys.len() == 1 {
            return Err("omitting the only item would leave no rows");
        }
        let mut total = Totals::default();
        for (i, item) in self.items.iter().enumerate() {
            if i != omit {
                total.add(item, 1);
            }
        }
        total.change(self.unit)
    }

    /// One shared vector of G multiplicities summing to G, the number of items.
    pub fn difference(&self, counts: &[usize]) -> Result<RegressionChange> {
        validate_counts(counts, self.keys.len())?;
        let mut total = Totals::default();
        for (item, &count) in self.items.iter().zip(counts) {
            if count != 0 {
                total.add(item, count);
            }
        }
        total.change(self.unit)
    }

    /// Stream explicit counts, retaining one pair of changes per draw.
    pub fn resample<I, T>(&self, draws: I) -> Result<RegressionBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(draws.into_iter().map(|d| self.difference(d.as_ref())))
    }

    /// Draw G items with replacement per attempt using MT19937 and masked
    /// rejection sampling. A single item gives the observed changes every time.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<RegressionBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<RegressionChange>() {
            return Err("too many bootstrap draws");
        }
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        }))
    }

    fn summarize(
        &self,
        source: impl Iterator<Item = Result<RegressionChange>>,
    ) -> Result<RegressionBootstrapReport> {
        let mut draws = Vec::new();
        let mut joint = [[0; 3]; 3];
        let index = |v: f64| usize::from(v >= 0.) + usize::from(v > 0.);
        for pair in source {
            let change = pair?;
            joint[index(change.mae)][index(change.rmse)] += 1;
            draws.push(change);
        }
        if draws.is_empty() {
            return Err("expected at least one bootstrap draw");
        }
        Ok(RegressionBootstrapReport {
            items: self.keys.len(),
            observed: self.observed,
            attempted: draws.len(),
            defined: draws.len(),
            joint,
            draws,
        })
    }
}
