//! Whole-group resampling of paired fixed-score average precision.
use super::cluster_bootstrap::{sampled, validate_counts};
use crate::binary_units::scaled;
use crate::{Labels, Result, Vector};
use libm::scalbn;
use num_bigint::{BigInt, Sign};

/// Descriptive sensitivity of first minus second AP to group composition.
///
/// No-positive draws are undefined, counted and not redrawn. Differences and
/// quantiles are `f64`; wins and losses retain the exact rational sign even if
/// a very small nonzero difference rounds to zero.
#[derive(Debug, PartialEq)]
pub struct AveragePrecisionBootstrapReport {
    pub observed: Option<f64>,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    differences: Vec<f64>,
}

impl AveragePrecisionBootstrapReport {
    /// Linear interpolation at `(valid - 1) * probability` in sorted order.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        if !(0.0..=1.0).contains(&probability) {
            return Err("expected a quantile probability in [0, 1]");
        }
        let values = &self.differences;
        if values.is_empty() {
            return Ok(None);
        }
        let index = probability * (values.len() - 1) as f64;
        let left = values[index.floor() as usize];
        let right = values[index.ceil() as usize];
        Ok(Some((left + index.fract() * (right - left)).clamp(-1., 1.)))
    }

    /// `None` means no supported draws; comparison is at `f64` precision.
    pub fn is_degenerate(&self) -> Option<bool> {
        Some(self.differences.first()? == self.differences.last()?)
    }
}

#[derive(Debug, PartialEq)]
struct Order {
    rows: Vec<(usize, bool)>,
    ends: Vec<usize>,
}

impl Order {
    fn new(scores: &Vector, codes: &[(usize, bool)]) -> Self {
        let mut indices: Vec<_> = (0..scores.len()).collect();
        indices.sort_unstable_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        let mut rows = Vec::with_capacity(indices.len());
        let mut ends = Vec::new();
        for tie in indices.chunk_by(|&i, &j| scores[i] == scores[j]) {
            let start = rows.len();
            rows.extend(tie.iter().map(|&i| codes[i]));
            rows[start..].sort_unstable();
            ends.push(rows.len());
        }
        Self { rows, ends }
    }

    fn steps(
        &self,
        counts: &[usize],
        mut visit: impl FnMut(usize, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let (mut start, mut seen, mut hits) = (0, 0usize, 0usize);
        for &end in &self.ends {
            let mut added = 0usize;
            for &(group, positive) in &self.rows[start..end] {
                let m = counts[group];
                seen = seen.checked_add(m).ok_or("resampled support overflow")?;
                if positive {
                    added = added.checked_add(m).ok_or("resampled support overflow")?;
                }
            }
            start = end;
            if added != 0 {
                hits = hits
                    .checked_add(added)
                    .ok_or("resampled support overflow")?;
                visit(added, hits, seen)?;
            }
        }
        Ok(())
    }

    fn bounds(&self, counts: &[usize]) -> Result<Bounds> {
        let mut bound = Bounds {
            lo: 0.,
            hi: 0.,
            sum: 0.,
            correction: 0.,
        };
        self.steps(counts, |added, hits, seen| {
            let (d, h, n) = (added as f64, hits as f64, seen as f64);
            // Each operand encloses its exact integer, then every rounded
            // positive multiply, divide and sum is widened by one float.
            let low = (d.next_down() * h.next_down()).next_down() / n.next_up();
            let high = (d.next_up() * h.next_up()).next_up() / n.next_down();
            bound.lo = (bound.lo + low.next_down()).next_down();
            bound.hi = (bound.hi + high.next_up()).next_up();
            let term = d * h / n;
            let adjusted = term - bound.correction;
            let next = bound.sum + adjusted;
            bound.correction = (next - bound.sum) - adjusted;
            bound.sum = next;
            Ok(())
        })?;
        Ok(bound)
    }
}

struct Bounds {
    lo: f64,
    hi: f64,
    sum: f64,
    correction: f64,
}

/// Cache both score orders and tie blocks for repeated paired group draws.
///
/// Labels are 0/1, scores are finite and larger scores favor the positive
/// class. Group IDs are sparse `usize` keys. A draw repeats every row in
/// each chosen group. No-positive draws return `None`, unlike the scalar AP
/// function's defined zero convention.
///
/// Each threshold includes all tied scores, including signed zeros. A pair
/// of outward-rounded bounds proves the sign when possible; overlapping
/// bounds fall back to an exact arbitrary-precision rational difference.
/// Thus wins, losses and ties do not depend on floating-point cancellation.
/// Very close differences can require substantial integer work.
#[derive(Debug)]
pub struct PairedAveragePrecisionBootstrap {
    keys: Vec<usize>,
    positives: Vec<usize>,
    sizes: Vec<usize>,
    first: Order,
    second: Order,
    identical: bool,
}

impl PairedAveragePrecisionBootstrap {
    pub fn new(y: &Labels, first: &Vector, second: &Vector, groups: &[usize]) -> Result<Self> {
        super::average_precision::validate(y, first)?;
        super::average_precision::validate(y, second)?;
        if groups.len() != y.len() {
            return Err("expected one group per observation");
        }
        let mut keys = groups.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let mut positives = vec![0usize; keys.len()];
        let mut sizes = vec![0usize; keys.len()];
        let mut codes = Vec::with_capacity(y.len());
        for (&label, &group) in y.iter().zip(groups) {
            let index = keys.binary_search(&group).unwrap();
            sizes[index] += 1;
            positives[index] += label;
            codes.push((index, label == 1));
        }
        keys.len()
            .checked_mul(*sizes.iter().max().unwrap())
            .ok_or("resampled row count overflow")?;
        let first = Order::new(first, &codes);
        let second = Order::new(second, &codes);
        let identical = first == second;
        Ok(Self {
            keys,
            positives,
            sizes,
            first,
            second,
            identical,
        })
    }

    /// Ascending distinct group keys, in multiplicity-vector order.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// First minus second on one draw, or `None` when no positives remain.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        Ok(self.evaluate(counts)?.map(|(value, _)| value))
    }

    fn evaluate(&self, counts: &[usize]) -> Result<Option<(f64, Sign)>> {
        validate_counts(counts, self.keys.len())?;
        let mut positive = 0usize;
        let mut total = 0usize;
        for ((&p, &n), &m) in self.positives.iter().zip(&self.sizes).zip(counts) {
            positive = positive
                .checked_add(p.checked_mul(m).ok_or("resampled support overflow")?)
                .ok_or("resampled support overflow")?;
            total = total
                .checked_add(n.checked_mul(m).ok_or("resampled support overflow")?)
                .ok_or("resampled support overflow")?;
        }
        if positive == 0 {
            return Ok(None);
        }
        if positive == total || self.identical {
            return Ok(Some((0., Sign::NoSign)));
        }
        let first = self.first.bounds(counts)?;
        let second = self.second.bounds(counts)?;
        let value = ((first.sum - second.sum) / positive as f64).clamp(-1., 1.);
        if first.lo > second.hi && value > 0. {
            return Ok(Some((value, Sign::Plus)));
        }
        if first.hi < second.lo && value < 0. {
            return Ok(Some((value, Sign::Minus)));
        }
        self.exact_difference(counts, positive).map(Some)
    }

    fn exact_difference(&self, counts: &[usize], positive: usize) -> Result<(f64, Sign)> {
        let (mut numerator, mut denominator) = (BigInt::from(0), BigInt::from(1));
        for (order, sign) in [(&self.first, 1), (&self.second, -1)] {
            order.steps(counts, |added, hits, seen| {
                let (_, digits) = (&denominator % BigInt::from(seen)).to_u64_digits();
                let common = gcd(seen, digits.first().copied().unwrap_or(0) as usize);
                let multiplier = seen / common;
                numerator = &numerator * multiplier
                    + (&denominator / common) * BigInt::from(added) * hits * sign;
                denominator *= multiplier;
                Ok(())
            })?;
        }
        let sign = numerator.sign();
        Ok((ratio(&numerator, &denominator, positive)?, sign))
    }

    /// Stream checked multiplicities, retaining supported differences.
    pub fn resample<I, T>(&self, draws: I) -> Result<AveragePrecisionBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(draws.into_iter().map(|draw| self.evaluate(draw.as_ref())))
    }

    /// Draw G group indices G times per attempt with seeded MT19937.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<AveragePrecisionBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<f64>() {
            return Err("too many bootstrap draws");
        }
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.evaluate(counts)
        }))
    }

    fn summarize(
        &self,
        draws: impl Iterator<Item = Result<Option<(f64, Sign)>>>,
    ) -> Result<AveragePrecisionBootstrapReport> {
        let (mut wins, mut ties, mut losses, mut undefined) = (0, 0, 0, 0);
        let mut differences = Vec::new();
        for draw in draws {
            match draw? {
                Some((value, sign)) => {
                    match sign {
                        Sign::Plus => wins += 1,
                        Sign::NoSign => ties += 1,
                        Sign::Minus => losses += 1,
                    }
                    differences.push(value);
                }
                None => undefined += 1,
            }
        }
        differences.sort_unstable_by(f64::total_cmp);
        let valid = differences.len();
        let observed = self.difference(&vec![1; self.keys.len()])?;
        Ok(AveragePrecisionBootstrapReport {
            observed,
            attempted: valid + undefined,
            valid,
            undefined,
            wins,
            ties,
            losses,
            differences,
        })
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn ratio(numerator: &BigInt, denominator: &BigInt, positives: usize) -> Result<f64> {
    if numerator.sign() == Sign::NoSign {
        return Ok(0.);
    }
    let n = i32::try_from(numerator.bits()).map_err(|_| "average precision ratio is too large")?;
    let d =
        i32::try_from(denominator.bits()).map_err(|_| "average precision ratio is too large")?;
    Ok(scalbn(
        scaled(numerator, -n) / scaled(denominator, -d) / positives as f64,
        n - d,
    )
    .clamp(-1., 1.))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_units::integer;

    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn outward_bounds_enclose_exact_integer_threshold_sums() {
        let mut state = 802;
        for _ in 0..1_000 {
            let mut scores = Vec::new();
            let mut codes = Vec::new();
            for _ in 0..20 {
                scores.push((next_random(&mut state) % 8) as f64);
                codes.push((
                    next_random(&mut state) as usize % 3,
                    next_random(&mut state) & 1 == 1,
                ));
            }
            let counts: Vec<_> = (0..3)
                .map(|_| (1usize << 53) + (next_random(&mut state) % 31) as usize)
                .collect();
            let order = Order::new(&Vector::from(scores), &codes);
            let bounds = order.bounds(&counts).unwrap();
            let (mut numerator, mut denominator) = (BigInt::from(0), BigInt::from(1));
            order
                .steps(&counts, |added, hits, seen| {
                    numerator = &numerator * seen + BigInt::from(added) * hits * &denominator;
                    denominator *= seen;
                    Ok(())
                })
                .unwrap();
            let exact = numerator << 1074usize;
            assert!(integer(bounds.lo, -1074) * &denominator <= exact);
            assert!(integer(bounds.hi, -1074) * &denominator >= exact);
        }
    }
}
