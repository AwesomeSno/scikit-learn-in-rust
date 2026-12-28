use super::binary_ranking::{auc_positive, concordance};
use crate::{Labels, Result, Vector, mt19937::Mt19937};

pub(super) fn validate_counts(counts: &[usize], groups: usize) -> Result<()> {
    if counts.len() != groups
        || counts.iter().try_fold(0usize, |a, &b| a.checked_add(b)) != Some(groups)
    {
        return Err("expected one multiplicity per group, summing to the number of groups");
    }
    Ok(())
}

pub(super) fn sampled<T>(
    groups: usize,
    draws: usize,
    seed: u32,
    evaluate: impl Fn(&[usize]) -> T,
) -> impl Iterator<Item = T> {
    let mut rng = Mt19937::new(seed);
    let mut counts = vec![0; groups];
    (0..draws).map(move |_| {
        counts.fill(0);
        for _ in 0..groups {
            counts[rng.interval(groups - 1)] += 1;
        }
        evaluate(&counts)
    })
}

/// Sensitivity of first minus second AUC to sampling whole groups. This
/// conditions on fixed predictions and omits fitting and selection uncertainty.
/// The win fraction is descriptive; it is not a significance test.
#[derive(Debug, PartialEq)]
pub struct AucBootstrapReport {
    pub observed: f64,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    differences: Vec<f64>,
}

impl AucBootstrapReport {
    /// Linear interpolation at `(valid - 1) * probability` in sorted order.
    /// No valid draws gives `None`, a point mass gives that one value.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        if !(0.0..=1.0).contains(&probability) {
            return Err("expected a quantile probability in [0, 1]");
        }
        let d = &self.differences;
        if d.is_empty() {
            return Ok(None);
        }
        let index = probability * (d.len() - 1) as f64;
        let left = d[index.floor() as usize];
        let right = d[index.ceil() as usize];
        Ok(Some(left + index.fract() * (right - left)))
    }

    /// Distinguish a constant observed distribution from no support at all.
    pub fn is_degenerate(&self) -> Option<bool> {
        Some(self.differences.first()? == self.differences.last()?)
    }
}

#[derive(Debug)]
struct Order {
    rows: Vec<(usize, usize)>,
    ends: Vec<usize>,
}

impl Order {
    fn new(scores: &Vector, codes: &[(usize, usize)]) -> Self {
        let mut ids: Vec<_> = (0..scores.len()).collect();
        ids.sort_unstable_by(|&i, &j| scores[i].total_cmp(&scores[j]));
        let mut ends = Vec::new();
        let mut rows = Vec::with_capacity(ids.len());
        // Both signs of zero are adjacent and compare equal here.
        for tie in ids.chunk_by(|&i, &j| scores[i] == scores[j]) {
            rows.extend(tie.iter().map(|&i| codes[i]));
            ends.push(rows.len());
        }
        Self { rows, ends }
    }

    fn count(&self, multiplicities: &[usize]) -> (u128, usize) {
        let mut start = 0;
        concordance(self.ends.iter().map(|&end| {
            let mut pair = [0; 2];
            for &(group, label) in &self.rows[start..end] {
                pair[label] += multiplicities[group];
            }
            start = end;
            pair
        }))
    }
}

/// Cache both ascending score orders and their tie blocks once. The higher
/// of exactly two labels is positive. Each group draw repeats every member
/// row, so larger groups contribute more rows. Both scores use the same draw.
///
/// ```
/// use sklearn_rust::{array, metrics::PairedAucBootstrap};
/// let groups = [10,10,20,20,30,30];
/// let plan = PairedAucBootstrap::new(&array![1,0,1,0,1,0],
///     &array![1.,1.,2.,1.,3.,0.], &array![4.,1.,0.,2.,0.,2.], &groups)?;
/// assert_eq!(plan.difference(&[3,0,0])?, Some(-0.5));
/// let report = plan.sample(2_000, 42)?;
/// assert_eq!(report.observed, 5. / 9.);
/// assert_eq!(report.valid, 2_000);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug)]
pub struct PairedAucBootstrap {
    keys: Vec<usize>,
    sizes: Vec<usize>,
    first: Order,
    second: Order,
}

impl PairedAucBootstrap {
    pub fn new(y: &Labels, first: &Vector, second: &Vector, groups: &[usize]) -> Result<Self> {
        let hi = auc_positive(y, first)?;
        auc_positive(y, second)?;
        if y.len() != groups.len() {
            return Err("expected one group per observation");
        }
        let mut keys = groups.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let mut sizes = vec![0usize; keys.len()];
        let codes: Vec<_> = groups
            .iter()
            .zip(y)
            .map(|(id, &label)| {
                let g = keys.binary_search(id).unwrap();
                sizes[g] += 1;
                (g, usize::from(label == hi))
            })
            .collect();
        // Even drawing the largest group every time must fit the counters.
        keys.len()
            .checked_mul(*sizes.iter().max().unwrap())
            .ok_or("resampled row count overflow")?;
        Ok(Self {
            keys,
            sizes,
            first: Order::new(first, &codes),
            second: Order::new(second, &codes),
        })
    }

    /// Explicit multiplicities use this ascending order of distinct keys.
    pub fn groups(&self) -> &[usize] {
        &self.keys
    }

    /// Exactly G draws from G groups. A single-class draw is undefined.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        validate_counts(counts, self.keys.len())?;
        let n: usize = self.sizes.iter().zip(counts).map(|(s, c)| s * c).sum();
        let (a, neg) = self.first.count(counts);
        if neg == 0 || neg == n {
            return Ok(None);
        }
        let (b, _) = self.second.count(counts);
        // Take the integer difference before conversion, so rounding two
        // near-equal AUCs cannot turn a win or loss into a tie.
        let denom = 2 * neg as u128 * (n - neg) as u128;
        let gap = a.abs_diff(b) as f64 / denom as f64;
        Ok(Some(if a < b { -gap } else { gap }))
    }

    /// Stream explicit multiplicity vectors. Repeated draws count separately.
    pub fn resample<I, T>(&self, draws: I) -> Result<AucBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        self.summarize(draws.into_iter().map(|d| self.difference(d.as_ref())))
    }

    /// MT19937 with masked rejection sampling of uniform group indices.
    /// Uses one G-element count vector and retains one scalar per valid
    /// draw for quantiles. Never replaces a single-class draw.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<AucBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<f64>() {
            return Err("too many bootstrap draws");
        }
        self.summarize(sampled(self.keys.len(), draws, seed, |counts| {
            self.difference(counts)
        }))
    }

    fn summarize(
        &self,
        draws: impl Iterator<Item = Result<Option<f64>>>,
    ) -> Result<AucBootstrapReport> {
        let mut differences = Vec::new();
        let (mut wins, mut losses, mut undefined) = (0, 0, 0);
        for result in draws {
            if let Some(d) = result? {
                wins += usize::from(d > 0.);
                losses += usize::from(d < 0.);
                differences.push(d);
            } else {
                undefined += 1;
            }
        }
        let valid = differences.len();
        let attempted = valid + undefined;
        if attempted == 0 {
            return Err("expected at least one bootstrap draw");
        }
        differences.sort_unstable_by(f64::total_cmp);
        let observed = self.difference(&vec![1; self.keys.len()])?.unwrap();
        Ok(AucBootstrapReport {
            observed,
            attempted,
            valid,
            undefined,
            wins,
            ties: valid - wins - losses,
            losses,
            differences,
        })
    }
}
