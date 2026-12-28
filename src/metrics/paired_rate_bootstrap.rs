//! Paired ratios of grouped binomial counts resampled within fixed strata.
use crate::{Result, mt19937::Mt19937};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::mem::size_of;

/// Descriptive variability of a paired difference in pooled rates.
///
/// The distribution is conditional on the supplied outcomes and selected
/// groups. It does not include training or model-selection uncertainty.
/// Undefined draws are counted and excluded from quantiles and intervals.
#[derive(Debug, PartialEq)]
pub struct StratifiedRateBootstrapReport {
    /// First pooled rate minus second, with each group included once.
    pub observed: f64,
    pub attempted: usize,
    pub valid: usize,
    pub undefined: usize,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    differences: Vec<f64>,
}

impl StratifiedRateBootstrapReport {
    /// Linear interpolation at `(valid - 1) * probability` in sorted order.
    /// Returns `None` when no draw has both denominators.
    pub fn quantile(&self, probability: f64) -> Result<Option<f64>> {
        if !(0.0..=1.0).contains(&probability) {
            return Err("expected a quantile probability in [0, 1]");
        }
        if self.differences.is_empty() {
            return Ok(None);
        }
        let index = probability * (self.differences.len() - 1) as f64;
        let left = self.differences[index.floor() as usize];
        let right = self.differences[index.ceil() as usize];
        Ok(Some(left + index.fract() * (right - left)))
    }

    /// Quantiles at the requested lower and upper probabilities.
    /// Returns `None` if no draws are defined.
    pub fn interval(&self, lower: f64, upper: f64) -> Result<Option<(f64, f64)>> {
        if !(0.0..=1.0).contains(&lower) || !(0.0..=1.0).contains(&upper) || lower > upper {
            return Err("expected ordered interval probabilities in [0, 1]");
        }
        match (self.quantile(lower)?, self.quantile(upper)?) {
            (Some(low), Some(high)) => Ok(Some((low, high))),
            _ => Ok(None),
        }
    }
}

/// Preaggregated paired binomial counts for whole-group stratified resampling.
///
/// Each input row is `[successes_a, trials_a, successes_b, trials_b]`. The
/// row order defines group indices in [`Self::resample_indices`] and the
/// positions in explicit multiplicities. The input has one row per group:
/// callers must combine multiple records from the same group before fitting.
/// A group with zero exposure remains in its stratum's sampling population.
///
/// Each draw samples the original number of groups within each stratum.
/// Four counters share the same group multiplicities. The estimand pools all
/// selected groups across strata before taking either ratio; it does not
/// average group or stratum rates. Exact checked `u128` cross-products decide
/// win, tie or loss before the difference is converted to `f64`. Count or
/// cross-product overflow is an error, rather than a rounded comparison.
#[derive(Debug)]
pub struct PairedStratifiedRateBootstrap {
    groups: Vec<[u64; 4]>,
    group_strata: Vec<usize>,
    group_stratum_index: Vec<usize>,
    members: Vec<Vec<usize>>,
    observed: f64,
}

impl PairedStratifiedRateBootstrap {
    /// Validate one binomial count tuple and one stratum key per group.
    /// Both denominators must be positive on the original groups combined.
    pub fn new(groups: &[[u64; 4]], strata: &[usize]) -> Result<Self> {
        if groups.is_empty() || groups.len() != strata.len() {
            return Err("expected nonempty groups with one stratum key each");
        }
        if groups.iter().any(|g| g[0] > g[1] || g[2] > g[3]) {
            return Err("successes must not exceed trials");
        }
        let mut totals = [0_u128; 4];
        for group in groups {
            add_group(&mut totals, group, 1)?;
        }
        let observed = difference(totals)?
            .ok_or("original pooled rates require both denominators")?
            .0;

        let mut ids = HashMap::new();
        let mut members = Vec::<Vec<usize>>::new();
        let mut group_stratum_index = Vec::with_capacity(groups.len());
        for (group, &key) in strata.iter().enumerate() {
            let next = members.len();
            let index = *ids.entry(key).or_insert_with(|| {
                members.push(Vec::new());
                next
            });
            members[index].push(group);
            group_stratum_index.push(index);
        }
        Ok(Self {
            groups: groups.to_vec(),
            group_strata: strata.to_vec(),
            group_stratum_index,
            members,
            observed,
        })
    }

    /// Group counts in their original order.
    pub fn groups(&self) -> &[[u64; 4]] {
        &self.groups
    }

    /// One original stratum key per group, in the same order.
    pub fn group_strata(&self) -> &[usize] {
        &self.group_strata
    }

    pub fn stratum_count(&self) -> usize {
        self.members.len()
    }

    pub fn observed(&self) -> f64 {
        self.observed
    }

    /// Evaluate one checked multiplicity vector in the original group order.
    /// Its total within each stratum must equal that stratum's group count.
    pub fn difference(&self, counts: &[usize]) -> Result<Option<f64>> {
        let mut stratum_counts = vec![0; self.stratum_count()];
        self.validate_counts(counts, &mut stratum_counts)?;
        Ok(self.evaluate(counts)?.map(|(value, _)| value))
    }

    /// Stream explicit multiplicity vectors without retaining the draw table.
    pub fn resample<I, T>(&self, draws: I) -> Result<StratifiedRateBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        let mut stratum_counts = vec![0; self.stratum_count()];
        self.summarize(draws.into_iter().map(|draw| {
            let counts = draw.as_ref();
            self.validate_counts(counts, &mut stratum_counts)?;
            self.evaluate(counts)
        }))
    }

    /// Stream explicit draws of group indices. Each draw has as many entries
    /// from each stratum as there were original groups in that stratum.
    pub fn resample_indices<I, T>(&self, draws: I) -> Result<StratifiedRateBootstrapReport>
    where
        I: IntoIterator<Item = T>,
        T: AsRef<[usize]>,
    {
        let mut counts = vec![0_usize; self.groups.len()];
        let mut stratum_counts = vec![0; self.stratum_count()];
        self.summarize(draws.into_iter().map(|draw| {
            let indices = draw.as_ref();
            if indices.len() != self.groups.len() {
                return Err("expected one sampled index per original group");
            }
            counts.fill(0);
            for &index in indices {
                let count = counts
                    .get_mut(index)
                    .ok_or("sampled group index out of bounds")?;
                *count = count.checked_add(1).ok_or("group multiplicity overflow")?;
            }
            self.validate_counts(&counts, &mut stratum_counts)?;
            self.evaluate(&counts)
        }))
    }

    /// Draw within each stratum using seeded MT19937. Scratch is reused
    /// across draws; individual item rows are never expanded.
    pub fn sample(&self, draws: usize, seed: u32) -> Result<StratifiedRateBootstrapReport> {
        if draws > isize::MAX as usize / size_of::<f64>() {
            return Err("too many bootstrap draws");
        }
        let mut rng = Mt19937::new(seed);
        let mut counts = vec![0_usize; self.groups.len()];
        self.summarize((0..draws).map(|_| {
            counts.fill(0);
            for members in &self.members {
                for _ in members {
                    let index = members[rng.interval(members.len() - 1)];
                    counts[index] = counts[index]
                        .checked_add(1)
                        .ok_or("group multiplicity overflow")?;
                }
            }
            self.evaluate(&counts)
        }))
    }

    fn validate_counts(&self, counts: &[usize], scratch: &mut [usize]) -> Result<()> {
        if counts.len() != self.groups.len() {
            return Err("expected one multiplicity per group");
        }
        scratch.fill(0);
        for (&count, &stratum) in counts.iter().zip(&self.group_stratum_index) {
            scratch[stratum] = scratch[stratum]
                .checked_add(count)
                .ok_or("stratum multiplicity overflow")?;
        }
        if scratch
            .iter()
            .zip(&self.members)
            .any(|(&count, members)| count != members.len())
        {
            return Err("sampled group count differs from its stratum size");
        }
        Ok(())
    }

    fn evaluate(&self, counts: &[usize]) -> Result<Option<(f64, Ordering)>> {
        let mut totals = [0_u128; 4];
        for (group, &count) in self.groups.iter().zip(counts) {
            if count != 0 {
                add_group(&mut totals, group, count)?;
            }
        }
        difference(totals)
    }

    fn summarize(
        &self,
        draws: impl Iterator<Item = Result<Option<(f64, Ordering)>>>,
    ) -> Result<StratifiedRateBootstrapReport> {
        let mut differences = Vec::new();
        let (mut wins, mut ties, mut losses, mut undefined) = (0_usize, 0_usize, 0_usize, 0_usize);
        for draw in draws {
            match draw? {
                Some((value, sign)) => {
                    let counter = match sign {
                        Ordering::Greater => &mut wins,
                        Ordering::Equal => &mut ties,
                        Ordering::Less => &mut losses,
                    };
                    *counter = counter
                        .checked_add(1)
                        .ok_or("bootstrap draw count overflow")?;
                    differences.push(value);
                }
                None => {
                    undefined = undefined
                        .checked_add(1)
                        .ok_or("bootstrap draw count overflow")?
                }
            }
        }
        differences.sort_unstable_by(f64::total_cmp);
        let valid = differences.len();
        let attempted = valid
            .checked_add(undefined)
            .ok_or("bootstrap draw count overflow")?;
        Ok(StratifiedRateBootstrapReport {
            observed: self.observed,
            attempted,
            valid,
            undefined,
            wins,
            ties,
            losses,
            differences,
        })
    }
}

fn add_group(totals: &mut [u128; 4], group: &[u64; 4], multiplicity: usize) -> Result<()> {
    for (total, &value) in totals.iter_mut().zip(group) {
        let weighted = u128::from(value)
            .checked_mul(multiplicity as u128)
            .ok_or("resampled count overflow")?;
        *total = total
            .checked_add(weighted)
            .ok_or("resampled count overflow")?;
    }
    Ok(())
}

fn difference([a, n, b, m]: [u128; 4]) -> Result<Option<(f64, Ordering)>> {
    if n == 0 || m == 0 {
        return Ok(None);
    }
    let first = a.checked_mul(m).ok_or("rate comparison overflow")?;
    let second = b.checked_mul(n).ok_or("rate comparison overflow")?;
    let sign = first.cmp(&second);
    let magnitude = ((first.abs_diff(second) as f64 / n as f64) / m as f64).min(1.);
    let value = match sign {
        Ordering::Greater => magnitude,
        Ordering::Equal => 0.,
        Ordering::Less => -magnitude,
    };
    Ok(Some((value, sign)))
}
