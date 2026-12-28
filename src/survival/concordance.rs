//! Harrell concordance for fixed predictions, with optional strata.
use crate::Result;

/// Which end of a prediction is associated with an earlier event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiskDirection {
    HigherIsEarlier,
    LowerIsEarlier,
}

/// Counts of comparable pairs and their unweighted concordance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Concordance {
    pub comparable: u128,
    pub concordant: u128,
    pub discordant: u128,
    /// Equal predictions, including either sign of zero.
    pub tied: u128,
    /// `None` when no pair is comparable.
    pub score: Option<f64>,
}

impl Concordance {
    fn finish(&mut self) {
        self.score = (self.comparable != 0).then(|| {
            let total = self.comparable as f64;
            (self.concordant as f64 / total + 0.5 * (self.tied as f64 / total)).min(1.)
        });
    }

    fn add(&mut self, other: &Self) {
        self.comparable += other.comparable;
        self.concordant += other.concordant;
        self.discordant += other.discordant;
        self.tied += other.tied;
    }
}

/// One stratum and its within-stratum pair counts.
#[derive(Clone, Debug, PartialEq)]
pub struct StratumConcordance {
    pub group: usize,
    pub counts: Concordance,
}

/// Both means use only pairs within a stratum; unsupported strata remain visible.
#[derive(Clone, Debug, PartialEq)]
pub struct WithinStratumConcordance {
    /// Strata in increasing key order, including those with no comparable pairs.
    pub groups: Vec<StratumConcordance>,
    pub supported_groups: usize,
    pub unsupported_groups: usize,
    pub totals: Concordance,
    /// Equal weight per supported stratum, or `None` if none are supported.
    pub macro_score: Option<f64>,
    /// Equal weight per comparable pair, or `None` if there are no pairs.
    pub pair_weighted_score: Option<f64>,
}

impl WithinStratumConcordance {
    /// Refuse a supported-only summary when any input stratum has no pairs.
    pub fn require_complete(&self) -> Result<&Self> {
        if self.unsupported_groups != 0 {
            return Err("at least one stratum has no comparable pairs");
        }
        Ok(self)
    }
}

#[derive(Clone, Copy)]
struct Observation {
    group: usize,
    time: f64,
    risk: f64,
    event: bool,
    rank: usize,
}

fn observations(time: &[f64], event: &[bool], risk: &[f64]) -> Result<Vec<Observation>> {
    if time.is_empty() || time.len() != event.len() || time.len() != risk.len() {
        return Err("expected nonempty, equally sized times, events and predictions");
    }
    if time.iter().any(|t| !t.is_finite() || *t < 0.) || risk.iter().any(|r| !r.is_finite()) {
        return Err("expected nonnegative finite times and finite predictions");
    }
    Ok(time
        .iter()
        .zip(event)
        .zip(risk)
        .map(|((&time, &event), &risk)| Observation {
            group: 0,
            time: if time == 0. { 0. } else { time },
            risk: if risk == 0. { 0. } else { risk },
            event,
            rank: 0,
        })
        .collect())
}

struct Fenwick {
    tree: Vec<usize>,
    total: usize,
}

impl Fenwick {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0; size + 1],
            total: 0,
        }
    }

    fn insert(&mut self, rank: usize) {
        let mut i = rank + 1;
        while i < self.tree.len() {
            self.tree[i] += 1;
            i += 1usize << i.trailing_zeros();
        }
        self.total += 1;
    }

    // Number of inserted ranks strictly below `end`.
    fn prefix(&self, mut end: usize) -> usize {
        let mut count = 0;
        while end != 0 {
            count += self.tree[end];
            end &= end - 1;
        }
        count
    }
}

fn count_pairs(rows: &mut [Observation], direction: RiskDirection) -> Concordance {
    let mut values: Vec<_> = rows.iter().map(|row| row.risk).collect();
    values.sort_unstable_by(f64::total_cmp);
    values.dedup_by(|a, b| *a == *b);
    for row in rows.iter_mut() {
        row.rank = values
            .binary_search_by(|value| value.total_cmp(&row.risk))
            .unwrap();
    }
    rows.sort_unstable_by(|a, b| b.time.total_cmp(&a.time));

    let mut seen = Fenwick::new(values.len());
    let mut report = Concordance::default();
    for tied_time in rows.chunk_by(|a, b| a.time == b.time) {
        // Censors at the event time are comparable; other events at that
        // time are not. Later times were inserted in previous iterations.
        for row in tied_time.iter().filter(|row| !row.event) {
            seen.insert(row.rank);
        }
        for row in tied_time.iter().filter(|row| row.event) {
            let lower = seen.prefix(row.rank);
            let through = seen.prefix(row.rank + 1);
            let equal = through - lower;
            let higher = seen.total - through;
            let (good, bad) = match direction {
                RiskDirection::HigherIsEarlier => (lower, higher),
                RiskDirection::LowerIsEarlier => (higher, lower),
            };
            report.comparable += seen.total as u128;
            report.concordant += good as u128;
            report.discordant += bad as u128;
            report.tied += equal as u128;
        }
        for row in tied_time.iter().filter(|row| row.event) {
            seen.insert(row.rank);
        }
    }
    report.finish();
    report
}

/// Harrell concordance of fixed predictions for nonempty aligned observations.
///
/// Times must be finite and nonnegative, including time-zero events; risks
/// must be finite. An observed event is comparable with a later observation
/// or a censor at the same time. Events tied in time are not compared.
/// Prediction ties earn half credit, including signed zeros. Scores do not
/// account for model fitting or for uncertainty from choosing a checkpoint.
///
/// The count sweep takes O(n log n) time and O(n) auxiliary storage.
pub fn harrell_concordance(
    time: &[f64],
    event: &[bool],
    risk: &[f64],
    direction: RiskDirection,
) -> Result<Concordance> {
    let mut rows = observations(time, event, risk)?;
    Ok(count_pairs(&mut rows, direction))
}

/// Compare only pairs in the same stratum, and retain unsupported strata.
///
/// The macro mean gives equal weight to supported strata. The pair-weighted
/// mean gives equal weight to comparable within-stratum pairs, and does not
/// compare observations from different strata. Call `require_complete` if
/// all strata must have a defined score. Validation and ties follow
/// [`harrell_concordance`].
pub fn within_stratum_concordance(
    time: &[f64],
    event: &[bool],
    risk: &[f64],
    group: &[usize],
    direction: RiskDirection,
) -> Result<WithinStratumConcordance> {
    if group.len() != time.len() {
        return Err("expected one stratum per observation");
    }
    let mut rows = observations(time, event, risk)?;
    for (row, &key) in rows.iter_mut().zip(group) {
        row.group = key;
    }
    rows.sort_unstable_by_key(|row| row.group);

    let mut groups = Vec::new();
    let mut totals = Concordance::default();
    let (mut supported, mut sum) = (0, 0.);
    for block in rows.chunk_by_mut(|a, b| a.group == b.group) {
        let key = block[0].group;
        let counts = count_pairs(block, direction);
        totals.add(&counts);
        if let Some(score) = counts.score {
            supported += 1;
            sum += score;
        }
        groups.push(StratumConcordance { group: key, counts });
    }
    totals.finish();
    Ok(WithinStratumConcordance {
        unsupported_groups: groups.len() - supported,
        groups,
        supported_groups: supported,
        macro_score: (supported != 0).then(|| (sum / supported as f64).min(1.)),
        pair_weighted_score: totals.score,
        totals,
    })
}
