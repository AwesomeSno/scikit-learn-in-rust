//! Within-group ranking and the sensitivity of pooled rankings to group removal.
use super::binary_ranking::auc_positive;
use crate::{Labels, Result, Vector};

#[derive(Debug, Clone, PartialEq)]
pub struct GroupAuc {
    pub group: usize,
    pub positives: usize,
    pub negatives: usize,
    pub pairs: u128,
    /// Undefined for a single-class group.
    pub auc: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WithinGroupAuc {
    /// All groups, in increasing key order.
    pub groups: Vec<GroupAuc>,
    pub evaluated_groups: usize,
    pub single_class_groups: usize,
    pub pairs: u128,
    pub macro_auc: Option<f64>,
    pub pair_weighted_auc: Option<f64>,
}

fn auc(twice_wins: u128, pairs: u128) -> f64 {
    twice_wins as f64 / (2 * pairs) as f64
}

type RankedRow = (usize, f64, bool);

// A counting pass avoids a global comparison sort for compact group IDs.
// Bound the extra scratch by one index per row even for arbitrary keys.
fn group_rows(
    actual: &Labels,
    scores: &Vector,
    groups: &[usize],
    positive: usize,
) -> (Vec<RankedRow>, usize) {
    let rows = groups
        .iter()
        .zip(scores)
        .zip(actual)
        .map(|((&g, &s), &y)| (g, s, y == positive));
    let lo = *groups.iter().min().unwrap();
    let span = groups.iter().max().unwrap() - lo;
    if span >= groups.len() {
        let mut ordered: Vec<_> = rows.collect();
        ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        return (ordered, 0);
    }
    let mut next = vec![0; span + 1];
    for &key in groups {
        next[key - lo] += 1;
    }
    let (mut offset, mut count) = (0, 0);
    for n in &mut next {
        count += usize::from(*n > 0);
        let size = *n;
        *n = offset;
        offset += size;
    }
    let mut ordered = vec![(0, 0., false); groups.len()];
    for row in rows {
        let i = &mut next[row.0 - lo];
        ordered[*i] = row;
        *i += 1;
    }
    for block in ordered.chunk_by_mut(|a, b| a.0 == b.0) {
        block.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    }
    (ordered, count)
}

/// Compare only positive-negative pairs in the same group. The larger of
/// the two global labels is positive. Ties, including signed zeros, earn
/// half credit. Both means exclude single-class groups and are `None` if
/// no group has both labels. The ordinary pooled AUC also compares groups.
pub fn within_group_roc_auc(
    actual: &Labels,
    scores: &Vector,
    groups: &[usize],
) -> Result<WithinGroupAuc> {
    let hi = auc_positive(actual, scores)?;
    if groups.len() != actual.len() {
        return Err("expected one group per observation");
    }
    let (rows, capacity) = group_rows(actual, scores, groups, hi);
    let mut report = Vec::with_capacity(capacity);
    let (mut evaluated, mut sum, mut wins, mut pairs) = (0, 0., 0u128, 0u128);
    for block in rows.chunk_by(|a, b| a.0 == b.0) {
        let counts = block.chunk_by(|a, b| a.1 == b.1).map(|tie| {
            let p = tie.iter().filter(|r| r.2).count();
            [tie.len() - p, p]
        });
        let (twice, negatives) = super::binary_ranking::concordance(counts);
        let positives = block.len() - negatives;
        let n = positives as u128 * negatives as u128;
        let value = (n > 0).then(|| auc(twice, n));
        if let Some(v) = value {
            evaluated += 1;
            sum += v;
            wins += twice;
            pairs += n;
        }
        report.push(GroupAuc {
            group: block[0].0,
            positives,
            negatives,
            pairs: n,
            auc: value,
        });
    }
    Ok(WithinGroupAuc {
        evaluated_groups: evaluated,
        single_class_groups: report.len() - evaluated,
        groups: report,
        pairs,
        macro_auc: if evaluated == 0 {
            None
        } else {
            Some(sum / evaluated as f64)
        },
        pair_weighted_auc: (pairs > 0).then(|| auc(wins, pairs)),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AucComparison {
    pub first: f64,
    pub second: f64,
    /// First minus second, on exactly the same observations.
    pub difference: f64,
}

impl AucComparison {
    fn new(a: u128, b: u128, pairs: u128) -> Self {
        let first = auc(a, pairs);
        let second = auc(b, pairs);
        Self {
            first,
            second,
            difference: first - second,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AucOmission {
    pub group: usize,
    pub rows: usize,
    pub positives: usize,
    pub negatives: usize,
    pub remaining_pairs: u128,
    /// Undefined when fewer than two classes remain.
    pub remaining: Option<AucComparison>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeaveOneGroupOutAuc {
    pub full: AucComparison,
    /// One entry per omitted group, in increasing key order.
    pub omissions: Vec<AucOmission>,
}

#[derive(Clone, Default)]
struct Incident {
    below: usize,
    // Twice the wins incident on at least one endpoint in the group.
    removed: u128,
}

fn removal_counts(
    scores: &Vector,
    codes: &[(usize, bool)],
    group_count: usize,
    positives: usize,
) -> (u128, Vec<Incident>) {
    let mut rows: Vec<_> = scores
        .iter()
        .zip(codes)
        .map(|(&s, &(g, p))| (s, g, p))
        .collect();
    // Sort by numeric score, then group *inside* each complete tie, even
    // for -0.0 and +0.0. Both vectors were checked for finiteness.
    rows.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let mut incident = vec![Incident::default(); group_count];
    let (mut below, mut above, mut total) = (0u128, positives as u128, 0u128);
    for tie in rows.chunk_by(|a, b| a.0 == b.0) {
        let p = tie.iter().filter(|r| r.2).count() as u128;
        let n = tie.len() as u128 - p;
        above -= p;
        total += p * (2 * below + n);
        for group in tie.chunk_by(|a, b| a.1 == b.1) {
            let state = &mut incident[group[0].1];
            let pos = group.iter().filter(|r| r.2).count() as u128;
            let neg = group.len() as u128 - pos;
            // Count all negative endpoints, then only positive endpoints
            // whose negative counterpart lies outside the omitted group.
            // This counts internal wins once and avoids a doubled total.
            state.removed +=
                neg * (2 * above + p) + pos * (2 * (below - state.below as u128) + (n - neg));
            state.below += neg as usize;
        }
        below += n;
    }
    (total, incident)
}

/// Compare two pooled binary ROC AUCs after omitting each whole group.
/// Retains cross-group pairs among the remaining rows. This is descriptive
/// sensitivity analysis; the omissions overlap and are dependent.
/// O(n log n) time, one sort per score vector, O(n + groups) scratch.
pub fn leave_one_group_out_roc_auc(
    actual: &Labels,
    first: &Vector,
    second: &Vector,
    groups: &[usize],
) -> Result<LeaveOneGroupOutAuc> {
    let hi = auc_positive(actual, first)?;
    auc_positive(actual, second)?;
    if groups.len() != actual.len() {
        return Err("expected one group per observation");
    }
    let mut keys = groups.to_vec();
    keys.sort_unstable();
    keys.dedup();
    let mut counts = vec![[0usize; 2]; keys.len()];
    let codes: Vec<_> = groups
        .iter()
        .zip(actual)
        .map(|(key, &y)| {
            let g = keys.binary_search(key).unwrap();
            counts[g][usize::from(y == hi)] += 1;
            (g, y == hi)
        })
        .collect();
    let p: usize = counts.iter().map(|c| c[1]).sum();
    let n = actual.len() - p;
    let (a, left) = removal_counts(first, &codes, keys.len(), p);
    let (b, right) = removal_counts(second, &codes, keys.len(), p);
    let omissions = keys
        .into_iter()
        .enumerate()
        .map(|(i, group)| {
            let [negatives, positives] = counts[i];
            let remaining_pairs = (p - positives) as u128 * (n - negatives) as u128;
            let remaining = (remaining_pairs > 0).then(|| {
                AucComparison::new(a - left[i].removed, b - right[i].removed, remaining_pairs)
            });
            AucOmission {
                group,
                rows: positives + negatives,
                positives,
                negatives,
                remaining_pairs,
                remaining,
            }
        })
        .collect();
    Ok(LeaveOneGroupOutAuc {
        full: AucComparison::new(a, b, p as u128 * n as u128),
        omissions,
    })
}
