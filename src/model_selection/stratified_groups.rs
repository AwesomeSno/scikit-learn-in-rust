use super::{Split, from_test_folds};
use crate::{Labels, Result, mt19937::Mt19937};
use std::collections::BTreeMap;

/// Counts include zero entries for every class absent from a partition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldCoverage {
    pub train_rows: usize,
    pub test_rows: usize,
    pub train_groups: usize,
    pub test_groups: usize,
    pub train_counts: BTreeMap<usize, usize>,
    pub test_counts: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StratifiedGroupFolds {
    pub splits: Vec<Split>,
    pub coverage: Vec<FoldCoverage>,
    /// Number of distinct groups carrying each label.
    pub groups_per_class: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupCoverageError {
    /// Too few carriers: no group-preserving split can cover this class.
    InsufficientGroups {
        label: usize,
        groups: usize,
        folds: usize,
    },
    /// The greedy assignment missed this class. Another assignment may work.
    MissingClass { label: usize, fold: usize },
}

impl StratifiedGroupFolds {
    /// Require all labels in every validation fold and hence, for two or
    /// more folds, every training complement. Check the global label count
    /// separately when the downstream scorer requires exactly two classes.
    pub fn require_all_classes(&self) -> std::result::Result<(), GroupCoverageError> {
        let folds = self.splits.len();
        for (&label, &groups) in &self.groups_per_class {
            if groups < folds {
                return Err(GroupCoverageError::InsufficientGroups {
                    label,
                    groups,
                    folds,
                });
            }
        }
        for (fold, report) in self.coverage.iter().enumerate() {
            for (&label, &n) in &report.test_counts {
                if n == 0 {
                    return Err(GroupCoverageError::MissingClass { label, fold });
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Bucket {
    rows: Vec<usize>,
    counts: BTreeMap<usize, usize>,
}

/// Keep each group intact and greedily balance labels across validation
/// folds. The seed breaks ties between equally rare, equally sized groups.
/// For a strict coverage check, use [`stratified_group_k_fold_with_coverage`].
pub fn stratified_group_k_fold(
    y: &Labels,
    groups: &[usize],
    count: usize,
    seed: u32,
) -> Result<Vec<Split>> {
    Ok(stratified_group_k_fold_with_coverage(y, groups, count, seed)?.splits)
}

/// Report the actual class and group counts alongside each split.
/// Every row appears once in validation. Indices in each partition are
/// sorted. The heuristic prioritizes coverage over perfect size balance.
pub fn stratified_group_k_fold_with_coverage(
    y: &Labels,
    groups: &[usize],
    count: usize,
    seed: u32,
) -> Result<StratifiedGroupFolds> {
    if y.is_empty() || y.len() != groups.len() {
        return Err("expected one group per nonempty label");
    }
    let mut by_group = BTreeMap::<usize, Bucket>::new();
    let mut totals = BTreeMap::<usize, usize>::new();
    let mut carriers = BTreeMap::<usize, usize>::new();
    for (i, (&label, &key)) in y.iter().zip(groups).enumerate() {
        let group = by_group.entry(key).or_default();
        group.rows.push(i);
        let n = group.counts.entry(label).or_default();
        if *n == 0 {
            *carriers.entry(label).or_default() += 1;
        }
        *n += 1;
        *totals.entry(label).or_default() += 1;
    }
    let group_count = by_group.len();
    if count < 2 || count > group_count {
        return Err("require 2 <= folds <= number of groups");
    }
    let mut order: Vec<_> = by_group.into_values().collect();
    Mt19937::new(seed).shuffle(&mut order);
    order.sort_by_cached_key(|g| {
        (
            g.counts.keys().map(|k| carriers[k]).min().unwrap(),
            std::cmp::Reverse(g.rows.len()),
        )
    });
    let mut folds: Vec<_> = (0..count).map(|_| Bucket::default()).collect();
    let mut sizes = vec![0; count];
    for group in order {
        // Prefer newly covered classes, then minimize the increase in
        // squared class shares and squared row shares across all folds.
        let rank = |fold: &Bucket| {
            let mut covered = 0;
            let increase = |before: usize, add: usize, total: usize| {
                let ratio = add as f64 / total as f64;
                ratio * (2. * before as f64 / total as f64 + ratio)
            };
            let mut change = increase(fold.rows.len(), group.rows.len(), y.len());
            for (&label, &n) in &group.counts {
                let before = fold.counts.get(&label).copied().unwrap_or(0);
                covered += usize::from(before == 0);
                change += increase(before, n, totals[&label]);
            }
            (std::cmp::Reverse(covered), change, fold.rows.len())
        };
        let i = folds
            .iter()
            .map(rank)
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap()
            .0;
        sizes[i] += 1;
        folds[i].rows.extend(group.rows);
        for (label, n) in group.counts {
            *folds[i].counts.entry(label).or_default() += n;
        }
    }
    let mut coverage = Vec::with_capacity(count);
    let mut tests = Vec::with_capacity(count);
    for (mut fold, test_groups) in folds.into_iter().zip(sizes) {
        let mut train_counts = totals.clone();
        for (&label, n) in &mut train_counts {
            *n -= *fold.counts.entry(label).or_default();
        }
        coverage.push(FoldCoverage {
            train_rows: y.len() - fold.rows.len(),
            test_rows: fold.rows.len(),
            train_groups: group_count - test_groups,
            test_groups,
            train_counts,
            test_counts: fold.counts,
        });
        fold.rows.sort_unstable();
        tests.push(fold.rows);
    }
    Ok(StratifiedGroupFolds {
        splits: from_test_folds(y.len(), tests),
        coverage,
        groups_per_class: carriers,
    })
}
