use sklearn_rust::{
    Labels, Result, Vector,
    metrics::{AucPairPartition, PairedAucBootstrap},
};
use std::collections::BTreeMap;

fn credit(scores: &[f64], positive: usize, negative: usize) -> i128 {
    2 * i128::from(scores[positive] > scores[negative])
        + i128::from(scores[positive] == scores[negative])
}

// Independent direct enumeration: do not sort or use a group-pair table.
fn cells(
    y: &[usize],
    first: &[f64],
    second: &[f64],
    groups: &[usize],
) -> BTreeMap<(usize, usize), (u128, i128)> {
    let mut result = BTreeMap::new();
    for &positive in groups {
        for &negative in groups {
            result.entry((positive, negative)).or_insert((0, 0));
        }
    }
    let high = *y.iter().max().unwrap();
    for i in 0..y.len() {
        for j in 0..y.len() {
            if y[i] == high && y[j] != high {
                let cell = result.get_mut(&(groups[i], groups[j])).unwrap();
                cell.0 += 1;
                cell.1 += credit(first, i, j) - credit(second, i, j);
            }
        }
    }
    result
}

fn check_partition(actual: &AucPairPartition, pairs: u128, change: i128, total: u128) {
    assert_eq!((actual.pairs, actual.double_credit_change), (pairs, change));
    match (actual.conditional_change, pairs) {
        (None, 0) => {}
        (Some(value), count) if count > 0 => {
            assert!((value - change as f64 / (2 * count) as f64).abs() <= 2e-15);
        }
        other => panic!("wrong conditional change: {other:?}"),
    }
    assert!((actual.pooled_contribution - change as f64 / (2 * total) as f64).abs() <= 2e-15);
}

fn check_case(y: &[usize], first: &[f64], second: &[f64], groups: &[usize]) -> Result<()> {
    let plan = PairedAucBootstrap::new(
        &Labels::from_vec(y.to_vec()),
        &Vector::from_vec(first.to_vec()),
        &Vector::from_vec(second.to_vec()),
        groups,
    )?;
    let expected = cells(y, first, second, groups);
    let table = plan.prepare_draws()?;
    let actual: BTreeMap<_, _> = table
        .group_pairs()
        .map(|cell| {
            (
                (cell.positive_group, cell.negative_group),
                (cell.pairs, cell.double_credit_change),
            )
        })
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(table.group_pairs().len(), plan.groups().len().pow(2));

    let (mut within, mut between) = ((0_u128, 0_i128), (0_u128, 0_i128));
    for (&(positive, negative), &(pairs, change)) in &expected {
        let part = if positive == negative {
            &mut within
        } else {
            &mut between
        };
        part.0 += pairs;
        part.1 += change;
    }
    let total = within.0 + between.0;
    let change = within.1 + between.1;
    let report = plan.decompose();
    check_partition(&report.within, within.0, within.1, total);
    check_partition(&report.between, between.0, between.1, total);
    check_partition(&report.total, total, change, total);
    assert_eq!(
        report.total.conditional_change,
        plan.difference(&vec![1; plan.groups().len()])?
    );
    assert!(
        (report.within.pooled_contribution + report.between.pooled_contribution
            - report.total.pooled_contribution)
            .abs()
            <= 2e-15
    );
    Ok(())
}

#[test]
fn reversal_fixture_exposes_directional_cells_and_contributions() -> Result<()> {
    let y = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0];
    let groups = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let old = [4., 3., 2., 1., 8., 7., 6., 5., 12., 11., 10., 9.];
    let new = [4., 3., 2., 1., 4., 2., 3., 1., 4., 2., 3., 1.];
    let plan = PairedAucBootstrap::new(
        &Labels::from_vec(y.to_vec()),
        &Vector::from_vec(new.to_vec()),
        &Vector::from_vec(old.to_vec()),
        &groups,
    )?;
    let report = plan.decompose();
    check_partition(&report.within, 12, -4, 36);
    check_partition(&report.between, 24, 16, 36);
    check_partition(&report.total, 36, 12, 36);
    let matrix: Vec<_> = plan
        .prepare_draws()?
        .group_pairs()
        .map(|cell| cell.double_credit_change)
        .collect();
    assert_eq!(matrix, [0, 7, 7, -1, -2, 6, -1, -2, -2]);
    let swapped = PairedAucBootstrap::new(
        &Labels::from_vec(y.to_vec()),
        &Vector::from_vec(old.to_vec()),
        &Vector::from_vec(new.to_vec()),
        &groups,
    )?;
    let inverse = swapped.decompose();
    for (forward, reverse) in [
        (report.within, inverse.within),
        (report.between, inverse.between),
        (report.total, inverse.total),
    ] {
        assert_eq!(forward.pairs, reverse.pairs);
        assert_eq!(forward.double_credit_change, -reverse.double_credit_change);
        assert_eq!(
            forward.conditional_change,
            reverse.conditional_change.map(|v| -v)
        );
        assert_eq!(forward.pooled_contribution, -reverse.pooled_contribution);
    }
    let forward_table = plan.prepare_draws()?;
    let reverse_table = swapped.prepare_draws()?;
    for (forward, reverse) in forward_table.group_pairs().zip(reverse_table.group_pairs()) {
        assert_eq!(
            (
                forward.positive_group,
                forward.negative_group,
                forward.pairs
            ),
            (
                reverse.positive_group,
                reverse.negative_group,
                reverse.pairs
            )
        );
        assert_eq!(forward.double_credit_change, -reverse.double_credit_change);
    }
    check_case(&y, &new, &old, &groups)?;
    check_case(&y, &old, &new, &groups)?;
    let relabeled: Vec<_> = groups.iter().map(|&g| [9, 70, usize::MAX][g]).collect();
    let reversed = |values: &[f64]| values.iter().rev().copied().collect::<Vec<_>>();
    let shuffled_y = y.iter().rev().copied().collect::<Vec<_>>();
    let shuffled_new = reversed(&new);
    let shuffled_old = reversed(&old);
    let shuffled_groups = relabeled.iter().rev().copied().collect::<Vec<_>>();
    let shuffled = PairedAucBootstrap::new(
        &Labels::from_vec(shuffled_y.clone()),
        &Vector::from_vec(shuffled_new.clone()),
        &Vector::from_vec(shuffled_old.clone()),
        &shuffled_groups,
    )?;
    assert_eq!(report, shuffled.decompose());
    check_case(&shuffled_y, &shuffled_new, &shuffled_old, &shuffled_groups)?;
    Ok(())
}

#[test]
fn empty_partitions_single_class_groups_and_signed_zero() -> Result<()> {
    check_case(
        &[0, 0, 1, 1],
        &[0., -0., 1., 2.],
        &[2., 1., 0., -0.],
        &[3, 3, 9, 9],
    )?;
    let plan = PairedAucBootstrap::new(
        &Labels::from_vec(vec![0, 0, 1, 1]),
        &Vector::from_vec(vec![0., -0., 1., 2.]),
        &Vector::from_vec(vec![2., 1., 0., -0.]),
        &[3, 3, 9, 9],
    )?;
    assert_eq!(plan.decompose().within.conditional_change, None);
    assert_eq!(plan.decompose().within.pooled_contribution, 0.);
    let single = PairedAucBootstrap::new(
        &Labels::from_vec(vec![0, 1]),
        &Vector::from_vec(vec![-0., 0.]),
        &Vector::from_vec(vec![0., -0.]),
        &[usize::MAX, usize::MAX],
    )?;
    assert_eq!(single.decompose().between.conditional_change, None);
    assert_eq!(single.decompose().between.pooled_contribution, 0.);
    assert_eq!(single.decompose().total.double_credit_change, 0);
    Ok(())
}

#[test]
fn varied_ties_and_unbalanced_groups_match_direct_enumeration() -> Result<()> {
    let keys = [9, 70, 1_000_000, usize::MAX];
    for n in 2..=17 {
        for seed in 0..45 {
            let y: Vec<_> = (0..n)
                .map(|i| if i == 0 || (i + seed) % 3 == 0 { 2 } else { 7 })
                .collect();
            if !y.contains(&7) {
                continue;
            }
            let groups: Vec<_> = (0..n).map(|i| keys[(i * 7 + seed) % keys.len()]).collect();
            let first: Vec<_> = (0..n).map(|i| ((i * 5 + seed) % 7) as f64 - 3.).collect();
            let second: Vec<_> = (0..n)
                .map(|i| ((i * 3 + seed * 2) % 5) as f64 - 2.)
                .collect();
            check_case(&y, &first, &second, &groups)?;
            check_case(&y, &first, &first, &groups)?;
        }
    }
    Ok(())
}

#[test]
fn many_groups_need_no_pair_table() -> Result<()> {
    let n = 10_000;
    let y = Labels::from_shape_fn(n, |i| i % 2);
    let first = Vector::from_shape_fn(n, |i| y[i] as f64);
    let second = Vector::from_shape_fn(n, |i| 1. - y[i] as f64);
    let groups: Vec<_> = (0..n).map(|i| usize::MAX - i).collect();
    let plan = PairedAucBootstrap::new(&y, &first, &second, &groups)?;
    assert!(plan.prepare_draws().is_err());
    let report = plan.decompose();
    assert_eq!(report.within.pairs, 0);
    assert_eq!(report.between.pairs, 25_000_000);
    assert_eq!(report.total.conditional_change, Some(1.));
    assert_eq!(report.total.double_credit_change, 50_000_000);
    Ok(())
}
