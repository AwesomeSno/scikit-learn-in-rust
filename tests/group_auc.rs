use sklearn_rust::{
    Labels, Result, Vector, array,
    metrics::{
        leave_one_group_out_roc_auc, roc_auc_score_with_sample_weight, within_group_roc_auc,
    },
};

#[test]
fn groups_and_pairs_use_different_denominators() -> Result<()> {
    let y = array![5, 2, 2, 5, 2, 2, 5, 2, 5];
    let scores = array![0.1, -0., 0.25, 0., -0.5, 0.3, 0.6, -0.25, 0.5];
    let groups = [7, 19, 52, 19, 19, 7, 19, 19, 19];
    let a = within_group_roc_auc(&y, &scores, &groups)?;
    assert_eq!(
        (a.evaluated_groups, a.single_class_groups, a.pairs),
        (2, 1, 10)
    );
    assert_eq!(a.groups[1].auc, Some(17. / 18.));
    assert_eq!(a.groups[2].auc, None);
    assert_eq!(a.macro_auc, Some(17. / 36.));
    assert_eq!(a.pair_weighted_auc, Some(17. / 20.));
    // Dense and sparse keys use different allocation and sorting paths.
    // Include an unused ID and a nonzero lower bound near the integer limit.
    let compact = groups.map(|g| {
        usize::MAX
            - match g {
                7 => 3,
                19 => 1,
                _ => 0,
            }
    });
    let mut dense = within_group_roc_auc(&y, &scores, &compact)?;
    for (g, id) in dense.groups.iter_mut().zip([7, 19, 52]) {
        g.group = id;
    }
    assert_eq!(dense, a);
    // Direct enumeration gives an independent reference, including ties.
    for group in &a.groups {
        let mut pairs = 0u128;
        let mut wins = 0.;
        for i in 0..y.len() {
            for j in 0..y.len() {
                if groups[i] == group.group && groups[j] == group.group && y[i] > y[j] {
                    pairs += 1;
                    wins += if scores[i] == scores[j] {
                        0.5
                    } else {
                        f64::from(scores[i] > scores[j])
                    };
                }
            }
        }
        assert_eq!(group.pairs, pairs);
        if pairs != 0 {
            assert_eq!(group.auc, Some(wins / pairs as f64));
        }
    }
    let shifted = Vector::from_iter((0..9).rev().map(|i| scores[i] + groups[i] as f64));
    let reversed = Labels::from_iter(y.iter().copied().rev());
    let mut keys = groups;
    keys.reverse();
    assert_eq!(within_group_roc_auc(&reversed, &shifted, &keys)?, a);
    Ok(())
}

#[test]
fn omitting_both_endpoints_of_a_pair_counts_it_once() -> Result<()> {
    let y = array![2, 5, 2, 5, 2, 5, 2, 5];
    let a = array![3., 3., 3., 2., 7., 1., 2., 7.];
    let b = array![8., 6., 3., 5., 7., 3., 7., 4.];
    let report = leave_one_group_out_roc_auc(&y, &a, &b, &[7, 7, 9, 9, 16, 16, 21, 21])?;
    assert_eq!(report.full.difference, 0.15625);
    let order = [3, 1, 7, 4, 6, 5, 2, 0];
    let permute = |v: &Vector| Vector::from_iter(order.map(|i| v[i]));
    let shuffled = leave_one_group_out_roc_auc(
        &Labels::from_iter(order.map(|i| y[i])),
        &permute(&a),
        &permute(&b),
        &[9, 7, 21, 16, 21, 16, 9, 7],
    )?;
    assert_eq!(shuffled, report);
    for (omitted, gap) in report.omissions.iter().zip([1., 8., 5., -3.]) {
        assert_eq!((omitted.rows, omitted.remaining_pairs), (2, 9));
        assert!((omitted.remaining.unwrap().difference - gap / 18.).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn omissions_match_zero_weight_refits_across_imbalanced_tied_groups() -> Result<()> {
    for n in 2..65 {
        let y = Labels::from_shape_fn(n, |i| if (i * 7) % 11 < 3 { 123 } else { 2 });
        let groups: Vec<_> = (0..n)
            .map(|i| if i < n / 2 { 0 } else { 101 * (i % 7 + 1) })
            .collect();
        let a = Vector::from_shape_fn(n, |i| if i % 2 == 0 { -0. } else { (i % 3) as f64 });
        let b = Vector::from_shape_fn(n, |i| (i * 11 % 5) as f64);
        let r = leave_one_group_out_roc_auc(&y, &a, &b, &groups)?;
        for omission in r.omissions {
            let weights = Vector::from_iter(groups.iter().map(|&g| f64::from(g != omission.group)));
            let score = |s| roc_auc_score_with_sample_weight(&y, s, &weights);
            if let Some(gap) = omission.remaining {
                assert!((gap.first - score(&a)?).abs() < 1e-14);
                assert!((gap.second - score(&b)?).abs() < 1e-14);
            } else {
                assert_eq!(omission.remaining_pairs, 0);
                assert!(score(&a).is_err());
            }
        }
    }
    Ok(())
}

#[test]
fn single_class_groups_remain_visible_and_validated() -> Result<()> {
    let y = array![4, 8];
    let s = array![0., -0.];
    let invalid = array![f64::NAN, 1.];
    let r = within_group_roc_auc(&y, &s, &[1, 2])?;
    assert_eq!((r.macro_auc, r.pair_weighted_auc), (None, None));
    assert_eq!(within_group_roc_auc(&y, &s, &[7, 7])?.macro_auc, Some(0.5));
    let r = leave_one_group_out_roc_auc(&y, &s, &s, &[1, 1])?;
    assert!(r.omissions[0].remaining.is_none());
    assert!(within_group_roc_auc(&y, &invalid, &[1, 2]).is_err());
    assert!(within_group_roc_auc(&y, &s, &[1]).is_err());
    assert!(leave_one_group_out_roc_auc(&y, &s, &invalid, &[1, 2]).is_err());
    assert!(leave_one_group_out_roc_auc(&y, &s, &s, &[]).is_err());
    assert!(leave_one_group_out_roc_auc(&array![1, 1], &s, &s, &[1, 2]).is_err());
    Ok(())
}
