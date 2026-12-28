use sklearn_rust::{
    Labels, Vector, array,
    metrics::{PairedAucBootstrap, roc_auc_score_with_sample_weight},
};

fn draws() -> impl Iterator<Item = [usize; 3]> {
    (0..27).map(|i| {
        let mut m = [0; 3];
        for g in [i / 9, i / 3 % 3, i % 3] {
            m[g] += 1;
        }
        m
    })
}

#[test]
fn all_ordered_draws_and_weighted_reference() {
    for (y, a, b, ids, expected) in [
        (
            array![1, 0, 1, 0, 1, 0],
            array![1., 1., 2., 1., 3., 0.],
            array![4., 1., 0., 2., 0., 2.],
            vec![0, 0, 1, 1, 2, 2],
            [23, 3, 1, 0],
        ),
        (
            array![9, 5, 5, 9],
            array![0., -0., 1., 3.],
            array![-0., 1., 1., 2.],
            vec![0, 1, 1, 2],
            [12, 6, 0, 9],
        ),
    ] {
        let groups: Vec<_> = ids.iter().map(|&i| [3, 901, usize::MAX][i]).collect();
        let plan = PairedAucBootstrap::new(&y, &a, &b, &groups).unwrap();
        let table = plan.prepare_draws().unwrap();
        let reverse = PairedAucBootstrap::new(&y, &b, &a, &groups).unwrap();
        let shuffle = PairedAucBootstrap::new(
            &Labels::from_iter(y.iter().copied().rev()),
            &Vector::from_iter(a.iter().copied().rev()),
            &Vector::from_iter(b.iter().copied().rev()),
            &groups.iter().copied().rev().collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(plan.groups(), [3, 901, usize::MAX]);
        assert_eq!(table.groups(), plan.groups());
        let report = plan.resample(draws()).unwrap();
        assert_eq!(table.resample(draws()).unwrap(), report);
        assert_eq!(report.attempted, 27);
        assert_eq!(
            [report.wins, report.ties, report.losses, report.undefined],
            expected
        );
        assert_eq!(report.is_degenerate(), Some(false));
        if y.len() == 6 {
            assert_eq!(report.observed, 5. / 9.);
            assert_eq!(report.quantile(0.).unwrap(), Some(-0.5));
            assert_eq!(
                plan.resample([[3, 0, 0], [1, 1, 1]])
                    .unwrap()
                    .quantile(0.5)
                    .unwrap(),
                Some(-0.5 + 0.5 * (5. / 9. + 0.5))
            );
        }
        for m in draws() {
            let w = Vector::from_iter(ids.iter().map(|&g| m[g] as f64));
            let gap = plan.difference(&m).unwrap();
            assert_eq!(
                gap.map(f64::to_bits),
                table.difference(&m).unwrap().map(f64::to_bits)
            );
            assert_eq!(gap, shuffle.difference(&m).unwrap());
            assert_eq!(gap, reverse.difference(&m).unwrap().map(|v| -v));
            let weighted = |s| roc_auc_score_with_sample_weight(&y, s, &w);
            match gap {
                Some(d) => {
                    assert!((d - (weighted(&a).unwrap() - weighted(&b).unwrap())).abs() < 1e-14)
                }
                None => assert!(weighted(&a).is_err() && weighted(&b).is_err()),
            }
        }
        let sampled = plan.sample(2000, 42).unwrap();
        assert_eq!(sampled, table.sample(2000, 42).unwrap());
        assert_eq!(sampled, shuffle.sample(2000, 42).unwrap());
        // Independent reference: expand RandomState(42).randint(3, size=(2000, 3))
        // into rows and compare every positive-negative pair in each draw.
        let (signs, median) = if y.len() == 6 {
            ([1688, 240, 72, 0], 5. / 9.)
        } else {
            ([866, 431, 0, 703], 0.125)
        };
        assert_eq!(
            [
                sampled.wins,
                sampled.ties,
                sampled.losses,
                sampled.undefined
            ],
            signs
        );
        assert_eq!(sampled.quantile(0.5).unwrap(), Some(median));
        let identical = PairedAucBootstrap::new(&y, &a, &a, &groups)
            .unwrap()
            .resample(draws())
            .unwrap();
        assert_eq!(identical.ties, report.valid);
        assert_eq!(identical.undefined, report.undefined);
    }
}

#[test]
fn empty_support_one_group_and_malformed_inputs() {
    let y = array![0, 1];
    let a = array![0., 1.];
    let b = array![1., 0.];
    let plan = PairedAucBootstrap::new(&y, &a, &b, &[0, 4]).unwrap();
    let table = plan.prepare_draws().unwrap();
    let report = plan.resample([[2, 0], [0, 2]]).unwrap();
    assert_eq!(report, table.resample([[2, 0], [0, 2]]).unwrap());
    assert_eq!((report.valid, report.undefined), (0, 2));
    assert_eq!(report.quantile(0.5).unwrap(), None);
    assert_eq!(report.is_degenerate(), None);
    assert!(report.quantile(f64::NAN).is_err());
    assert!(report.quantile(1.1).is_err());
    assert!(plan.sample(0, 1).is_err());
    assert!(plan.sample(usize::MAX, 1).is_err());
    assert!(plan.resample([[1, 0]]).is_err());
    assert!(plan.resample([[usize::MAX, 3]]).is_err());
    assert!(plan.difference(&[2]).is_err());
    assert_eq!(plan.sample(0, 1), table.sample(0, 1));
    assert_eq!(plan.sample(usize::MAX, 1), table.sample(usize::MAX, 1));
    for bad in [&[1, 0][..], &[usize::MAX, 3], &[2], &[]] {
        let err = table.difference(bad).unwrap_err();
        assert_eq!(plan.difference(bad).unwrap_err(), err);
        assert_eq!(table.resample([[1, 1].as_slice(), bad]).unwrap_err(), err);
    }
    let single = PairedAucBootstrap::new(&y, &a, &b, &[8, 8])
        .unwrap()
        .sample(16, 3)
        .unwrap();
    assert_eq!((single.wins, single.is_degenerate()), (16, Some(true)));
    assert_eq!(single.quantile(1.).unwrap(), Some(1.));
    for bad in [array![1.], array![0., f64::NAN], array![f64::INFINITY, 1.]] {
        assert!(PairedAucBootstrap::new(&y, &a, &bad, &[0, 1]).is_err());
    }
    assert!(PairedAucBootstrap::new(&y, &a, &b, &[0]).is_err());
    assert!(PairedAucBootstrap::new(&array![1, 1], &a, &b, &[0, 1]).is_err());
    let s = array![1., 0., 2.];
    assert!(PairedAucBootstrap::new(&array![0, 1, 2], &s, &s, &[1, 2, 3]).is_err());
}

#[test]
fn prepared_draws_match_direct_weighted_pairs_for_ties_and_unique_scores() {
    let groups = [3, 3, 3, 3, 71, 71, 71, 901, 901, 901, 901, 901, usize::MAX];
    let positions = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3];
    let y = array![2, 2, 2, 2, 2, 7, 2, 7, 7, 7, 2, 7, 7];
    let score = |s: &Vector, i, j| i128::from(s[i] > s[j]) * 2 + i128::from(s[i] == s[j]);
    for width in [1, 2, 5, 11, 13] {
        for shift in 0..13 {
            let a = Vector::from_shape_fn(13, |i| ((i * 9 + shift) % 13 % width) as f64);
            let b = Vector::from_shape_fn(13, |i| -(((i * 5 + shift) % 13 % width) as f64));
            let plan = PairedAucBootstrap::new(&y, &a, &b, &groups).unwrap();
            let table = plan.prepare_draws().unwrap();
            for draw in 0..256 {
                let mut counts = [0; 4];
                for bit in (0..8).step_by(2) {
                    counts[(draw >> bit) & 3] += 1;
                }
                let mut numerator = 0i128;
                let mut weight = 0i128;
                for i in 0..y.len() {
                    for j in 0..y.len() {
                        if y[i] > y[j] {
                            let pairs = counts[positions[i]] as i128 * counts[positions[j]] as i128;
                            weight += pairs;
                            numerator += pairs * (score(&a, i, j) - score(&b, i, j));
                        }
                    }
                }
                let expected =
                    (weight > 0).then(|| (numerator as f64 / (2 * weight) as f64).to_bits());
                assert_eq!(
                    table.difference(&counts).unwrap().map(f64::to_bits),
                    expected
                );
                assert_eq!(
                    plan.difference(&counts).unwrap().map(f64::to_bits),
                    expected
                );
            }
            assert_eq!(
                table.sample(50, shift as u32).unwrap(),
                plan.sample(50, shift as u32).unwrap()
            );
        }
    }
}

#[test]
fn prepared_draws_bound_groups_and_work_and_leave_the_scan_available() {
    for (rows, groups) in [(129, 129), (125_001, 128)] {
        let y = Labels::from_shape_fn(rows, |i| i % 2);
        let first = Vector::from_shape_fn(rows, |i| y[i] as f64);
        let second = Vector::from_shape_fn(rows, |i| (1 - y[i]) as f64);
        let ids: Vec<_> = (0..rows).map(|i| i % groups).collect();
        let plan = PairedAucBootstrap::new(&y, &first, &second, &ids).unwrap();
        assert!(plan.prepare_draws().is_err());
        assert_eq!(plan.difference(&vec![1; groups]).unwrap(), Some(1.));
    }
}
