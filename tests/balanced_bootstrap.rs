use sklearn_rust::{
    Labels,
    metrics::{PairedBalancedAccuracyBootstrap, balanced_accuracy_score},
};

fn fixture() -> (Labels, Labels, Labels, Vec<usize>) {
    let rows = [
        (7, 4, 6, 6, 2),
        (7, 17, 1, 0, 1),
        (23, 4, 3, 2, 0),
        (23, 17, 2, 2, 1),
        (91, 4, 3, 2, 1),
        (91, 91, 1, 0, 1),
        (105, 17, 1, 0, 1),
        (105, 91, 2, 1, 2),
    ];
    let (mut y, mut a, mut b, mut groups) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (group, class, n, a_hits, b_hits) in rows {
        let wrong = if class == 4 { 17 } else { 4 };
        for i in 0..n {
            y.push(class);
            a.push(if i < a_hits { class } else { wrong });
            b.push(if i < b_hits { class } else { wrong });
            groups.push(group);
        }
    }
    (y.into(), a.into(), b.into(), groups)
}

fn draws() -> impl Iterator<Item = [usize; 4]> {
    (0..256).map(|i| {
        let mut counts = [0; 4];
        for g in [i / 64, i / 16 % 4, i / 4 % 4, i % 4] {
            counts[g] += 1;
        }
        counts
    })
}

#[test]
fn all_256_draws_match_expanded_rows_and_exact_signs() {
    let (y, a, b, groups) = fixture();
    let plan = PairedBalancedAccuracyBootstrap::new(&y, &b, &a, &groups).unwrap();
    let reverse = PairedBalancedAccuracyBootstrap::new(&y, &a, &b, &groups).unwrap();
    let same = PairedBalancedAccuracyBootstrap::new(&y, &a, &a, &groups).unwrap();
    let reversed_rows = |v: &Labels| Labels::from_iter(v.iter().copied().rev());
    let permuted = PairedBalancedAccuracyBootstrap::new(
        &reversed_rows(&y),
        &reversed_rows(&b),
        &reversed_rows(&a),
        &groups.iter().copied().rev().collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(plan.groups(), [7, 23, 91, 105]);
    assert_eq!(plan.classes(), [4, 17, 91]);
    let report = plan.resample(draws()).unwrap();
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (256, 238, 18)
    );
    assert_eq!((report.wins, report.ties, report.losses), (194, 6, 38));
    assert!((report.observed - 1. / 9.).abs() < 1e-14);
    assert_eq!(report.is_degenerate(), Some(false));
    let equal = same.resample(draws()).unwrap();
    assert_eq!(
        (equal.wins, equal.ties, equal.losses, equal.undefined),
        (0, 238, 0, 18)
    );
    assert_eq!(report, permuted.resample(draws()).unwrap());
    let sampled = plan.sample(2_000, 42).unwrap();
    assert_eq!(sampled, plan.sample(2_000, 42).unwrap());
    assert_eq!(sampled, permuted.sample(2_000, 42).unwrap());
    assert_eq!(
        (sampled.attempted, sampled.valid, sampled.undefined),
        (2_000, 1_852, 148)
    );
    // Independent NumPy RandomState(42) draws and Python Fraction arithmetic.
    assert_eq!(
        (sampled.wins, sampled.ties, sampled.losses),
        (1_496, 41, 315)
    );
    assert!((sampled.quantile(0.).unwrap().unwrap() + 19. / 126.).abs() < 1e-14);
    assert!((sampled.quantile(0.5).unwrap().unwrap() - 1. / 9.).abs() < 1e-14);
    assert!((sampled.quantile(1.).unwrap().unwrap() - 23. / 45.).abs() < 1e-14);
    for counts in draws() {
        let mut actual = Vec::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for i in 0..y.len() {
            let index = plan.groups().binary_search(&groups[i]).unwrap();
            for _ in 0..counts[index] {
                actual.push(y[i]);
                first.push(b[i]);
                second.push(a[i]);
            }
        }
        let got = plan.difference(&counts).unwrap();
        assert_eq!(got, permuted.difference(&counts).unwrap());
        assert_eq!(got, reverse.difference(&counts).unwrap().map(|v| -v));
        let all_classes = [4, 17, 91].iter().all(|c| actual.contains(c));
        if all_classes {
            let mut support = [0i128; 3];
            let mut gap = [0i128; 3];
            for i in 0..actual.len() {
                let c = [4, 17, 91].binary_search(&actual[i]).unwrap();
                support[c] += 1;
                gap[c] += i128::from(first[i] == actual[i]) - i128::from(second[i] == actual[i]);
            }
            // The fixture is small enough to use an independent exact product.
            let numerator = gap[0] * support[1] * support[2]
                + gap[1] * support[0] * support[2]
                + gap[2] * support[0] * support[1];
            let value = got.unwrap();
            if numerator == 0 {
                assert_eq!(value, 0.);
            } else {
                assert_eq!(value.is_sign_positive(), numerator > 0);
            }
            let actual = Labels::from(actual);
            let reference = balanced_accuracy_score(&actual, &Labels::from(first)).unwrap()
                - balanced_accuracy_score(&actual, &Labels::from(second)).unwrap();
            assert!((value - reference).abs() < 1e-14);
        } else {
            assert_eq!(got, None);
        }
    }
}

#[test]
fn undefined_draws_and_invalid_arguments_are_not_replaced() {
    let (y, a, b, groups) = fixture();
    let plan = PairedBalancedAccuracyBootstrap::new(&y, &b, &a, &groups).unwrap();
    let report = plan.resample([[4, 0, 0, 0], [0, 4, 0, 0]]).unwrap();
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (2, 0, 2)
    );
    assert_eq!((report.wins, report.ties, report.losses), (0, 0, 0));
    assert_eq!(report.quantile(0.5).unwrap(), None);
    assert_eq!(report.is_degenerate(), None);
    assert!(report.quantile(f64::NAN).is_err());
    assert!(report.quantile(-0.01).is_err());
    assert!(report.quantile(1.01).is_err());
    assert!(plan.difference(&[4, 0]).is_err());
    assert!(plan.difference(&[4, 1, 0, 0]).is_err());
    assert!(plan.difference(&[usize::MAX, 1, 0, 0]).is_err());
    assert!(plan.resample([[1, 1, 1, 1], [4, 1, 0, 0]]).is_err());
    assert!(plan.resample(std::iter::empty::<[usize; 4]>()).is_err());
    assert!(plan.sample(0, 1).is_err());
    assert!(plan.sample(usize::MAX, 1).is_err());
    assert!(PairedBalancedAccuracyBootstrap::new(&Labels::from(vec![]), &a, &b, &groups).is_err());
    assert!(PairedBalancedAccuracyBootstrap::new(&y, &a, &b, &groups[..18]).is_err());
    assert!(PairedBalancedAccuracyBootstrap::new(&y, &a, &Labels::from(vec![4]), &groups).is_err());
}

#[test]
fn exact_cancellation_sparse_ids_and_single_group() {
    let y = Labels::from(vec![4, 4, 17, 17, 17, 91, 91, 91, 91, 91, 91]);
    // Per-class differences are 1/2, 1/3, and -5/6: an exact tie.
    let first = Labels::from(vec![4, 17, 17, 4, 4, 4, 4, 4, 4, 4, 4]);
    let second = Labels::from(vec![17, 17, 4, 4, 4, 91, 91, 91, 91, 91, 4]);
    let groups = vec![usize::MAX; y.len()];
    let plan = PairedBalancedAccuracyBootstrap::new(&y, &first, &second, &groups).unwrap();
    assert_eq!(plan.groups(), [usize::MAX]);
    assert_eq!(plan.difference(&[1]).unwrap(), Some(0.));
    let report = plan.sample(8, 19).unwrap();
    assert_eq!((report.wins, report.ties, report.losses), (0, 8, 0));
    assert_eq!(report.quantile(0.5).unwrap(), Some(0.));
    assert_eq!(report.is_degenerate(), Some(true));

    // Predictions outside the observed class set count as incorrect.
    let one = PairedBalancedAccuracyBootstrap::new(
        &Labels::from(vec![usize::MAX, usize::MAX]),
        &Labels::from(vec![usize::MAX, 0]),
        &Labels::from(vec![0, 0]),
        &[usize::MAX, 0],
    )
    .unwrap();
    assert_eq!(one.groups(), [0, usize::MAX]);
    assert_eq!(one.classes(), [usize::MAX]);
    assert_eq!(one.difference(&[1, 1]).unwrap(), Some(0.5));
    assert_eq!(one.difference(&[2, 0]).unwrap(), Some(0.));
    assert_eq!(one.difference(&[0, 2]).unwrap(), Some(1.));

    let absent_prediction = PairedBalancedAccuracyBootstrap::new(
        &Labels::from(vec![4, 17]),
        &Labels::from(vec![4, 4]),
        &Labels::from(vec![17, 4]),
        &[4, usize::MAX],
    )
    .unwrap();
    assert_eq!(absent_prediction.difference(&[1, 1]).unwrap(), Some(0.5));
    assert_eq!(absent_prediction.difference(&[2, 0]).unwrap(), None);
    assert_eq!(absent_prediction.difference(&[0, 2]).unwrap(), None);
}

#[test]
fn mathematically_extreme_differences_remain_in_bounds() {
    let supports = [
        46, 122, 83, 108, 64, 65, 80, 26, 40, 20, 46, 68, 37, 66, 85, 10, 104, 116, 110, 65, 117,
        90, 70, 29, 45, 32, 117, 2, 38, 44, 29, 35, 5, 55, 33, 49, 39, 107, 91, 115, 54, 23, 85,
        51, 15, 22, 120,
    ];
    let y = Labels::from_iter(
        supports
            .iter()
            .enumerate()
            .flat_map(|(class, &n)| std::iter::repeat_n(class, n)),
    );
    let wrong = Labels::from_elem(y.len(), usize::MAX);
    let groups = vec![7; y.len()];
    let positive = PairedBalancedAccuracyBootstrap::new(&y, &y, &wrong, &groups).unwrap();
    let negative = PairedBalancedAccuracyBootstrap::new(&y, &wrong, &y, &groups).unwrap();
    assert_eq!(positive.difference(&[1]).unwrap(), Some(1.));
    assert_eq!(negative.difference(&[1]).unwrap(), Some(-1.));
}

#[test]
fn unbalanced_random_cases_match_independent_expanded_integer_oracle() {
    fn next(state: &mut u64) -> usize {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (*state >> 32) as usize
    }
    let keys = [0, 4, 17, usize::MAX];
    let classes = [0, 4, 17, 123_456_789, usize::MAX];
    for seed in 0..32 {
        let mut rng = seed + 797;
        let n = 20 + next(&mut rng) % 61;
        let mut truth = Vec::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mut groups = Vec::new();
        for i in 0..n {
            let label = classes[if i < classes.len() {
                i
            } else {
                next(&mut rng) % classes.len()
            }];
            let group = keys[if i < keys.len() {
                i
            } else {
                next(&mut rng) % keys.len()
            }];
            truth.push(label);
            groups.push(group);
            first.push(if next(&mut rng).is_multiple_of(4) {
                label
            } else {
                classes[next(&mut rng) % classes.len()]
            });
            second.push(if next(&mut rng).is_multiple_of(3) {
                label
            } else {
                classes[next(&mut rng) % classes.len()]
            });
        }
        let plan = PairedBalancedAccuracyBootstrap::new(
            &Labels::from(truth.clone()),
            &Labels::from(first.clone()),
            &Labels::from(second.clone()),
            &groups,
        )
        .unwrap();
        assert_eq!(plan.groups(), keys);
        assert_eq!(plan.classes(), classes);
        for _ in 0..96 {
            let mut draw = [0; 4];
            for _ in 0..4 {
                draw[next(&mut rng) % 4] += 1;
            }
            let (mut support, mut gap) = ([0i128; 5], [0i128; 5]);
            for i in 0..n {
                let c = classes.binary_search(&truth[i]).unwrap();
                let g = keys.binary_search(&groups[i]).unwrap();
                for _ in 0..draw[g] {
                    support[c] += 1;
                    gap[c] += i128::from(first[i] == truth[i]) - i128::from(second[i] == truth[i]);
                }
            }
            let got = plan.difference(&draw).unwrap();
            if support.contains(&0) {
                assert_eq!(got, None);
                continue;
            }
            // Independent product arithmetic is safe at these fixture sizes.
            let denom: i128 = support.iter().product();
            let numerator: i128 = (0..5).map(|c| gap[c] * (denom / support[c])).sum();
            let reference = numerator as f64 / denom as f64 / 5.;
            let got = got.unwrap();
            assert!((got - reference).abs() < 1e-14);
            if numerator == 0 {
                assert_eq!(got, 0.);
            } else {
                assert_eq!(got.is_sign_positive(), numerator > 0);
            }
        }
    }
}

#[test]
fn interpolated_quantiles_use_only_valid_draws() {
    let truth = Labels::from(vec![0, 1, 0, 1, 0]);
    let first = truth.clone();
    let second = Labels::from(vec![0, 1, 1, 0, 1]);
    let plan =
        PairedBalancedAccuracyBootstrap::new(&truth, &first, &second, &[0, 0, 4, 4, 7]).unwrap();
    let report = plan.resample([[3, 0, 0], [0, 3, 0], [0, 0, 3]]).unwrap();
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (3, 2, 1)
    );
    assert_eq!((report.wins, report.ties, report.losses), (1, 1, 0));
    assert_eq!(report.quantile(0.25).unwrap(), Some(0.25));
    assert_eq!(report.quantile(0.75).unwrap(), Some(0.75));
}
