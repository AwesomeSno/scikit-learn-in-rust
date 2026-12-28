use sklearn_rust::{
    Labels, Vector,
    metrics::{
        PairedAveragePrecisionBootstrap, average_precision_score,
        average_precision_score_with_sample_weight,
    },
};

fn fixture() -> (Labels, Vector, Vector, Vec<usize>) {
    let y = [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0];
    let a = [
        0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.30, 0.20, 0.10, 0.95, 0.85, 0.65,
    ];
    let b = [
        0.90, 0.30, 0.10, 0.80, 0.80, 0.20, 0.70, 0.10, 0.10, 0.50, 0.40, 0.25,
    ];
    let groups = [7, 23, 91, usize::MAX]
        .into_iter()
        .flat_map(|g| [g; 3])
        .collect();
    (
        y.to_vec().into(),
        a.to_vec().into(),
        b.to_vec().into(),
        groups,
    )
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
fn all_draws_match_exact_fixture_copies_weights_and_reversed_models() {
    let (y, a, b, groups) = fixture();
    let plan = PairedAveragePrecisionBootstrap::new(&y, &b, &a, &groups).unwrap();
    let reverse = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups).unwrap();
    let equal = PairedAveragePrecisionBootstrap::new(&y, &a, &a, &groups).unwrap();
    let reverse_y = Labels::from_iter(y.iter().copied().rev());
    let reverse_a = Vector::from_iter(a.iter().copied().rev());
    let reverse_b = Vector::from_iter(b.iter().copied().rev());
    let reverse_groups: Vec<_> = groups.iter().copied().rev().collect();
    let permuted =
        PairedAveragePrecisionBootstrap::new(&reverse_y, &reverse_b, &reverse_a, &reverse_groups)
            .unwrap();
    assert_eq!(plan.groups(), [7, 23, 91, usize::MAX]);
    let report = plan.resample(draws()).unwrap();
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (256, 255, 1)
    );
    assert_eq!((report.wins, report.ties, report.losses), (230, 6, 19));
    assert!((report.observed.unwrap() - (29. / 36. - 38. / 105.)).abs() < 1e-14);
    assert_eq!(report.is_degenerate(), Some(false));
    assert!((report.quantile(0.).unwrap().unwrap() + 0.5).abs() < 1e-14);
    assert!((report.quantile(0.5).unwrap().unwrap() - 1. / 3.).abs() < 1e-14);
    assert!((report.quantile(1.).unwrap().unwrap() - 0.9).abs() < 1e-14);
    assert_eq!(report, permuted.resample(draws()).unwrap());
    let same = equal.resample(draws()).unwrap();
    assert_eq!(
        (same.wins, same.ties, same.losses, same.undefined),
        (0, 255, 0, 1)
    );
    let sampled = plan.sample(200, 42).unwrap();
    assert_eq!(sampled, plan.sample(200, 42).unwrap());
    // NumPy RandomState(42) draws, evaluated with Python Fraction.
    assert_eq!(
        (
            sampled.wins,
            sampled.ties,
            sampled.losses,
            sampled.undefined
        ),
        (177, 3, 19, 1)
    );

    for counts in draws() {
        let mut expanded_y = Vec::new();
        let mut expanded_a = Vec::new();
        let mut expanded_b = Vec::new();
        let mut weights = Vec::new();
        for i in 0..y.len() {
            let m = counts[plan.groups().binary_search(&groups[i]).unwrap()];
            weights.push(m as f64);
            for _ in 0..m {
                expanded_y.push(y[i]);
                expanded_a.push(a[i]);
                expanded_b.push(b[i]);
            }
        }
        let got = plan.difference(&counts).unwrap();
        assert_eq!(got, permuted.difference(&counts).unwrap());
        assert_eq!(got, reverse.difference(&counts).unwrap().map(|x| -x));
        if !expanded_y.contains(&1) {
            assert_eq!(got, None);
            assert_eq!(plan.resample([counts]).unwrap().undefined, 1);
            continue;
        }
        let expanded_y = Labels::from(expanded_y);
        let expanded_a = Vector::from(expanded_a);
        let expanded_b = Vector::from(expanded_b);
        let first_rows = expanded_b
            .iter()
            .zip(&expanded_y)
            .map(|(&score, &label)| (score, label))
            .collect();
        let second_rows = expanded_a
            .iter()
            .zip(&expanded_y)
            .map(|(&score, &label)| (score, label))
            .collect();
        let (first_num, first_den) = exact_ap(first_rows).unwrap();
        let (second_num, second_den) = exact_ap(second_rows).unwrap();
        let exact_sign = first_num * second_den - second_num * first_den;
        let single = plan.resample([counts]).unwrap();
        assert_eq!(
            (single.wins, single.ties, single.losses),
            (
                usize::from(exact_sign > 0),
                usize::from(exact_sign == 0),
                usize::from(exact_sign < 0)
            )
        );
        let weighted_a =
            average_precision_score_with_sample_weight(&y, &a, &Vector::from(weights.clone()))
                .unwrap();
        let weighted_b =
            average_precision_score_with_sample_weight(&y, &b, &Vector::from(weights)).unwrap();
        let expanded = average_precision_score(&expanded_y, &expanded_b).unwrap()
            - average_precision_score(&expanded_y, &expanded_a).unwrap();
        assert!((got.unwrap() - expanded).abs() < 1e-12);
        assert!((got.unwrap() - (weighted_b - weighted_a)).abs() < 1e-12);
    }
}

fn ranking_with_positive_ranks(n: usize, first: usize, second: usize) -> Vector {
    let mut scores = vec![0.; n];
    scores[0] = (n + 1 - first) as f64;
    scores[1] = (n + 1 - second) as f64;
    let mut row = 2;
    for rank in 1..=n {
        if rank != first && rank != second {
            scores[row] = (n + 1 - rank) as f64;
            row += 1;
        }
    }
    scores.into()
}

#[test]
fn mathematically_equal_rankings_are_not_false_wins() {
    // 20*21 == 2*14*15, so these APs are exactly equal. Subtracting the
    // separately rounded f64 formulas gives a spurious nonzero difference.
    let (r, s, n) = (14, 20, 21);
    let mut y = vec![0; n];
    y[0] = 1;
    y[1] = 1;
    let first = ranking_with_positive_ranks(n, r, s + 1);
    let second = ranking_with_positive_ranks(n, r + 1, s);
    let naive =
        (1. / r as f64 + 2. / (s + 1) as f64) / 2. - (1. / (r + 1) as f64 + 2. / s as f64) / 2.;
    assert_ne!(naive, 0.);
    let plan =
        PairedAveragePrecisionBootstrap::new(&y.into(), &first, &second, &vec![9; n]).unwrap();
    assert_eq!(plan.difference(&[1]).unwrap(), Some(0.));
    let report = plan.sample(4, 7).unwrap();
    assert_eq!((report.wins, report.ties, report.losses), (0, 4, 0));
}

#[test]
fn a_nonzero_exact_difference_can_round_away_in_separate_scores() {
    // 527953*527954 - 2*373319*373320 == 2. The exact first-minus-second
    // AP is positive although both separately rounded formulas agree.
    let (r, s, n) = (373_319, 527_953, 527_954);
    let mut y = vec![0; n];
    y[0] = 1;
    y[1] = 1;
    let first = ranking_with_positive_ranks(n, r, s + 1);
    let second = ranking_with_positive_ranks(n, r + 1, s);
    let naive =
        (1. / r as f64 + 2. / (s + 1) as f64) / 2. - (1. / (r + 1) as f64 + 2. / s as f64) / 2.;
    assert_eq!(naive, 0.);
    let plan =
        PairedAveragePrecisionBootstrap::new(&y.into(), &first, &second, &vec![9; n]).unwrap();
    let expected = 1. / (r as f64 * (r + 1) as f64 * s as f64 * (s + 1) as f64);
    let got = plan.difference(&[1]).unwrap().unwrap();
    assert!(
        got > 0. && (got / expected - 1.).abs() < 1e-12,
        "{got} != {expected}"
    );
    let report = plan.sample(1, 7).unwrap();
    assert_eq!((report.wins, report.ties, report.losses), (1, 0, 0));
}

#[test]
fn invalid_inputs_counts_and_undefined_draws_are_explicit() {
    let (y, a, b, groups) = fixture();
    assert!(PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups[..11]).is_err());
    assert!(
        PairedAveragePrecisionBootstrap::new(&y, &a, &Vector::from(vec![0.; 11]), &groups).is_err()
    );
    assert!(
        PairedAveragePrecisionBootstrap::new(
            &Labels::from(vec![]),
            &Vector::from(vec![]),
            &Vector::from(vec![]),
            &[]
        )
        .is_err()
    );
    assert!(
        PairedAveragePrecisionBootstrap::new(
            &Labels::from(vec![2]),
            &Vector::from(vec![1.]),
            &Vector::from(vec![1.]),
            &[9]
        )
        .is_err()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            PairedAveragePrecisionBootstrap::new(
                &Labels::from(vec![1]),
                &Vector::from(vec![bad]),
                &Vector::from(vec![1.]),
                &[9]
            )
            .is_err()
        );
        assert!(
            PairedAveragePrecisionBootstrap::new(
                &Labels::from(vec![1]),
                &Vector::from(vec![1.]),
                &Vector::from(vec![bad]),
                &[9]
            )
            .is_err()
        );
    }
    let plan = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups).unwrap();
    for bad in [
        &[][..],
        &[0, 0, 0, 0],
        &[1, 1, 1, 2],
        &[usize::MAX, 1, 0, 0],
    ] {
        assert!(plan.difference(bad).is_err());
    }
    assert!(plan.sample(usize::MAX, 7).is_err());
    let no_draws = plan.sample(0, 7).unwrap();
    assert_eq!(
        (no_draws.attempted, no_draws.valid, no_draws.undefined),
        (0, 0, 0)
    );
    assert!(no_draws.observed.is_some());
    assert_eq!(no_draws.quantile(0.5).unwrap(), None);
    assert!(no_draws.quantile(-0.1).is_err() && no_draws.quantile(1.1).is_err());
    assert!(plan.resample([[1, 1, 1, 1], [0, 0, 0, 0]]).is_err());
    let negatives = Labels::from(vec![0, 0]);
    let first = Vector::from(vec![-0., 0.]);
    let second = Vector::from(vec![1., 2.]);
    let no_support =
        PairedAveragePrecisionBootstrap::new(&negatives, &first, &second, &[3, 3]).unwrap();
    assert_eq!(no_support.difference(&[1]).unwrap(), None);
    let report = no_support.sample(3, 1).unwrap();
    assert_eq!(report.observed, None);
    assert_eq!(
        (report.attempted, report.valid, report.undefined),
        (3, 0, 3)
    );
    assert_eq!(report.quantile(0.5).unwrap(), None);
    assert_eq!(report.is_degenerate(), None);
    assert!(report.quantile(f64::NAN).is_err());

    let positives = Labels::from(vec![1, 1]);
    let all_positive =
        PairedAveragePrecisionBootstrap::new(&positives, &first, &second, &[3, 3]).unwrap();
    assert_eq!(all_positive.difference(&[1]).unwrap(), Some(0.));
}

#[test]
fn signed_zero_ties_zero_weight_thresholds_and_group_relabeling() {
    let y = Labels::from(vec![0, 1]);
    let tied = Vector::from(vec![-0., 0.]);
    let separated = Vector::from(vec![0., 1.]);
    let same_group = PairedAveragePrecisionBootstrap::new(&y, &tied, &separated, &[9, 9]).unwrap();
    assert_eq!(same_group.difference(&[1]).unwrap(), Some(-0.5));

    let high_negative = Vector::from(vec![10., 0.]);
    let split =
        PairedAveragePrecisionBootstrap::new(&y, &high_negative, &separated, &[7, 23]).unwrap();
    assert_eq!(split.difference(&[0, 2]).unwrap(), Some(0.));

    let (y, a, b, groups) = fixture();
    let plan = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups).unwrap();
    let transformed_a = a.mapv(|x| x * 2. + 3.);
    let transformed_b = b.mapv(|x| x * 2. + 3.);
    let transformed =
        PairedAveragePrecisionBootstrap::new(&y, &transformed_a, &transformed_b, &groups).unwrap();
    let relabeled: Vec<_> = groups
        .iter()
        .map(|&group| match group {
            7 => 400,
            23 => 300,
            91 => 200,
            _ => 100,
        })
        .collect();
    let relabeled = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &relabeled).unwrap();
    for counts in draws() {
        assert_eq!(
            plan.difference(&counts).unwrap(),
            transformed.difference(&counts).unwrap()
        );
        let reversed = [counts[3], counts[2], counts[1], counts[0]];
        assert_eq!(
            plan.difference(&counts).unwrap(),
            relabeled.difference(&reversed).unwrap()
        );
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn exact_ap(mut rows: Vec<(f64, usize)>) -> Option<(i128, i128)> {
    rows.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut hits, mut seen, mut numerator, mut denominator) = (0i128, 0i128, 0i128, 1i128);
    for block in rows.chunk_by(|a, b| a.0 == b.0) {
        let added = block.iter().map(|row| row.1 as i128).sum::<i128>();
        seen += block.len() as i128;
        hits += added;
        if added != 0 {
            numerator = numerator * seen + added * hits * denominator;
            denominator *= seen;
            let common = gcd(numerator, denominator);
            numerator /= common;
            denominator /= common;
        }
    }
    (hits != 0).then_some((numerator, denominator * hits))
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn generated_draws_match_independent_small_rational_scores() {
    let mut state = 802;
    let choices = [-0., 0., 1., 2., 3.];
    for trial in 0..1_024 {
        let n = 2 + next_random(&mut state) as usize % 6;
        let mut y = Vec::with_capacity(n);
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n);
        for _ in 0..n {
            y.push(next_random(&mut state) as usize % 2);
            a.push(choices[next_random(&mut state) as usize % choices.len()]);
            b.push(choices[next_random(&mut state) as usize % choices.len()]);
            groups.push([0, 17, usize::MAX][next_random(&mut state) as usize % 3]);
        }
        let plan = PairedAveragePrecisionBootstrap::new(
            &Labels::from(y.clone()),
            &Vector::from(a.clone()),
            &Vector::from(b.clone()),
            &groups,
        )
        .unwrap();
        for _ in 0..3 {
            let mut counts = vec![0; plan.groups().len()];
            for _ in 0..plan.groups().len() {
                let index = next_random(&mut state) as usize % counts.len();
                counts[index] += 1;
            }
            let mut first = Vec::new();
            let mut second = Vec::new();
            for i in 0..n {
                let count = counts[plan.groups().binary_search(&groups[i]).unwrap()];
                for _ in 0..count {
                    first.push((a[i], y[i]));
                    second.push((b[i], y[i]));
                }
            }
            let actual = plan.difference(&counts).unwrap();
            match (exact_ap(first), exact_ap(second)) {
                (None, None) => assert_eq!(actual, None),
                (Some((an, ad)), Some((bn, bd))) => {
                    let numerator = an * bd - bn * ad;
                    let reference = numerator as f64 / (ad * bd) as f64;
                    let actual = actual.unwrap();
                    assert!((actual - reference).abs() < 1e-13, "trial {trial}");
                    assert_eq!(
                        actual.total_cmp(&0.).is_gt(),
                        numerator > 0,
                        "positive sign at trial {trial}"
                    );
                    assert_eq!(
                        actual.total_cmp(&0.).is_lt(),
                        numerator < 0,
                        "negative sign at trial {trial}"
                    );
                }
                _ => panic!("the two rankings have the same labels"),
            }
        }
    }
}
