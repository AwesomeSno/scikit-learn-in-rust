use sklearn_rust::survival::{
    Concordance, RiskDirection, harrell_concordance, within_stratum_concordance,
};

const TIME: [f64; 8] = [1., 1., 1., 3., 4., 2., 3., 4.];
const EVENT: [bool; 8] = [true, false, true, true, false, true, false, true];
const RISK: [f64; 8] = [5., 5., 4., 3., 1., 1., 3., 2.];
const GROUP: [usize; 8] = [3, 3, 3, 3, 3, usize::MAX, usize::MAX, usize::MAX];

fn pairs(time: &[f64], event: &[bool], risk: &[f64], direction: RiskDirection) -> [u128; 4] {
    let mut counts = [0; 4];
    for i in 0..time.len() {
        for j in 0..time.len() {
            if i == j || !event[i] || !(time[i] < time[j] || time[i] == time[j] && !event[j]) {
                continue;
            }
            counts[0] += 1;
            if risk[i] == risk[j] {
                counts[3] += 1;
            } else if (risk[i] > risk[j]) == (direction == RiskDirection::HigherIsEarlier) {
                counts[1] += 1;
            } else {
                counts[2] += 1;
            }
        }
    }
    counts
}

fn assert_counts(actual: &Concordance, expected: [u128; 4]) {
    assert_eq!(
        [
            actual.comparable,
            actual.concordant,
            actual.discordant,
            actual.tied
        ],
        expected
    );
    assert_eq!(
        actual.comparable,
        actual.concordant + actual.discordant + actual.tied
    );
    match actual.score {
        None => assert_eq!(expected[0], 0),
        Some(value) => {
            assert!(expected[0] > 0 && (0. ..=1.).contains(&value));
            let reference = (expected[1] as f64 + expected[3] as f64 / 2.) / expected[0] as f64;
            assert!((value - reference).abs() <= 1e-14, "{value} != {reference}");
        }
    }
}

#[test]
fn tied_times_counts_and_stratum_averages_match_the_hand_example() {
    let direction = RiskDirection::HigherIsEarlier;
    let report = within_stratum_concordance(&TIME, &EVENT, &RISK, &GROUP, direction).unwrap();
    assert_eq!(report.groups.len(), 2);
    assert_eq!(
        (report.groups[0].group, report.groups[1].group),
        (3, usize::MAX)
    );
    assert_counts(&report.groups[0].counts, [7, 5, 1, 1]);
    assert_counts(&report.groups[1].counts, [2, 0, 2, 0]);
    assert_counts(&report.totals, [9, 5, 3, 1]);
    assert_eq!((report.supported_groups, report.unsupported_groups), (2, 0));
    assert!((report.macro_score.unwrap() - 11. / 28.).abs() < 1e-14);
    assert!((report.pair_weighted_score.unwrap() - 11. / 18.).abs() < 1e-14);
    assert!(report.require_complete().is_ok());

    let shifted: [f64; 8] = std::array::from_fn(|i| RISK[i] + if i < 5 { 1_000. } else { -1_000. });
    let shifted_report =
        within_stratum_concordance(&TIME, &EVENT, &shifted, &GROUP, direction).unwrap();
    assert_eq!(report, shifted_report);

    let relabeled = GROUP.map(|group| if group == 3 { 9 } else { 1 });
    let relabeled_report =
        within_stratum_concordance(&TIME, &EVENT, &RISK, &relabeled, direction).unwrap();
    assert_eq!(relabeled_report.totals, report.totals);
    assert_eq!(relabeled_report.macro_score, report.macro_score);
    assert_eq!(relabeled_report.groups[0].counts, report.groups[1].counts);
    assert_eq!(relabeled_report.groups[1].counts, report.groups[0].counts);

    let reversed =
        within_stratum_concordance(&TIME, &EVENT, &RISK, &GROUP, RiskDirection::LowerIsEarlier)
            .unwrap();
    for (a, b) in report.groups.iter().zip(&reversed.groups) {
        assert_eq!(a.counts.comparable, b.counts.comparable);
        assert_eq!(a.counts.concordant, b.counts.discordant);
        assert_eq!(a.counts.discordant, b.counts.concordant);
        assert_eq!(a.counts.tied, b.counts.tied);
        assert!((a.counts.score.unwrap() + b.counts.score.unwrap() - 1.).abs() < 1e-14);
    }
    let all = harrell_concordance(&TIME, &EVENT, &RISK, direction).unwrap();
    assert_counts(&all, pairs(&TIME, &EVENT, &RISK, direction));
}

#[test]
fn a_single_stratum_and_a_fully_tied_time_block() {
    let time = [1., 1., 1., 1.];
    let events = [true, true, false, false];
    let risk = [2., 2., 2., 1.];
    let direction = RiskDirection::HigherIsEarlier;
    let grouped = within_stratum_concordance(&time, &events, &risk, &[42; 4], direction).unwrap();
    let all = harrell_concordance(&time, &events, &risk, direction).unwrap();
    assert_counts(&all, [4, 2, 0, 2]);
    assert_eq!(grouped.groups[0].counts, all);
    assert_eq!(grouped.macro_score, Some(0.75));
    assert_eq!(grouped.pair_weighted_score, Some(0.75));
    assert!(grouped.require_complete().is_ok());

    let no_pairs = harrell_concordance(&time, &[true; 4], &risk, direction).unwrap();
    assert_counts(&no_pairs, [0, 0, 0, 0]);
}

#[test]
fn missing_strata_signed_zero_and_row_permutation_are_explicit() {
    let time = [1., 1., 3., 0.];
    let events = [true, false, false, false];
    let risk = [-0., 0., -1., 9.];
    let groups = [usize::MAX, usize::MAX, usize::MAX, 0];
    let direction = RiskDirection::HigherIsEarlier;
    let report = within_stratum_concordance(&time, &events, &risk, &groups, direction).unwrap();
    assert_eq!((report.supported_groups, report.unsupported_groups), (1, 1));
    assert_eq!(report.groups[0].group, 0);
    assert_counts(&report.groups[0].counts, [0, 0, 0, 0]);
    assert_counts(&report.groups[1].counts, [2, 1, 0, 1]);
    assert_eq!(report.macro_score, Some(0.75));
    assert_eq!(report.pair_weighted_score, Some(0.75));
    assert!(report.require_complete().is_err());

    let order = [3, 2, 0, 1];
    let shuffled = within_stratum_concordance(
        &order.map(|i| time[i]),
        &order.map(|i| events[i]),
        &order.map(|i| risk[i]),
        &order.map(|i| groups[i]),
        direction,
    )
    .unwrap();
    assert_eq!(report, shuffled);

    let empty = within_stratum_concordance(&time, &[false; 4], &risk, &groups, direction).unwrap();
    assert_eq!((empty.supported_groups, empty.unsupported_groups), (0, 2));
    assert!(empty.macro_score.is_none() && empty.pair_weighted_score.is_none());
    assert!(empty.require_complete().is_err());
}

#[test]
fn validates_lengths_finite_values_and_nonnegative_times() {
    let direction = RiskDirection::HigherIsEarlier;
    assert!(harrell_concordance(&[], &[], &[], direction).is_err());
    assert!(harrell_concordance(&[1.], &[], &[1.], direction).is_err());
    assert!(harrell_concordance(&[1.], &[true], &[], direction).is_err());
    for bad in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(harrell_concordance(&[bad], &[true], &[1.], direction).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(harrell_concordance(&[1.], &[true], &[bad], direction).is_err());
    }
    assert!(within_stratum_concordance(&[1.], &[true], &[1.], &[], direction).is_err());
    assert_counts(
        &harrell_concordance(&[-0.], &[true], &[0.], direction).unwrap(),
        [0; 4],
    );
}

#[test]
fn finite_extremes_subnormals_and_signed_zero_remain_ordered() {
    let tiny = f64::from_bits(1);
    let time = [-0., 0., tiny, 1., f64::MAX, f64::MAX];
    let event = [true, false, true, false, true, false];
    let risk = [-f64::MAX, -tiny, -0., 0., tiny, f64::MAX];
    for direction in [
        RiskDirection::HigherIsEarlier,
        RiskDirection::LowerIsEarlier,
    ] {
        let actual = harrell_concordance(&time, &event, &risk, direction).unwrap();
        assert_counts(&actual, pairs(&time, &event, &risk, direction));
    }
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn randomized_heavily_tied_rows_match_a_direct_pair_oracle() {
    let mut state = 803;
    let values = [-2., -0., 0., f64::from_bits(1), 1., 2.];
    for trial in 0..2_000 {
        let n = 1 + (next_random(&mut state) as usize % 24);
        let mut time = Vec::with_capacity(n);
        let mut event = Vec::with_capacity(n);
        let mut risk = Vec::with_capacity(n);
        let mut groups = Vec::with_capacity(n);
        for _ in 0..n {
            time.push((next_random(&mut state) % 5) as f64);
            event.push(!next_random(&mut state).is_multiple_of(3));
            risk.push(values[next_random(&mut state) as usize % values.len()]);
            groups.push([0, 41, usize::MAX][next_random(&mut state) as usize % 3]);
        }
        for direction in [
            RiskDirection::HigherIsEarlier,
            RiskDirection::LowerIsEarlier,
        ] {
            let actual = harrell_concordance(&time, &event, &risk, direction).unwrap();
            assert_counts(&actual, pairs(&time, &event, &risk, direction));
            let grouped =
                within_stratum_concordance(&time, &event, &risk, &groups, direction).unwrap();
            let mut total = [0; 4];
            for group in &grouped.groups {
                let indices: Vec<_> = (0..n).filter(|&i| groups[i] == group.group).collect();
                let t: Vec<_> = indices.iter().map(|&i| time[i]).collect();
                let e: Vec<_> = indices.iter().map(|&i| event[i]).collect();
                let r: Vec<_> = indices.iter().map(|&i| risk[i]).collect();
                let expected = pairs(&t, &e, &r, direction);
                assert_counts(&group.counts, expected);
                for (sum, value) in total.iter_mut().zip(expected) {
                    *sum += value;
                }
            }
            assert_counts(&grouped.totals, total);
            assert_eq!(
                grouped.groups.len(),
                grouped.supported_groups + grouped.unsupported_groups
            );
            assert!(grouped.groups.windows(2).all(|w| w[0].group < w[1].group));
            assert_eq!(
                grouped.require_complete().is_ok(),
                grouped.unsupported_groups == 0,
                "{trial}"
            );
        }
    }
}

#[test]
fn one_hundred_thousand_rows_count_without_a_pair_matrix() {
    let n = 100_000;
    let time: Vec<_> = (0..n).map(|i| i as f64).collect();
    let risk: Vec<_> = (0..n).map(|i| (n - i) as f64).collect();
    let events = vec![true; n];
    let expected = n as u128 * (n as u128 - 1) / 2;
    let result =
        harrell_concordance(&time, &events, &risk, RiskDirection::HigherIsEarlier).unwrap();
    assert_counts(&result, [expected, expected, 0, 0]);
    assert_eq!(result.score, Some(1.));
}
