//! Exact small-oracle and overflow checks for stratified paired rates.
use sklearn_rust::{Result, metrics::PairedStratifiedRateBootstrap};
use std::collections::BTreeMap;

fn machines() -> [[u64; 4]; 5] {
    [
        [1, 1, 0, 1],
        [0, 9, 3, 9],
        [0, 0, 0, 0],
        [1, 2, 1, 2],
        [0, 0, 0, 0],
    ]
}

fn oracle_draws() -> Vec<Vec<usize>> {
    let mut draws = Vec::new();
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                for d in 3..5 {
                    for e in 3..5 {
                        draws.push(vec![a, b, c, d, e]);
                    }
                }
            }
        }
    }
    draws
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-14, "{actual} != {expected}");
}

#[test]
fn exact_oracle_and_swapped_systems() -> Result<()> {
    let groups = machines();
    let strata = [17, 17, 17, 42, 42];
    let draws = oracle_draws();
    let plan = PairedStratifiedRateBootstrap::new(&groups, &strata)?;
    assert_eq!(plan.groups(), &groups);
    assert_eq!(plan.group_strata(), &strata);
    assert_eq!(plan.stratum_count(), 2);
    close(plan.observed(), -1. / 6.);
    let result = plan.resample_indices(&draws)?;
    assert_eq!(
        (
            result.attempted,
            result.valid,
            result.wins,
            result.ties,
            result.losses,
            result.undefined
        ),
        (108, 107, 28, 3, 76, 1),
    );
    for (p, expected) in [
        (0., -1. / 3.),
        (0.1, -3. / 10.),
        (0.25, -5. / 19.),
        (0.5, -1. / 6.),
        (0.75, 1. / 5.),
        (0.9, 1. / 2.),
        (1., 1.),
    ] {
        close(result.quantile(p)?.unwrap(), expected);
    }
    let (low, high) = result.interval(0.1, 0.9)?.unwrap();
    close(low, -0.3);
    close(high, 0.5);

    let swapped = groups.map(|[a, n, b, m]| [b, m, a, n]);
    let other = PairedStratifiedRateBootstrap::new(&swapped, &strata)?.resample_indices(&draws)?;
    close(other.observed, 1. / 6.);
    assert_eq!(
        (
            other.attempted,
            other.valid,
            other.wins,
            other.ties,
            other.losses,
            other.undefined
        ),
        (108, 107, 76, 3, 28, 1),
    );
    for p in [0., 0.1, 0.25, 0.5, 0.75, 0.9, 1.] {
        close(
            other.quantile(p)?.unwrap(),
            -result.quantile(1. - p)?.unwrap(),
        );
    }

    // An unweighted mean of the three defined machine differences estimates
    // a different quantity and has the opposite sign on this fixture.
    let mean_of_machines = (1. - 1. / 3. + 0.) / 3.;
    close(mean_of_machines, 2. / 9.);
    assert!(mean_of_machines > 0. && result.observed < 0.);
    Ok(())
}

#[test]
fn index_and_multiplicity_draws_share_the_same_group_order() -> Result<()> {
    let groups = machines();
    let plan = PairedStratifiedRateBootstrap::new(&groups, &[17, 17, 17, 42, 42])?;
    let draws = oracle_draws();
    let counts: Vec<Vec<usize>> = draws
        .iter()
        .map(|draw| {
            let mut counts = vec![0; groups.len()];
            for &index in draw {
                counts[index] += 1;
            }
            counts
        })
        .collect();
    assert_eq!(plan.resample_indices(&draws)?, plan.resample(&counts)?);
    assert_eq!(plan.difference(&[0, 0, 3, 0, 2])?, None);
    Ok(())
}

#[test]
fn summing_split_records_within_each_group_is_unchanged() -> Result<()> {
    let records = [
        (0, [1, 1, 0, 1]),
        (0, [0, 0, 0, 0]),
        (1, [0, 4, 1, 4]),
        (1, [0, 5, 2, 5]),
        (2, [0, 0, 0, 0]),
        (3, [1, 1, 1, 1]),
        (3, [0, 1, 0, 1]),
        (4, [0, 0, 0, 0]),
    ];
    let mut merged = BTreeMap::<usize, [u64; 4]>::new();
    for (id, row) in records {
        for (total, value) in merged.entry(id).or_default().iter_mut().zip(row) {
            *total += value;
        }
    }
    let groups: Vec<_> = merged.into_values().collect();
    assert_eq!(groups, machines());
    let strata = [17, 17, 17, 42, 42];
    let expected = PairedStratifiedRateBootstrap::new(&machines(), &strata)?;
    let recombined = PairedStratifiedRateBootstrap::new(&groups, &strata)?;
    assert_eq!(
        expected.resample_indices(oracle_draws())?,
        recombined.resample_indices(oracle_draws())?
    );
    Ok(())
}

#[test]
fn zero_exposure_is_not_the_same_as_zero_successes() -> Result<()> {
    let groups = [[0, 0, 0, 0], [0, 4, 1, 4]];
    let plan = PairedStratifiedRateBootstrap::new(&groups, &[3, 3])?;
    close(plan.observed(), -0.25);
    assert_eq!(plan.difference(&[2, 0])?, None);
    close(plan.difference(&[0, 2])?.unwrap(), -0.25);
    let none = plan.resample_indices([[0, 0]])?;
    assert_eq!((none.attempted, none.valid, none.undefined), (1, 0, 1));
    assert_eq!(none.quantile(0.5)?, None);
    assert_eq!(none.interval(0.025, 0.975)?, None);
    let empty = plan.sample(0, 23)?;
    assert_eq!((empty.attempted, empty.valid, empty.undefined), (0, 0, 0));
    assert_eq!(empty.interval(0., 1.)?, None);
    Ok(())
}

#[test]
fn exact_cross_products_preserve_ties_and_tiny_nonzero_signs() -> Result<()> {
    let tie = PairedStratifiedRateBootstrap::new(&[[1, 3, 2, 6]], &[5])?;
    let tied = tie.resample_indices([[0]])?;
    assert_eq!((tied.wins, tied.ties, tied.losses), (0, 1, 0));
    assert_eq!(tied.observed, 0.);

    let p = 1_u64 << 54;
    assert_eq!(p as f64 / (p + 1) as f64, (p - 1) as f64 / p as f64);
    let plan = PairedStratifiedRateBootstrap::new(&[[p, p + 1, p - 1, p]], &[5])?;
    let report = plan.resample_indices([[0]])?;
    assert!(report.observed > 0.);
    assert_eq!((report.wins, report.ties, report.losses), (1, 0, 0));
    let reversed = PairedStratifiedRateBootstrap::new(&[[p - 1, p, p, p + 1]], &[5])?;
    let report = reversed.resample_indices([[0]])?;
    assert!(report.observed < 0.);
    assert_eq!((report.wins, report.ties, report.losses), (0, 0, 1));
    Ok(())
}

#[test]
fn checked_cross_product_boundaries_reject_unrepresentable_draws() -> Result<()> {
    let max = u64::MAX;
    let largest = PairedStratifiedRateBootstrap::new(&[[max, max, max, max]], &[0])?;
    assert_eq!(largest.observed(), 0.);
    assert_eq!(largest.resample_indices([[0]])?.ties, 1);
    assert!(PairedStratifiedRateBootstrap::new(&[[max, max, max, max]; 2], &[0, 0]).is_err());
    let plan = PairedStratifiedRateBootstrap::new(&[[max, max, max, max], [0, 1, 0, 1]], &[0, 0])?;
    assert_eq!(plan.observed(), 0.);
    assert!(plan.resample_indices([[0, 0]]).is_err());
    // Huge denominators can still be compared when both exact cross-products fit.
    let zeros = PairedStratifiedRateBootstrap::new(&[[0, max, 0, max]; 2], &[0, 0])?;
    assert_eq!(zeros.observed(), 0.);
    Ok(())
}

#[test]
fn invalid_inputs_draws_and_probabilities_are_rejected() -> Result<()> {
    assert!(PairedStratifiedRateBootstrap::new(&[], &[]).is_err());
    assert!(PairedStratifiedRateBootstrap::new(&[[0, 1, 0, 1]], &[]).is_err());
    assert!(PairedStratifiedRateBootstrap::new(&[[2, 1, 0, 1]], &[0]).is_err());
    assert!(PairedStratifiedRateBootstrap::new(&[[0, 1, 2, 1]], &[0]).is_err());
    assert!(PairedStratifiedRateBootstrap::new(&[[0, 0, 0, 1]], &[0]).is_err());
    let plan = PairedStratifiedRateBootstrap::new(&machines(), &[17, 17, 17, 42, 42])?;
    assert!(plan.difference(&[1, 1]).is_err());
    assert!(plan.difference(&[0, 0, 0, 5, 0]).is_err());
    assert!(plan.difference(&[usize::MAX, usize::MAX, 0, 0, 0]).is_err());
    assert!(plan.resample_indices([[0, 1, 2, 3]]).is_err());
    assert!(plan.resample_indices([[0, 1, 2, 3, 5]]).is_err());
    assert!(plan.resample_indices([[0, 1, 3, 3, 4]]).is_err());
    let report = plan.resample_indices([[0, 1, 2, 3, 4]])?;
    assert!(report.quantile(f64::NAN).is_err());
    assert!(report.quantile(-0.01).is_err());
    assert!(report.interval(0.9, 0.1).is_err());
    assert!(report.interval(0., f64::INFINITY).is_err());
    assert!(plan.sample(usize::MAX, 0).is_err());
    Ok(())
}

#[test]
fn deterministic_sampling_works_with_a_single_stratum() -> Result<()> {
    let plan = PairedStratifiedRateBootstrap::new(&machines(), &[9, 9, 9, 9, 9])?;
    let first = plan.sample(500, 123)?;
    let again = plan.sample(500, 123)?;
    assert_eq!(first, again);
    assert_eq!(first.attempted, 500);
    assert_eq!(first.valid + first.undefined, 500);
    assert_eq!(first.wins + first.ties + first.losses, first.valid);
    assert_ne!(first, plan.sample(500, 124)?);
    Ok(())
}

#[test]
fn seeded_sampling_keeps_empty_groups_and_stratum_sizes() -> Result<()> {
    let plan = PairedStratifiedRateBootstrap::new(&[[0, 0, 0, 0], [0, 4, 1, 4]], &[3, 3])?;
    let sampled = plan.sample(500, 91)?;
    assert!(sampled.valid > 0 && sampled.undefined > 0);
    assert_eq!(
        (sampled.wins, sampled.ties, sampled.losses),
        (0, 0, sampled.valid)
    );

    // Each singleton stratum must select its own only group on every draw.
    let fixed = PairedStratifiedRateBootstrap::new(&[[0, 1, 1, 1], [1, 1, 0, 1]], &[1, 2])?;
    let sampled = fixed.sample(500, 91)?;
    assert_eq!(
        (
            sampled.valid,
            sampled.undefined,
            sampled.wins,
            sampled.ties,
            sampled.losses
        ),
        (500, 0, 0, 500, 0)
    );
    Ok(())
}
