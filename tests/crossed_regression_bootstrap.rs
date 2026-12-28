//! Crossed-group comparisons against literal session repetition.
use sklearn_rust::{
    Result, Vector, array,
    metrics::{CrossedPairedRegressionBootstrap, PairedRegressionBootstrap, RegressionChange},
};

struct Fixture {
    y: Vector,
    incumbent: Vector,
    candidate: Vector,
    left: Vec<usize>,
    right: Vec<usize>,
    pairs: Vec<usize>,
}

fn fixture() -> Fixture {
    Fixture {
        y: Vector::from_elem(9, 30.),
        incumbent: array![35., 35., 34., 31., 31., 33., 31., 31., 31.],
        candidate: Vector::from_elem(9, 32.),
        left: vec![0, 0, 0, 1, 1, 1, 2, 2, 2],
        right: vec![0, 0, 1, 0, 1, 2, 1, 2, 2],
        pairs: vec![0, 0, 1, 2, 3, 4, 5, 6, 6],
    }
}

fn counts(draw: [usize; 3]) -> [usize; 3] {
    let mut counts = [0; 3];
    for index in draw {
        counts[index] += 1;
    }
    counts
}

fn close(a: RegressionChange, b: RegressionChange) {
    assert!((a.mae - b.mae).abs() < 1e-12, "MAE: {} != {}", a.mae, b.mae);
    assert!(
        (a.rmse - b.rmse).abs() < 1e-12,
        "RMSE: {} != {}",
        a.rmse,
        b.rmse
    );
}

fn sign(value: f64) -> usize {
    if value < 0. {
        0
    } else if value > 0. {
        2
    } else {
        1
    }
}

#[test]
fn all_729_draws_match_repeated_sessions_and_the_independent_table() -> Result<()> {
    let f = fixture();
    let crossed =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.left, &f.right)?;
    let swapped =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.candidate, &f.incumbent, &f.left, &f.right)?;
    let axes_swapped =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.right, &f.left)?;
    let one_way = PairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.pairs)?;
    assert_eq!(crossed.left_groups(), [0, 1, 2]);
    assert_eq!(crossed.right_groups(), [0, 1, 2]);
    assert_eq!(crossed.observed_intersections(), 7);
    close(
        crossed.observed(),
        RegressionChange {
            mae: 4. / 9.,
            rmse: (80_f64 / 9.).sqrt() - 2.,
        },
    );
    close(
        crossed.difference(&[2, 0, 1], &[0, 1, 2])?.unwrap(),
        RegressionChange {
            mae: -1. / 7.,
            rmse: (37_f64 / 7.).sqrt() - 2.,
        },
    );
    assert_eq!(crossed.difference(&[3, 0, 0], &[0, 0, 3])?, None);
    assert_eq!(crossed.difference(&[0, 0, 3], &[3, 0, 0])?, None);
    close(
        crossed.difference(&[3, 0, 0], &[3, 0, 0])?.unwrap(),
        RegressionChange { mae: 3., rmse: 3. },
    );

    let pair_keys = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)];
    let errors = [5_u64, 5, 4, 1, 1, 3, 1, 1, 1];
    let mut joint = [[0_usize; 3]; 3];
    let (mut attempts, mut sessions, mut empty, mut seven) = (0, 0, 0, 0);
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let left = counts([a, b, c]);
                for d in 0..3 {
                    for e in 0..3 {
                        for g in 0..3 {
                            let right = counts([d, e, g]);
                            attempts += 1;
                            let mut repeated = Vec::new();
                            for (i, &error) in errors.iter().enumerate() {
                                repeated.extend(std::iter::repeat_n(
                                    error,
                                    left[f.left[i]] * right[f.right[i]],
                                ));
                            }
                            sessions += repeated.len();
                            let pair_counts: Vec<_> =
                                pair_keys.iter().map(|&(l, r)| left[l] * right[r]).collect();
                            let result = crossed.difference(&left, &right)?;
                            if repeated.is_empty() {
                                empty += 1;
                                assert_eq!(result, None);
                                assert_eq!(swapped.difference(&left, &right)?, None);
                                assert_eq!(axes_swapped.difference(&right, &left)?, None);
                                continue;
                            }
                            let n = repeated.len() as f64;
                            let absolute: u64 = repeated.iter().sum();
                            let squared: u64 = repeated.iter().map(|x| x * x).sum();
                            let expected = RegressionChange {
                                mae: absolute as f64 / n - 2.,
                                rmse: (squared as f64 / n).sqrt() - 2.,
                            };
                            let actual = result.unwrap();
                            close(actual, expected);
                            let reverse = swapped.difference(&left, &right)?.unwrap();
                            close(
                                reverse,
                                RegressionChange {
                                    mae: -actual.mae,
                                    rmse: -actual.rmse,
                                },
                            );
                            close(axes_swapped.difference(&right, &left)?.unwrap(), actual);
                            joint[sign(actual.mae)][sign(actual.rmse)] += 1;
                            if pair_counts.iter().sum::<usize>() == 7 {
                                seven += 1;
                                close(one_way.difference(&pair_counts)?, actual);
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!((attempts, sessions, empty, seven), (729, 6_561, 2, 216));
    assert_eq!(joint, [[217, 9, 63], [0, 0, 15], [0, 0, 423]]);
    Ok(())
}

#[test]
fn permutation_relabeling_and_singleton_axis_preserve_results() -> Result<()> {
    let f = fixture();
    let plan =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.left, &f.right)?;
    let order = [8, 3, 0, 6, 2, 7, 1, 5, 4];
    let permute_vector = |v: &Vector| Vector::from_iter(order.iter().map(|&i| v[i]));
    let permute_keys = |v: &[usize]| order.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let permuted = CrossedPairedRegressionBootstrap::new(
        &permute_vector(&f.y),
        &permute_vector(&f.incumbent),
        &permute_vector(&f.candidate),
        &permute_keys(&f.left),
        &permute_keys(&f.right),
    )?;
    let left = [2, 0, 1];
    let right = [0, 1, 2];
    close(
        permuted.difference(&left, &right)?.unwrap(),
        plan.difference(&left, &right)?.unwrap(),
    );

    let renamed_left: Vec<_> = f.left.iter().map(|&v| 30 - 10 * v).collect();
    let renamed_right: Vec<_> = f.right.iter().map(|&v| 300 - 100 * v).collect();
    let renamed = CrossedPairedRegressionBootstrap::new(
        &f.y,
        &f.incumbent,
        &f.candidate,
        &renamed_left,
        &renamed_right,
    )?;
    close(
        renamed
            .difference(
                &[left[2], left[1], left[0]],
                &[right[2], right[1], right[0]],
            )?
            .unwrap(),
        plan.difference(&left, &right)?.unwrap(),
    );

    let one_way = PairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.left)?;
    let singleton =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.left, &[99; 9])?;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let draw = counts([a, b, c]);
                close(
                    singleton.difference(&draw, &[1])?.unwrap(),
                    one_way.difference(&draw)?,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_high_cardinality_axes_store_only_observed_intersections() -> Result<()> {
    let n = 3_000;
    let y = Vector::zeros(n);
    let incumbent = Vector::ones(n);
    let candidate = Vector::zeros(n);
    let left: Vec<_> = (0..n).map(|i| i * 2).collect();
    let right: Vec<_> = (0..n).map(|i| i * 3).collect();
    let plan = CrossedPairedRegressionBootstrap::new(&y, &incumbent, &candidate, &left, &right)?;
    assert_eq!(
        (plan.left_groups().len(), plan.right_groups().len()),
        (n, n)
    );
    assert_eq!(plan.observed_intersections(), n);
    let output = plan.difference(&vec![1; n], &vec![1; n])?.unwrap();
    close(output, RegressionChange { mae: 1., rmse: 1. });
    Ok(())
}

#[test]
fn invalid_inputs_and_multiplicities_are_errors_not_empty_draws() -> Result<()> {
    let f = fixture();
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &Vector::zeros(0),
            &Vector::zeros(0),
            &Vector::zeros(0),
            &[],
            &[],
        )
        .is_err()
    );
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &f.y,
            &f.incumbent,
            &f.candidate,
            &f.left[..8],
            &f.right,
        )
        .is_err()
    );
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &f.y,
            &f.incumbent,
            &f.candidate,
            &f.left,
            &f.right[..8],
        )
        .is_err()
    );
    let mut invalid = f.y.clone();
    invalid[0] = f64::NAN;
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &invalid,
            &f.incumbent,
            &f.candidate,
            &f.left,
            &f.right,
        )
        .is_err()
    );
    let mut invalid_forecast = f.incumbent.clone();
    invalid_forecast[0] = f64::NAN;
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &f.y,
            &invalid_forecast,
            &f.candidate,
            &f.left,
            &f.right,
        )
        .is_err()
    );
    invalid_forecast[0] = f64::INFINITY;
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &f.y,
            &f.incumbent,
            &invalid_forecast,
            &f.left,
            &f.right,
        )
        .is_err()
    );
    invalid[0] = f64::INFINITY;
    assert!(
        CrossedPairedRegressionBootstrap::new(
            &invalid,
            &f.incumbent,
            &f.candidate,
            &f.left,
            &f.right,
        )
        .is_err()
    );
    let plan =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.candidate, &f.left, &f.right)?;
    assert!(plan.difference(&[1, 2], &[1, 1, 1]).is_err());
    assert!(plan.difference(&[1, 1, 1], &[1, 2]).is_err());
    assert!(plan.difference(&[1, 1, 0], &[1, 1, 1]).is_err());
    assert!(
        plan.difference(&[usize::MAX, usize::MAX, 0], &[1, 1, 1])
            .is_err()
    );
    assert_eq!(plan.difference(&[3, 0, 0], &[0, 0, 3])?, None);
    let identical =
        CrossedPairedRegressionBootstrap::new(&f.y, &f.incumbent, &f.incumbent, &f.left, &f.right)?;
    assert_eq!(
        identical.difference(&[1, 1, 1], &[1, 1, 1])?,
        Some(RegressionChange { mae: 0., rmse: 0. })
    );
    Ok(())
}

#[test]
fn extreme_and_subnormal_changes_match_existing_one_way_arithmetic() -> Result<()> {
    for (y, incumbent, candidate) in [
        (
            array![0., 0.],
            array![f64::MAX, f64::MAX],
            array![f64::from_bits(f64::MAX.to_bits() - 1), f64::MAX],
        ),
        (
            array![0., 0.],
            array![f64::from_bits(1), f64::from_bits(2)],
            array![0., 0.],
        ),
    ] {
        let one = PairedRegressionBootstrap::new(&y, &incumbent, &candidate, &[0, 1])?;
        let crossed =
            CrossedPairedRegressionBootstrap::new(&y, &incumbent, &candidate, &[0, 1], &[9, 9])?;
        assert_eq!(crossed.observed(), one.observed());
        assert_eq!(
            crossed.difference(&[1, 1], &[1])?,
            Some(one.difference(&[1, 1])?)
        );
    }
    let y = array![-f64::MAX];
    let incumbent = array![f64::MAX];
    let candidate = array![-f64::MAX];
    assert!(PairedRegressionBootstrap::new(&y, &incumbent, &candidate, &[0]).is_err());
    assert!(CrossedPairedRegressionBootstrap::new(&y, &incumbent, &candidate, &[0], &[0]).is_err());
    Ok(())
}
