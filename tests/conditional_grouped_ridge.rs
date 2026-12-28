use nalgebra::{DMatrix, DVector};
use sklearn_rust::{Axis, Matrix, Vector, array, linear_model::GroupedRidge};

const UNIT: GroupedRidge = GroupedRidge {
    alpha: 1.,
    residual_variance: 1.,
    shared_variance: 1.,
};

#[test]
fn interleaved_known_and_new_devices_keep_their_forecasts() {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![0., 1., 5., 6.];
    for other in [81, usize::MAX] {
        let keys = [19, 19, other, other];
        for order in [[0, 1, 2, 3], [2, 0, 3, 1]] {
            let x = x.select(Axis(0), &order);
            let y = y.select(Axis(0), &order);
            let groups = order.map(|i| keys[i]);
            let population = UNIT.fit(&x, &y, &groups).unwrap();
            let fit = UNIT.fit_conditional(&x, &y, &groups).unwrap();
            assert_eq!(fit.population().coef, population.coef);
            assert_eq!(fit.population().intercept, population.intercept);
            let offsets = fit.offsets().to_vec();
            assert_eq!(offsets.len(), 2);
            for (row, (key, expected)) in offsets.iter().zip([(19, -0.8), (other, 0.8)]) {
                assert_eq!((row.key, row.count), (key, 2));
                assert!((row.offset - expected).abs() < 1e-12);
            }
            let q = Matrix::from_elem((4, 1), 4.);
            let ids = [other, 22, 19, other];
            let (values, seen) = fit.predict_conditional(&q, &ids).unwrap();
            assert_eq!(seen, [true, false, true, true]);
            assert_eq!(values[1], population.predict(&q).unwrap()[1]);
            for (i, expected) in [7.05, 6.25, 5.45, 7.05].into_iter().enumerate() {
                let one = fit.predict_conditional(&array![[4.]], &[ids[i]]).unwrap();
                assert_eq!(one.0[0], values[i]);
                assert_eq!(one.1, [seen[i]]);
                assert!((values[i] - expected).abs() < 1e-12);
            }
            assert_eq!(offsets, fit.offsets());
        }
    }
}

#[test]
fn joint_least_squares_matches_population_and_conditional_predictions() {
    // Independent design: population intercept, slopes, and one indicator
    // per group. Only this small oracle expands the indicators.
    for n in 7..23 {
        let x = Matrix::from_shape_fn((n, 3), |(i, j)| {
            let a = (i as f64 * 1.7).sin();
            match j {
                0 => a,
                1 => (i % 4) as f64,
                _ if n % 2 == 0 => 2. * a,
                _ => (i as f64).cos(),
            }
        });
        let y = Vector::from_shape_fn(n, |i| ((i * 17) % 11) as f64 - 3.);
        for k in [1, 4, n] {
            let groups: Vec<_> = (0..n).map(|i| i % k).collect();
            for alpha in [0., 0.25, 8.] {
                let cfg = GroupedRidge {
                    alpha,
                    shared_variance: 2.5,
                    residual_variance: 0.75,
                };
                let root = cfg.residual_variance.sqrt();
                let mut design = DMatrix::zeros(n + 3 + k, 4 + k);
                let mut target = DVector::zeros(n + 3 + k);
                for i in 0..n {
                    design[(i, 0)] = root.recip();
                    for j in 0..3 {
                        design[(i, 1 + j)] = x[[i, j]] / root;
                    }
                    design[(i, 4 + groups[i])] = root.recip();
                    target[i] = y[i] / root;
                }
                for j in 0..3 {
                    design[(n + j, 1 + j)] = alpha.sqrt();
                }
                for g in 0..k {
                    design[(n + 3 + g, 4 + g)] = cfg.shared_variance.sqrt().recip();
                }
                let oracle = design.svd(true, true).solve(&target, 1e-11).unwrap();
                let fit = cfg.fit_conditional(&x, &y, &groups).unwrap();
                let pop = fit.predict_population(&x).unwrap();
                let (conditional, seen) = fit.predict_conditional(&x, &groups).unwrap();
                assert_eq!(fit.offsets().len(), k);
                assert!(seen.iter().all(|s| *s));
                for i in 0..n {
                    let base = oracle[0] + (0..3).map(|j| x[[i, j]] * oracle[1 + j]).sum::<f64>();
                    assert!((pop[i] - base).abs() < 1e-9);
                    assert!((conditional[i] - base - oracle[4 + groups[i]]).abs() < 1e-9);
                }
            }
        }
    }
}

#[test]
fn future_labels_and_held_out_groups_cannot_affect_offsets() {
    let x = Matrix::from_shape_fn((8, 2), |(i, j)| (i + 3 * j) as f64);
    let mut y = array![1., 5., 2., 6., 13., 14., 15., 16.];
    let keys = [3, 4, 3, 4, 3, 4, 20, 20];
    let train = |labels: &Vector| {
        let ids = [0, 1, 2, 3];
        UNIT.fit_conditional(
            &x.select(Axis(0), &ids),
            &labels.select(Axis(0), &ids),
            &keys[..4],
        )
        .unwrap()
    };
    let before = train(&y);
    for i in 4..8 {
        y[i] = f64::NAN;
    }
    let after = train(&y);
    assert_eq!(before.offsets(), after.offsets());
    let query = x.select(Axis(0), &[4, 5, 6, 7]);
    let result = before.predict_conditional(&query, &keys[4..]).unwrap();
    assert_eq!(
        result,
        after.predict_conditional(&query, &keys[4..]).unwrap()
    );
    assert_eq!(result.1, [true, true, false, false]);
    let held = x.select(Axis(0), &[6, 7]);
    let whole = before.predict_conditional(&held, &keys[6..]).unwrap();
    assert_eq!(whole.0, before.predict_population(&held).unwrap());
    assert_eq!(whole.1, [false, false]);
}

#[test]
fn extreme_variance_and_residual_sums_keep_representable_offsets() {
    let x = Matrix::zeros((6, 1));
    let keys = [0, 1, 0, 1, 0, 1];
    // Each group sum and n*S overflow; the centered data and offsets are finite.
    let a = f64::MAX * 0.375;
    let cfg = GroupedRidge {
        residual_variance: f64::MAX,
        shared_variance: f64::MAX,
        ..UNIT
    };
    let fit = cfg
        .fit_conditional(&x, &array![-a, a, -a, a, -a, a], &keys)
        .unwrap();
    for (entry, sign) in fit.offsets().iter().zip([-1., 1.]) {
        assert!((entry.offset / a - sign * 0.75).abs() < 1e-14);
    }
    // S/R would underflow to zero before multiplication by the residuals.
    let tiny = GroupedRidge {
        residual_variance: 2f64.powi(100),
        shared_variance: f64::from_bits(1),
        ..UNIT
    };
    let b = tiny.residual_variance;
    let fit = tiny
        .fit_conditional(&x, &array![b, -b, b, -b, b, -b], &keys)
        .unwrap();
    assert_eq!(fit.offsets()[0].offset, f64::from_bits(3));
    assert_eq!(fit.offsets()[1].offset, -f64::from_bits(3));
}

#[test]
fn zero_shared_variance_keeps_support_and_all_validation() {
    let cfg = GroupedRidge {
        shared_variance: 0.,
        ..UNIT
    };
    let x = array![[0.], [1.], [2.]];
    let y = array![0., 12., 23.];
    let keys = [0, 1, 0];
    let fit = cfg.fit_conditional(&x, &y, &keys).unwrap();
    let values = cfg.fit(&x, &y, &keys).unwrap().predict(&x).unwrap();
    let (adjusted, seen) = fit.predict_conditional(&x, &[1, 2, 0]).unwrap();
    assert_eq!(seen, [true, false, true]);
    assert_eq!(values.mapv(f64::to_bits), adjusted.mapv(f64::to_bits));
    assert!(fit.offsets().iter().all(|g| g.offset == 0.));
    assert!(cfg.fit_conditional(&x, &y, &[1]).is_err());
    assert!(
        cfg.fit_conditional(&x, &array![0., 1., f64::NAN], &keys)
            .is_err()
    );
    assert!(fit.predict_conditional(&x, &[1]).is_err());
    for invalid in [
        Matrix::zeros((0, 1)),
        Matrix::zeros((1, 2)),
        array![[f64::NAN]],
        array![[f64::MAX]],
    ] {
        assert!(fit.predict_population(&invalid).is_err());
        assert!(
            fit.predict_conditional(&invalid, &vec![0; invalid.nrows()])
                .is_err()
        );
    }
}
