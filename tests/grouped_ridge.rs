use nalgebra::{DMatrix, DVector};
use sklearn_rust::{
    Axis, Matrix, Vector, array,
    linear_model::{GroupedRidge, Ridge},
};

const FIT: GroupedRidge = GroupedRidge {
    alpha: 1.,
    residual_variance: 1.,
    shared_variance: 1.,
};

#[test]
fn two_benches_and_no_shared_noise() {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![0., 1., 5., 6.];
    let groups = [10, 10, 77, 77];
    let model = FIT.fit(&x, &y, &groups).unwrap();
    assert!((model.coef[0] - 1.3).abs() < 1e-12);
    assert!((model.intercept - 1.05).abs() < 1e-12);
    let ordinary = Ridge { alpha: 1. }.fit(&x, &y).unwrap();
    assert!((ordinary.coef[0] - 11. / 6.).abs() < 1e-12);
    let independent = GroupedRidge {
        shared_variance: 0.,
        ..FIT
    }
    .fit(&x, &y, &groups)
    .unwrap();
    assert!((independent.coef[0] - ordinary.coef[0]).abs() < 1e-12);
    assert!((independent.intercept - ordinary.intercept).abs() < 1e-12);
}

#[test]
fn shuffled_unequal_groups_match_explicit_cholesky_whitening() {
    let mut state = 17u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state as f64 / u32::MAX as f64
    };
    for n in 7..28 {
        let groups: Vec<_> = (0..n)
            .map(|i| {
                if i == 0 {
                    usize::MAX
                } else {
                    (4. * sample()) as usize
                }
            })
            .collect();
        let x = Matrix::from_shape_fn((n, 3), |_| sample());
        let y = Vector::from_shape_fn(n, |_| sample());
        let cfg = GroupedRidge {
            residual_variance: 0.1 + sample(),
            shared_variance: 2. * sample(),
            alpha: sample(),
        };
        let v = DMatrix::from_fn(n, n, |i, j| {
            f64::from(i == j) * cfg.residual_variance
                + f64::from(groups[i] == groups[j]) * cfg.shared_variance
        });
        let root = v.cholesky().unwrap().l();
        let raw = DMatrix::from_fn(n, 4, |i, j| if j == 3 { 1. } else { x[[i, j]] });
        let mut a = DMatrix::zeros(n + 3, 4);
        a.rows_mut(0, n)
            .copy_from(&root.solve_lower_triangular(&raw).unwrap());
        for j in 0..3 {
            a[(n + j, j)] = cfg.alpha.sqrt();
        }
        let mut b = DVector::zeros(n + 3);
        b.rows_mut(0, n).copy_from(
            &root
                .solve_lower_triangular(&DVector::from_column_slice(y.as_slice().unwrap()))
                .unwrap(),
        );
        let reference = a.svd(true, true).solve(&b, 1e-13).unwrap();
        for ids in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect()] {
            let keys: Vec<_> = ids.iter().map(|&i| groups[i]).collect();
            let fit = cfg
                .fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids), &keys)
                .unwrap();
            for j in 0..3 {
                assert!((fit.coef[j] - reference[j]).abs() < 1e-10);
            }
            assert!((fit.intercept - reference[3]).abs() < 1e-10);
        }
    }
}

#[test]
fn offsets_rank_deficiency_and_whole_group_holdout() {
    let large = 2f64.powi(52);
    let x = array![
        [large, 0.],
        [large + 1., 0.],
        [large, 1e-7],
        [large + 1., 1e-7],
        [5., 9.]
    ];
    let mut y = array![1., 3., 4., 6., -9.];
    let cfg = GroupedRidge { alpha: 0., ..FIT };
    let folds = sklearn_rust::model_selection::group_k_fold(&[1, 1, 2, 2, 3], 3, 42).unwrap();
    let ids = &folds.iter().find(|s| s.test == [4]).unwrap().train;
    let train = |y: &Vector| {
        cfg.fit(
            &x.select(Axis(0), ids),
            &y.select(Axis(0), ids),
            &[1, 1, 2, 2],
        )
        .unwrap()
    };
    let fit = train(&y);
    assert!((fit.coef[0] - 2.).abs() < 1e-10 && (fit.coef[1] / 3e7 - 1.).abs() < 1e-9);
    y[4] = 1e35;
    assert_eq!(fit.coef, train(&y).coef);
    let fit = cfg
        .fit(
            &array![[0., 0.], [1., 1.], [2., 2.]],
            &array![0., 2., 4.],
            &[0, 0, 1],
        )
        .unwrap();
    assert!(fit.coef.iter().all(|b| (b - 1.).abs() < 1e-10));
}

#[test]
fn reject_invalid_scales_and_alignment() {
    let fit = |cfg: GroupedRidge, g: &[usize]| cfg.fit(&array![[1.], [2.]], &array![1., 2.], g);
    assert!(fit(FIT, &[0]).is_err());
    for value in [-1., f64::NAN, f64::INFINITY] {
        assert!(
            fit(
                GroupedRidge {
                    alpha: value,
                    ..FIT
                },
                &[0, 0]
            )
            .is_err()
        );
        assert!(
            fit(
                GroupedRidge {
                    shared_variance: value,
                    ..FIT
                },
                &[0, 0]
            )
            .is_err()
        );
        assert!(
            fit(
                GroupedRidge {
                    residual_variance: value,
                    ..FIT
                },
                &[0, 0]
            )
            .is_err()
        );
    }
    assert!(
        fit(
            GroupedRidge {
                residual_variance: 0.,
                ..FIT
            },
            &[0, 0]
        )
        .is_err()
    );
}
