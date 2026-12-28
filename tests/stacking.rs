use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    ensemble::{Predictor, StackingClassifier, StackingRegressor, SyncTrainer, Trainer},
    model_selection::{Split, group_k_fold, k_fold},
};
use std::{cell::RefCell, num::NonZeroUsize, rc::Rc};

fn cap(width: usize) -> NonZeroUsize {
    NonZeroUsize::new(width).unwrap()
}

// Mark a prediction with the rows the learner actually saw, including
// duplicate rows if a split accidentally supplies one twice.
fn tagged(offset: f64) -> SyncTrainer<f64> {
    Box::new(move |x, y| {
        assert_eq!(x.column(0), y.view());
        let value = y.sum() + offset;
        Ok(Box::new(move |q| Ok(Vector::from_elem(q.nrows(), value))))
    })
}

#[test]
fn unequal_folds_exclude_held_out_rows_then_refit_on_every_row() -> Result<()> {
    let x = array![[1.], [2.], [4.], [8.], [16.], [32.], [64.]];
    let y = x.column(0).to_owned();
    // The three test blocks have sizes 3, 2, 2.
    let sums = [120., 120., 120., 103., 103., 31., 31.];
    let base = [tagged(0.), tagged(1000.), tagged(2000.)];
    let observed = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = observed.clone();
    let meta: Trainer<f64> = Box::new(move |z, y| {
        assert_eq!(y.to_vec(), [1., 2., 4., 8., 16., 32., 64.]);
        *capture.borrow_mut() = z.clone();
        Ok(Box::new(|q| Ok(&q.column(1) - &q.column(0))))
    });
    let query = array![[7.], [9.]];
    for width in [1, 2, 4, usize::MAX] {
        let fit = StackingRegressor::fit_bounded(3, &base, &meta, cap(width), &x, &y)?;
        assert_eq!(
            *observed.borrow(),
            Matrix::from_shape_fn((7, 3), |(i, j)| sums[i] + 1000. * j as f64)
        );
        assert_eq!(
            fit.transform(&query)?,
            array![[127., 1127., 2127.], [127., 1127., 2127.]]
        );
        assert_eq!(fit.predict(&query)?, array![1000., 1000.]);
        assert_eq!(
            fit.transform_bounded(&query, cap(width))?,
            fit.transform(&query)?
        );
        assert_eq!(
            fit.predict_bounded(&query, cap(width))?,
            fit.predict(&query)?
        );
        assert!(fit.transform(&Matrix::ones((2, 2))).is_err());
    }
    Ok(())
}

#[test]
fn serial_trainers_keep_local_state_and_member_first_call_order() -> Result<()> {
    let calls = Rc::new(RefCell::new(vec![]));
    let base = (0..2)
        .map(|j| {
            let log = calls.clone();
            let train: Trainer<f64> = Box::new(move |x, y| {
                log.borrow_mut().push((j, y.len()));
                tagged(j as f64)(x, y)
            });
            train
        })
        .collect();
    let model = StackingRegressor {
        folds: 2,
        base,
        final_estimator: Box::new(|_, _| Ok(Box::new(|q| Ok(q.column(0).to_owned())))),
    };
    let x = array![[1.], [2.], [4.]];
    let fit = model.fit(&x, &x.column(0).to_owned())?;
    assert_eq!(
        *calls.borrow(),
        [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]
    );
    assert_eq!(fit.transform(&array![[8.]])?, array![[7., 8.]]);
    Ok(())
}

#[test]
fn strided_inputs_match_independent_splits_for_every_remainder() -> Result<()> {
    for n in 2..=17 {
        let x = Matrix::from_shape_fn((3, n), |(j, i)| (100 * j + i) as f64).reversed_axes();
        let y = Vector::from_iter((0..n).map(|i| i as f64)).slice_move(ndarray::s![..;-1]);
        for folds in 2..=n {
            let remaining = std::cell::Cell::new((n, folds));
            let model = StackingRegressor {
                folds,
                base: vec![Box::new(move |train, targets| {
                    let (rows_left, splits_left) = remaining.get();
                    let test = if splits_left == 0 {
                        0..0 // Full-data refit.
                    } else {
                        let size = rows_left.div_ceil(splits_left);
                        remaining.set((rows_left - size, splits_left - 1));
                        n - rows_left..n - rows_left + size
                    };
                    let rows: Vec<_> = (0..n).filter(|i| !test.contains(i)).collect();
                    assert_eq!(train.nrows(), rows.len());
                    for (j, &i) in rows.iter().enumerate() {
                        assert_eq!(
                            train.row(j),
                            array![i as f64, (100 + i) as f64, (200 + i) as f64]
                        );
                        assert_eq!(targets[j], (n - 1 - i) as f64);
                    }
                    Ok(Box::new(move |q| {
                        let held = test.clone().map(|i| i as f64);
                        assert_eq!(q.column(0), Vector::from_iter(held));
                        Ok(q.column(0).to_owned())
                    }))
                })],
                final_estimator: Box::new(move |z, _| {
                    assert_eq!(z.column(0), Vector::from_iter((0..n).map(|i| i as f64)));
                    Ok(Box::new(|q| Ok(q.column(0).to_owned())))
                }),
            };
            model.fit(&x, &y)?;
        }
    }
    Ok(())
}

#[test]
fn hard_votes_use_one_block_per_member_in_sorted_class_order() -> Result<()> {
    let x = array![[5.], [0.], [4.], [1.], [2.], [3.]];
    let y = array![40, 7, 40, 7, 12, 12];
    let always = |label| -> SyncTrainer<usize> {
        Box::new(move |x, y| {
            match x.nrows() {
                3 => {
                    assert!(x.column(0) == array![4., 1., 3.] || x.column(0) == array![5., 0., 2.])
                }
                6 => assert_eq!(x.column(0), array![5., 0., 4., 1., 2., 3.]),
                _ => panic!("unexpected training shape"),
            }
            assert_eq!(x.column(0).mapv(|r| [7, 12, 40][r as usize / 2]), *y);
            Ok(Box::new(move |q| Ok(Labels::from_elem(q.nrows(), label))))
        })
    };
    let meta: Trainer<usize> = Box::new(|z, y| {
        assert_eq!(y.to_vec(), [40, 7, 40, 7, 12, 12]);
        assert_eq!(z.dim(), (6, 6));
        for row in z.rows() {
            assert_eq!(row, array![0., 0., 1., 1., 0., 0.]);
        }
        Ok(Box::new(|q| Ok(Labels::from_elem(q.nrows(), 12))))
    });
    let fit = StackingClassifier::fit_bounded(2, &[always(40), always(7)], &meta, cap(2), &x, &y)?;
    let q = array![[2.5]];
    assert_eq!(fit.transform(&q)?, array![[0., 0., 1., 1., 0., 0.]]);
    assert_eq!(fit.predict(&q)?, array![12]);
    assert_eq!(fit.transform_bounded(&q, cap(2))?, fit.transform(&q)?);
    assert_eq!(fit.predict_bounded(&q, cap(2))?, fit.predict(&q)?);
    assert_eq!(
        StackingClassifier::fit_bounded(2, &[always(8)], &meta, cap(1), &x, &y).err(),
        Some("unknown class prediction")
    );
    Ok(())
}

#[test]
fn invalid_splits_and_earliest_member_error_stop_before_the_final_fit() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let meta: Trainer<f64> = Box::new(|_, _| panic!("unexpected meta fit"));
    let fit = |k, base: &[SyncTrainer<f64>]| {
        StackingRegressor::fit_bounded(k, base, &meta, cap(2), &x, &y).err()
    };
    let never = || -> SyncTrainer<f64> { Box::new(|_, _| panic!("unexpected fit")) };
    assert_eq!(fit(2, &[]), Some("empty ensemble"));
    for folds in [0, 1, 4] {
        assert_eq!(
            fit(folds, &[never()]),
            Some("require 2 <= folds <= n_samples")
        );
    }
    let fail: SyncTrainer<f64> = Box::new(|_, _| Err("second"));
    let short: SyncTrainer<f64> = Box::new(|_, _| Ok(Box::new(|_| Ok(Vector::zeros(0)))));
    assert_eq!(
        fit(2, &[short, fail, never()]),
        Some("base estimator returned wrong row count")
    );
}

#[test]
fn refit_and_final_prediction_lengths_are_checked_at_inference() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let short = || -> Predictor<f64> { Box::new(|_| Ok(Vector::zeros(0))) };
    let malformed: SyncTrainer<f64> = Box::new(move |x, y| {
        if x.nrows() == 3 {
            Ok(short())
        } else {
            tagged(0.)(x, y)
        }
    });
    let meta: Trainer<f64> = Box::new(move |_, _| Ok(short()));
    let fit = StackingRegressor::fit_bounded(2, &[malformed], &meta, cap(1), &x, &y)?;
    assert!(fit.transform(&x).is_err());
    let fit = StackingRegressor::fit_bounded(2, &[tagged(0.)], &meta, cap(1), &x, &y)?;
    assert!(fit.predict(&x).is_err());
    Ok(())
}

#[test]
fn inference_returns_the_first_error_and_skips_later_batches() -> Result<()> {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let base = (0..3)
        .map(|j| -> Trainer<f64> {
            Box::new(move |x, y| {
                if x.nrows() < 3 {
                    return tagged(0.)(x, y);
                }
                Ok(Box::new(move |_| match j {
                    0 => Err("first"),
                    1 => Err("second"),
                    _ => panic!("later member should not run"),
                }))
            })
        })
        .collect();
    let fit = StackingRegressor {
        folds: 2,
        base,
        final_estimator: Box::new(|_, _| Ok(Box::new(|_| panic!("no valid features")))),
    }
    .fit(&x, &y)?;
    assert_eq!(fit.predict_bounded(&x, cap(2)), Err("first"));
    Ok(())
}

// A deliberately bad learner: copy a sibling's label, or fall back to zero.
fn lookup() -> SyncTrainer<f64> {
    Box::new(|x, y| {
        let values: Vec<_> = x.column(0).iter().copied().zip(y.iter().copied()).collect();
        Ok(Box::new(move |q| {
            Ok(q.column(0)
                .mapv(|v| values.iter().find(|(key, _)| *key == v).map_or(0., |p| p.1)))
        }))
    })
}

fn record(seen: &Rc<RefCell<Matrix>>) -> Trainer<f64> {
    let seen = Rc::clone(seen);
    Box::new(move |z, _| {
        *seen.borrow_mut() = z.clone();
        Ok(Box::new(|q| Ok(q.column(0).to_owned())))
    })
}

#[test]
fn holding_out_whole_objects_removes_the_twin_before_refitting() -> Result<()> {
    let groups = [0, 1, 2, 3, 0, 1, 2, 3];
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| (groups[i] as f64 + 0.5) / 4.);
    let y = array![-1., 1., 1., -1., -1., 1., 1., -1.];
    let seen = Rc::new(RefCell::new(Matrix::default((0, 0))));
    let model = StackingRegressor {
        folds: 2,
        base: vec![lookup()],
        final_estimator: record(&seen),
    };
    model.fit(&x, &y)?;
    assert_eq!(seen.borrow().column(0), y);
    let folds = group_k_fold(&groups, 2, 71)?;
    let fit = model.fit_with_splits(&x, &y, &folds, Some(&groups))?;
    assert_eq!(*seen.borrow(), Matrix::zeros((8, 1)));
    assert_eq!(fit.transform(&x)?.column(0), y);
    let fit = StackingRegressor::fit_bounded_with_splits(
        &folds,
        Some(&groups),
        &[lookup(), lookup()],
        &model.final_estimator,
        cap(2),
        &x,
        &y,
    )?;
    assert_eq!(*seen.borrow(), Matrix::zeros((8, 2)));
    assert_eq!(fit.predict(&x)?, y);
    Ok(())
}

#[test]
fn nested_folds_use_local_indices_and_never_see_outer_test_labels() -> Result<()> {
    // Local rows 0..8 are a permuted, noncontiguous subset of the outer data.
    let ids = [9, 3, 2, 7, 5, 1, 8, 10];
    let keys = [4, 1, 2, 1, 5, 0, 4, 3, 2, 3, 0, 5];
    let inner = ids.map(|i| keys[i]);
    let y = Vector::from_iter(keys.map(|k| k as f64));
    let shifted = y.mapv(|v| if v >= 4. { v + 10. } else { v });
    let seen = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let model = StackingRegressor {
        folds: 2,
        base: vec![Box::new(|_, y| {
            let mean = y.mean().unwrap();
            Ok(Box::new(move |q| Ok(Vector::from_elem(q.nrows(), mean))))
        })],
        final_estimator: record(&seen),
    };
    let features = |groups: &[usize], labels: &Vector, count| -> Result<Vector> {
        let folds = group_k_fold(groups, count, 17)?;
        let x = Matrix::ones((groups.len(), 1));
        let fitted = model.fit_with_splits(&x, labels, &folds, Some(groups))?;
        if count == 4 {
            assert_eq!(
                fitted.predict(&Matrix::ones((4, 1)))?,
                Vector::from_elem(4, 1.5)
            );
        }
        Ok(seen.borrow().column(0).to_owned())
    };
    let leaked = features(&keys, &y, 6)?;
    let changed = features(&keys, &shifted, 6)?;
    for i in ids {
        assert!((changed[i] - leaked[i] - 4.).abs() < 1e-12);
    }
    for values in [y, shifted] {
        let labels = Vector::from_iter(ids.map(|i| values[i]));
        let held = features(&inner, &labels, 4)?;
        assert_eq!(held, labels.mapv(|v| (6. - v) / 3.));
    }
    Ok(())
}

#[test]
fn explicit_classifier_folds_keep_global_columns_and_restore_test_order() -> Result<()> {
    let x = Matrix::from_shape_fn((1, 6), |(_, i)| i as f64).reversed_axes();
    let y = array![40, 7, 12, 40, 7, 12];
    let keys = [9, 6, 2, 9, 6, 2];
    let folds = [
        Split {
            train: vec![5, 4, 2, 1],
            test: vec![3, 0],
        },
        Split {
            train: vec![3, 2, 0, 5],
            test: vec![4, 1],
        },
        Split {
            train: vec![4, 3, 1, 0],
            test: vec![5, 2],
        },
    ];
    let vote = || -> SyncTrainer<usize> {
        Box::new(|x, labels| {
            assert_eq!(x.column(0).mapv(|v| [40, 7, 12][v as usize % 3]), *labels);
            let (first, second) = (labels[0], labels[1]);
            Ok(Box::new(move |q| {
                Ok(q.column(0).mapv(|v| if v < 3. { first } else { second }))
            }))
        })
    };
    let model = StackingClassifier {
        folds: 2,
        base: vec![vote()],
        final_estimator: Box::new(|z, _| {
            // Test predictions: [12,40,7,7,12,40]. Sorted columns: [7,12,40].
            assert_eq!(
                *z,
                array![
                    [0., 1., 0.],
                    [0., 0., 1.],
                    [1., 0., 0.],
                    [1., 0., 0.],
                    [0., 1., 0.],
                    [0., 0., 1.]
                ]
            );
            Ok(Box::new(|q| Ok(Labels::from_elem(q.nrows(), 40))))
        }),
    };
    let fit = model.fit_with_splits(&x, &y, &folds, Some(&keys))?;
    assert_eq!(fit.transform(&x)?.row(0), array![0., 0., 1.]);
    let other = StackingClassifier::fit_bounded_with_splits(
        &folds,
        None,
        &[vote()],
        &model.final_estimator,
        cap(2),
        &x,
        &y,
    )?;
    assert_eq!(fit.transform(&x)?, other.transform(&x)?);
    Ok(())
}

#[test]
fn explicit_partition_errors_precede_every_member_and_refit() -> Result<()> {
    let x = Matrix::ones((6, 1));
    let y = Vector::ones(6);
    let meta: Trainer<f64> = Box::new(|_, _| panic!("unexpected final fit"));
    let never: SyncTrainer<f64> = Box::new(|_, _| panic!("unexpected member fit"));
    let base = [never];
    let reject = |folds: &[Split], groups: Option<&[usize]>| {
        assert!(StackingRegressor::fit_bounded_with_splits(
            folds, groups, &base, &meta, cap(2), &x, &y,
        ).is_err());
    };
    let folds: Vec<_> = k_fold(6, 3)?.collect();
    reject(&[], None);
    reject(&folds[..2], None);
    reject(&folds, Some(&[1; 5]));
    reject(&folds, Some(&[1; 7]));
    reject(&folds, Some(&[0, 1, 2, 3, 4, 0]));
    for bad in [
        folds[0].clone(),
        Split {
            train: vec![],
            test: (0..6).collect(),
        },
        Split {
            train: (0..6).collect(),
            test: vec![],
        },
        Split {
            train: vec![0, 1, 2],
            test: vec![4, 5],
        },
        Split {
            train: vec![0, 1, 2, 2],
            test: vec![4, 5],
        },
        Split {
            train: vec![0, 1, 2, 4],
            test: vec![4, 5],
        },
        Split {
            train: vec![0, 1, 2, 3],
            test: vec![4, 4],
        },
        Split {
            train: vec![0, 1, 2, 3],
            test: vec![4, 6],
        },
    ] {
        let mut broken = folds.clone();
        broken[2] = bad;
        reject(&broken, None);
    }
    let fail = |message| -> SyncTrainer<f64> { Box::new(move |_, _| Err(message)) };
    let failures = [
        fail("first"),
        fail("second"),
        Box::new(|_, _| panic!("later batch")),
    ];
    let err =
        StackingRegressor::fit_bounded_with_splits(&folds, None, &failures, &meta, cap(2), &x, &y)
            .err();
    assert_eq!(err, Some("first"));
    Ok(())
}
