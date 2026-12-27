use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    ensemble::{HistBoostingOptions, HistGradientBoostingClassifier},
    metrics::{roc_auc_score, roc_auc_score_with_sample_weight},
    model_selection::Split,
};

fn fixture() -> (Matrix, Labels, Split, HistGradientBoostingClassifier) {
    let mut state = 42u64;
    let mut uniform = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as f64 / 4294967296.
    };
    let mut x = Matrix::zeros((1201, 5));
    let mut y = Labels::zeros(1201);
    for rows in [0..900, 900..1201] {
        for i in rows.clone() {
            for j in 0..5 {
                x[[i, j]] = uniform() * 2. - 1.;
            }
        }
        for i in rows {
            let positive =
                1.4 * x[[i, 0]] + 2. * x[[i, 1]] * x[[i, 2]] + 2.5 * (uniform() - 0.5) > 0.8;
            y[i] = if positive { 41 } else { 3 };
        }
    }
    let cfg = HistGradientBoostingClassifier {
        options: HistBoostingOptions {
            max_iter: 80,
            max_leaf_nodes: Some(7),
            min_samples_leaf: 12,
            max_bins: 32,
            learning_rate: 0.14,
            early_stopping: Some(false),
            random_state: 42,
            ..Default::default()
        },
    };
    (
        x,
        y,
        Split {
            train: (0..900).collect(),
            test: (900..1201).collect(),
        },
        cfg,
    )
}

#[test]
fn auc_selects_stage_77_without_refitting_or_learning_validation_cuts() -> Result<()> {
    let (x, y, split, cfg) = fixture();
    let a = cfg.fit_with_auc_validation(&x, &y, None, &split)?;
    let train = x.select(Axis(0), &split.train);
    let labels = y.select(Axis(0), &split.train);
    let test = x.select(Axis(0), &split.test);
    let held = y.select(Axis(0), &split.test);
    let plain = cfg.fit(&train, &labels)?;
    assert_eq!(plain.bin_thresholds(), a.model.bin_thresholds());
    assert_eq!(plain.baseline(), a.model.baseline());
    assert_eq!(plain.train_loss, a.model.train_loss);
    assert_eq!(plain.predict_proba(&test)?, a.model.predict_proba(&test)?);
    assert_eq!(a.model.classes(), &[3, 41]);
    assert_eq!((a.best_stage, a.stopping_stage), (77, 80));
    assert!((a.best_auc - 0.870472577).abs() < 1e-8);
    let losses = a.model.validation_loss.as_ref().unwrap();
    let minimum = (1..losses.len())
        .min_by(|&i, &j| losses[i].total_cmp(&losses[j]))
        .unwrap();
    assert_eq!(minimum, 51);
    assert!((losses[minimum] - 0.400753240).abs() < 1e-8);
    assert!((a.validation_auc[minimum] - 0.866390709).abs() < 1e-8);
    assert!((losses[a.best_stage] - 0.402519017).abs() < 1e-8);
    assert!((losses[80] - 0.405682323).abs() < 1e-8);
    assert!((a.validation_auc[80] - 0.869092791).abs() < 1e-8);
    assert_eq!(a.validation_auc[0], 0.5);
    for (i, proba) in plain.staged_predict_proba(test.clone())?.enumerate() {
        assert_eq!(
            a.validation_auc[i + 1],
            roc_auc_score(&held, &proba.column(1).to_owned())?
        );
        if i + 1 == a.best_stage {
            assert_eq!(a.predict_proba(&test)?, proba);
            let refit = cfg.with_max_iter(i + 1).fit(&train, &labels)?;
            assert_eq!(refit.predict_proba(&test)?, proba);
        }
    }
    assert!(a.model.predict_proba_at(&test, 81).is_err());
    assert_eq!(
        a.model.predict_proba_at(&test, 0)?.row(0),
        a.model.predict_proba_at(&test, 0)?.row(1)
    );
    Ok(())
}

#[test]
fn changing_validation_and_omitted_sites_leaves_the_trained_trees_alone() -> Result<()> {
    let (mut x, mut y, _, cfg) = fixture();
    let split = Split {
        train: (0..x.nrows()).filter(|&i| i % 4 < 2).collect(),
        test: (0..x.nrows()).filter(|&i| i % 4 == 2).collect(),
    };
    let cfg = cfg.with_max_iter(10);
    let fit = cfg.fit_with_auc_validation(&x, &y, None, &split)?;
    let train = x.select(Axis(0), &split.train);
    for i in 0..x.nrows() {
        match i % 4 {
            2 => {
                x.row_mut(i).fill(f64::NAN);
                y[i] = if y[i] == 3 { 41 } else { 3 };
            }
            3 => {
                x.row_mut(i).fill(1e30);
                y[i] = 99;
            }
            _ => {}
        }
    }
    let changed = cfg.fit_with_auc_validation(&x, &y, None, &split)?;
    assert_eq!(fit.model.baseline(), changed.model.baseline());
    assert_eq!(fit.model.bin_thresholds(), changed.model.bin_thresholds());
    assert_eq!(fit.model.train_loss, changed.model.train_loss);
    assert_eq!(
        fit.model.predict_proba(&train)?,
        changed.model.predict_proba(&train)?
    );
    assert_eq!(changed.validation_auc, vec![0.5; 11]);
    Ok(())
}

#[test]
fn patience_matches_a_manual_weighted_replay() -> Result<()> {
    let (x, y, split, mut cfg) = fixture();
    let w = Vector::from_shape_fn(y.len(), |i| (i % 5) as f64);
    let all = cfg.fit_with_auc_validation(&x, &y, Some(&w), &split)?;
    let patience = 6;
    cfg.options.early_stopping = Some(true);
    cfg.options.n_iter_no_change = patience;
    let a = cfg.fit_with_auc_validation(&x, &y, Some(&w), &split)?;
    let mut history = vec![0.5];
    let test = x.select(Axis(0), &split.test);
    let labels = y.select(Axis(0), &split.test);
    let weights = w.select(Axis(0), &split.test);
    for p in all.model.staged_predict_proba(test)? {
        history.push(roc_auc_score_with_sample_weight(
            &labels,
            &p.column(1).to_owned(),
            &weights,
        )?);
        if history.len() > patience {
            let j = history.len() - 1 - patience;
            if history[j + 1..]
                .iter()
                .all(|&v| v <= history[j] + cfg.options.tol)
            {
                break;
            }
        }
    }
    assert_eq!(a.validation_auc, history);
    assert_eq!(a.stopping_stage, history.len() - 1);
    assert!(a.best_stage < a.stopping_stage && a.model.stopped_early);
    Ok(())
}

#[test]
fn ties_and_invalid_partitions() -> Result<()> {
    let x = Matrix::zeros((6, 2));
    let y = array![2, 5, 2, 5, 2, 5];
    let split = Split {
        train: vec![0, 1, 2, 3],
        test: vec![4, 5],
    };
    let cfg = HistGradientBoostingClassifier::new()
        .with_max_iter(8)
        .with_early_stopping(true)
        .with_n_iter_no_change(2)
        .with_tol(0.);
    let selected = cfg.fit_with_auc_validation(&x, &y, None, &split)?;
    assert_eq!((selected.best_stage, selected.stopping_stage), (1, 2));
    for labels in [
        array![1, 1, 1, 1, 1, 2],
        array![2, 3, 4, 3, 2, 3],
        array![2, 5, 2, 5, 2, 2],
        array![1, 2],
    ] {
        assert!(
            cfg.fit_with_auc_validation(&x, &labels, None, &split)
                .is_err()
        );
    }
    for w in [
        array![1., 1., 1., 1., 1., 0.],
        array![1., 0., 1., 0., 1., 1.],
        array![1.],
    ] {
        assert!(
            cfg.fit_with_auc_validation(&x, &y, Some(&w), &split)
                .is_err()
        );
    }
    for test in [vec![], vec![1, 4], vec![5, 6]] {
        let bad = Split {
            train: split.train.clone(),
            test,
        };
        assert!(cfg.fit_with_auc_validation(&x, &y, None, &bad).is_err());
    }
    Ok(())
}
