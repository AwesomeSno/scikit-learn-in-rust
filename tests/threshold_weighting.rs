use sklearn_rust::{
    Labels, Matrix, Result, Vector, array,
    metrics::{accuracy_score, f1_score},
    model_selection::{Direction, Split, ThresholdAveraging, TunedThresholdClassifierCV},
};
use std::cell::Cell;

fn example() -> (Matrix, Labels, Vec<Split>) {
    let x = array![
        [0.6],
        [0.1],
        [0.6],
        [0.6],
        [0.6],
        [0.1],
        [0.1],
        [0.1],
        [0.9],
        [0.9],
        [0.9],
        [0.9]
    ];
    let y = array![1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
    let folds = vec![
        Split {
            train: (2..12).collect(),
            test: vec![0, 1],
        },
        Split {
            train: vec![0, 1],
            test: (2..12).collect(),
        },
    ];
    (x, y, folds)
}

#[test]
fn unequal_folds_select_by_appearances_with_one_fit_per_fold() -> Result<()> {
    let (x, y, folds) = example();
    let calls = Cell::new(0);
    let fit = |_: &Matrix, _: &Labels| {
        calls.set(calls.get() + 1);
        Ok(())
    };
    let response = |_: &(), test: &Matrix| Ok(test.column(0).to_owned());
    for grid in [vec![0.5, 0.7], vec![0.7, 0.5]] {
        let cfg = TunedThresholdClassifierCV::new(grid, Direction::Maximize, folds.clone());
        calls.set(0);
        let equal = cfg.fit(&x, &y, fit, response, accuracy_score)?;
        assert_eq!(equal.best_threshold(), 0.5);
        assert_eq!(calls.get(), 3);
        calls.set(0);
        let weighted = cfg.fit_with_averaging(
            &x,
            &y,
            fit,
            response,
            accuracy_score,
            ThresholdAveraging::ValidationSize,
        )?;
        assert_eq!(calls.get(), 3);
        assert_eq!(weighted.best_threshold(), 0.7);
        assert_eq!(weighted.validation_counts, [2, 10]);
        assert_eq!(weighted.best_score(), 11. / 12.);
        assert_eq!(
            weighted.candidates[weighted.best_index].fold_scores,
            [0.5, 1.]
        );
        assert_eq!(weighted.candidates[weighted.best_index].mean_score, 0.75);
        assert_eq!(weighted.averaging, ThresholdAveraging::ValidationSize);
        let mut minimize = TunedThresholdClassifierCV::new(
            cfg.thresholds.clone(),
            Direction::Minimize,
            folds.clone(),
        );
        minimize.pos_label = Some(0);
        let inverted = minimize.fit_with_averaging(
            &x,
            &y,
            fit,
            response,
            accuracy_score,
            ThresholdAveraging::ValidationSize,
        )?;
        assert_eq!(inverted.best_threshold(), 0.7);
        assert_eq!(inverted.best_score(), 1. / 12.);
        let huge = cfg.fit_with_averaging(
            &x,
            &y,
            fit,
            response,
            |_, _| Ok(f64::MAX),
            ThresholdAveraging::ValidationSize,
        )?;
        assert_eq!(huge.best_score(), f64::MAX);
        assert_eq!(huge.best_index, 0);
        let f1 = cfg.fit_with_averaging(
            &x,
            &y,
            fit,
            response,
            |a, b| f1_score(a, b, 1),
            ThresholdAveraging::ValidationSize,
        )?;
        assert!((f1.best_score() - f1_score(&y, &f1.predict(&x)?, 1)?).abs() > 1e-3);
    }
    Ok(())
}

#[test]
fn repeated_validation_counts_appearances_and_equal_sizes_keep_first_tie() -> Result<()> {
    let (x, y, mut folds) = example();
    folds[1] = folds[0].clone();
    let response = |_: &(), t: &Matrix| Ok(&t.column(0) - 0.5);
    let fit = |_: &Matrix, _: &Labels| Ok(());
    for grid in [vec![-1., -2.], vec![-2., -1.]] {
        let mut cfg = TunedThresholdClassifierCV::new(grid, Direction::Minimize, folds.clone());
        cfg.pos_label = Some(0);
        let plain = cfg.fit(&x, &y, fit, response, accuracy_score)?;
        let mode = ThresholdAveraging::ValidationSize;
        let weighted = cfg.fit_with_averaging(&x, &y, fit, response, accuracy_score, mode)?;
        assert_eq!(weighted.validation_counts, [2, 2]);
        assert_eq!(weighted.best_threshold(), cfg.thresholds[0]);
        assert_eq!(plain.best_score(), weighted.best_score());
        assert!(
            cfg.fit_with_averaging(
                &x,
                &y,
                fit,
                |_, _| Ok(Vector::zeros(1)),
                accuracy_score,
                mode
            )
            .is_err()
        );
        assert!(
            cfg.fit_with_averaging(&x, &y, fit, response, |_, _| Ok(f64::NAN), mode)
                .is_err()
        );
    }
    Ok(())
}
