use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    metrics::roc_auc_score,
    model_selection::Split,
    multiclass::ClassifierModel,
    neighbors::KNeighborsClassifier,
    semi_supervised::{
        Source::{Pool, Reference},
        SourceRanking,
    },
};
use std::cell::RefCell;

fn folds(by: impl Fn(usize) -> usize) -> Vec<Split> {
    (0..2)
        .map(|k| {
            let (test, train) = (0..16).partition(|&i| by(i) == k);
            Split { train, test }
        })
        .collect()
}

#[test]
fn repeated_items_invert_source_ranking() -> Result<()> {
    let x = Matrix::from_shape_fn((16, 1), |(i, _)| {
        10. * (i / 4) as f64 + 0.2 * (i / 2 % 2) as f64 + 0.01 * (i % 2) as f64
    });
    let y = Labels::from_shape_fn(16, |i| [0, 1, 0, 1, 1, 0, 1, 0][i / 2]);
    let source: Vec<_> = y.iter().map(|&v| [Pool, Reference][v]).collect();
    let groups: Vec<_> = (0..16).map(|i| i / 2).collect();
    let knn = KNeighborsClassifier::new().with_n_neighbors(1);
    let training = knn.fit(&x, &y)?.predict_proba(&x)?.column(1).to_owned();
    assert_eq!(roc_auc_score(&y, &training)?, 1.);
    let compare = |plan: &[Split]| -> Result<Vector> {
        let mut scores = Vector::zeros(16);
        for fold in plan {
            let model = knn.fit(
                &x.select(Axis(0), &fold.train),
                &y.select(Axis(0), &fold.train),
            )?;
            let p = model.predict_proba(&x.select(Axis(0), &fold.test))?;
            for (i, &row) in fold.test.iter().enumerate() {
                scores[row] = p[[i, 1]];
            }
        }
        Ok(scores)
    };
    let leaky = folds(|i| i % 2);
    assert_eq!(roc_auc_score(&y, &compare(&leaky)?)?, 1.);
    assert!(
        SourceRanking::default()
            .cross_fit(&x, &source, &groups, &leaky, &knn)
            .is_err()
    );
    let plan = folds(|i| groups[i] % 2);
    let expected = compare(&plan)?;
    assert_eq!(roc_auc_score(&y, &expected)?, 0.);
    for columns in [[Pool, Reference], [Reference, Pool]] {
        let cfg = SourceRanking {
            columns,
            repetitions: 3,
            ..Default::default()
        };
        let result = cfg.cross_fit(&x, &source, &groups, &plan, &knn)?;
        assert_eq!(result.votes, [3; 16]);
        assert_eq!(
            result.scores,
            expected.iter().copied().map(Some).collect::<Vec<_>>()
        );
        assert!(
            result
                .fits
                .iter()
                .all(|f| f.reference == 4 && f.sampled_pool == 4 && f.excluded_siblings == 0)
        );
    }
    Ok(())
}

struct Fixed([f64; 2]);
impl ClassifierModel for Fixed {
    fn predict(&self, _: &Matrix) -> Result<Labels> {
        unreachable!()
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(Matrix::from_shape_fn((x.nrows(), 2), |(_, j)| self.0[j]))
    }
}

#[test]
fn group_exclusion_precedes_sampling_and_uncovered_stays_missing() -> Result<()> {
    let x = Matrix::from_shape_fn((9, 1), |(i, _)| i as f64);
    let source = [
        Reference, Pool, Pool, Pool, Pool, Reference, Pool, Reference, Pool,
    ];
    let groups = [5, 5, 6, 7, 8, 9, 10, 10, 10];
    let splits = [
        Split {
            train: vec![0, 1, 2, 3, 4, 5, 6],
            test: vec![8, 7],
        },
        Split {
            train: vec![1, 2, 3, 4, 5],
            test: vec![0],
        },
    ];
    let samples = RefCell::new(Vec::new());
    let train = |x: &Matrix, y: &Labels| {
        assert!(
            x.column(0)
                .iter()
                .zip(y)
                .all(|(&id, &label)| source[id as usize] == [Pool, Reference][label])
        );
        samples.borrow_mut().push(x.column(0).to_vec());
        Ok(Fixed([0.5, 0.5]))
    };
    let cfg = SourceRanking {
        repetitions: 8,
        seed: 91,
        pool_cap: Some(2),
        ..Default::default()
    };
    let run = || cfg.cross_fit(&x, &source, &groups, &splits, &train);
    let scores = run()?;
    let first = samples.take();
    assert_eq!(scores, run()?);
    assert_eq!(first, samples.take());
    assert!(first[..8].windows(2).any(|w| w[0] != w[1]));
    for (fit, training) in scores.fits.iter().zip(&first) {
        assert_eq!(fit.excluded_siblings, 1);
        assert_eq!(fit.available_pool, [4, 3][fit.split]);
        assert_eq!(fit.sampled_pool, 2);
        for &test in &splits[fit.split].test {
            assert!(training.iter().all(|&i| groups[i as usize] != groups[test]));
        }
    }
    assert_eq!(scores.votes, [8, 0, 0, 0, 0, 0, 0, 8, 8]);
    for (s, n) in scores.scores.iter().zip(scores.votes) {
        assert_eq!(*s, (n > 0).then_some(0.5));
    }
    Ok(())
}

#[test]
fn average_only_predictions_for_the_held_out_row() -> Result<()> {
    let x = array![[1.], [2.], [3.], [4.], [5.]];
    let splits = [
        Split {
            train: vec![0, 1],
            test: vec![4, 3],
        },
        Split {
            train: vec![2, 3],
            test: vec![4],
        },
    ];
    let scores = SourceRanking::default().cross_fit(
        &x,
        &[Pool, Reference, Pool, Reference, Pool],
        &[0, 1, 2, 3, 4],
        &splits,
        &|train: &Matrix, _: &Labels| {
            let p = train[[0, 0]] / 4.;
            Ok(Fixed([1. - p, p]))
        },
    )?;
    assert_eq!(scores.votes, [0, 0, 0, 1, 2]);
    assert_eq!(scores.scores, [None, None, None, Some(0.25), Some(0.5)]);
    Ok(())
}

#[test]
fn invalid_sources_folds_and_responses() {
    let x = array![[0.], [1.], [2.]];
    let check = |ranking: SourceRanking, train: Vec<usize>, p| {
        let split = Split {
            train,
            test: vec![2],
        };
        assert!(
            ranking
                .cross_fit(
                    &x,
                    &[Pool, Reference, Pool],
                    &[1, 2, 3],
                    &[split],
                    &|_: &Matrix, _: &Labels| Ok(Fixed(p))
                )
                .is_err()
        );
    };
    for p in [[f64::NAN, 1.], [0., f64::INFINITY], [0., 0.], [-0.1, 1.1]] {
        check(SourceRanking::default(), vec![0, 1], p);
    }
    for train in [vec![0], vec![1, 1, 0], vec![1, 2, 0], vec![0, 3]] {
        check(SourceRanking::default(), train, [0., 1.]);
    }
    for invalid in [
        SourceRanking {
            pool_cap: Some(0),
            ..Default::default()
        },
        SourceRanking {
            repetitions: 0,
            ..Default::default()
        },
        SourceRanking {
            repetitions: usize::MAX,
            ..Default::default()
        },
        SourceRanking {
            columns: [Pool, Pool],
            ..Default::default()
        },
    ] {
        check(invalid, vec![0, 1], [0., 1.]);
    }
}
