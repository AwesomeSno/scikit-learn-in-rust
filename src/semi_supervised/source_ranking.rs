use crate::{
    Axis, Labels, Matrix, Result, check,
    model_selection::{Split, validate_partitions},
    mt19937::Mt19937,
    multiclass::{Classifier, probabilities},
};
use std::collections::BTreeSet;

/// Observed provenance, independent of the unobserved class in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Reference,
    Pool,
}

/// Counts are rows. Sampling follows exclusion of **all** evaluation groups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFit {
    pub repetition: usize,
    pub split: usize,
    pub excluded_siblings: usize,
    pub reference: usize,
    pub available_pool: usize,
    pub sampled_pool: usize,
    pub evaluated: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceScores {
    /// Mean held-out reference vote in original row order. Uncovered rows
    /// have `None`, including rows absent from all evaluation folds.
    pub scores: Vec<Option<f64>>,
    pub votes: Vec<usize>,
    pub fits: Vec<SourceFit>,
}

/// Rank rows by reference versus mixture origin. These scores depend on
/// sampling fractions; they are not calibrated probabilities of a hidden
/// positive class. Each call returns out-of-fold scores only. Fit a separate
/// model on the chosen training population to score genuinely new rows.
///
/// ```
/// use sklearn_rust::{array, model_selection::group_k_fold,
///     neighbors::KNeighborsClassifier, semi_supervised::{Source::*, SourceRanking}};
/// let groups = [10,10,20,20];
/// let folds = group_k_fold(&groups, 2, 42)?;
/// let model = KNeighborsClassifier::new().with_n_neighbors(1);
/// let result = SourceRanking::default().cross_fit(&array![[0.],[1.],[0.],[1.]],
///     &[Reference,Pool,Reference,Pool], &groups, &folds, &model)?;
/// assert_eq!(result.scores, [Some(1.), Some(0.), Some(1.), Some(0.)]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct SourceRanking {
    /// Repeat the supplied splits, resampling eligible pool rows each time.
    pub repetitions: usize,
    pub seed: u32,
    /// Maximum number of pool rows per fit, sampled without replacement.
    pub pool_cap: Option<usize>,
    /// Entry `i` is encoded as label `i` for the classifier, which returns
    /// probabilities in increasing label order. Default: pool 0, reference 1.
    pub columns: [Source; 2],
}

impl Default for SourceRanking {
    fn default() -> Self {
        Self {
            repetitions: 1,
            seed: 0,
            pool_cap: None,
            columns: [Source::Pool, Source::Reference],
        }
    }
}

impl SourceRanking {
    /// Use [`crate::model_selection::group_k_fold`] or custom splits. A
    /// training sibling of any evaluation row is removed before sampling.
    /// An index explicitly on both sides, a repeated index in a single
    /// partition or a single-source training set is an error. The estimator
    /// must fit fresh preprocessing and a fresh model on each call.
    pub fn cross_fit(
        &self,
        x: &Matrix,
        sources: &[Source],
        groups: &[usize],
        splits: &[Split],
        estimator: &impl Classifier,
    ) -> Result<SourceScores> {
        check(x, x.ncols())?;
        if sources.len() != x.nrows() || groups.len() != x.nrows() {
            return Err("expected one source and group per row");
        }
        if self.columns[0] == self.columns[1] || self.repetitions == 0 || self.pool_cap == Some(0) {
            return Err("expected distinct sources, positive repetitions and a positive pool cap");
        }
        validate_partitions(x.nrows(), splits)?;
        if self.repetitions > (isize::MAX as usize / size_of::<SourceFit>()) / splits.len() {
            return Err("too many source fits");
        }
        let reference_col = usize::from(self.columns[1] == Source::Reference);
        let mut rng = Mt19937::new(self.seed);
        let mut fits = Vec::new();
        let mut means = vec![0.; x.nrows()];
        let mut votes = vec![0; x.nrows()];
        for (split, fold) in splits.iter().enumerate() {
            let held: BTreeSet<_> = fold.test.iter().map(|&i| groups[i]).collect();
            let (reference, pool): (Vec<_>, Vec<_>) = fold
                .train
                .iter()
                .copied()
                .filter(|&i| !held.contains(&groups[i]))
                .partition(|&i| sources[i] == Source::Reference);
            if reference.is_empty() || pool.is_empty() {
                return Err("both sources required after excluding evaluation groups");
            }
            let sampled_pool = self.pool_cap.unwrap_or(pool.len()).min(pool.len());
            let query = x.select(Axis(0), &fold.test);
            for repetition in 0..self.repetitions {
                let mut train = pool.clone();
                if sampled_pool < train.len() {
                    rng.shuffle(&mut train);
                    train.truncate(sampled_pool);
                }
                train.extend_from_slice(&reference);
                train.sort_unstable();
                let labels = Labels::from_iter(
                    train
                        .iter()
                        .map(|&i| usize::from(sources[i] == self.columns[1])),
                );
                let model = estimator.fit(&x.select(Axis(0), &train), &labels)?;
                let p = probabilities(&model, &query, 2)?;
                for (&row, probs) in fold.test.iter().zip(p.rows()) {
                    if (probs.sum() - 1.).abs() > 1e-8 {
                        return Err("source probabilities must sum to one");
                    }
                    votes[row] += 1;
                    means[row] += (probs[reference_col] - means[row]) / votes[row] as f64;
                }
                fits.push(SourceFit {
                    repetition,
                    split,
                    excluded_siblings: fold.train.len() - pool.len() - reference.len(),
                    reference: reference.len(),
                    available_pool: pool.len(),
                    sampled_pool,
                    evaluated: fold.test.len(),
                });
            }
        }
        let scores = means
            .into_iter()
            .zip(&votes)
            .map(|(score, &n)| (n != 0).then_some(score))
            .collect();
        Ok(SourceScores {
            scores,
            votes,
            fits,
        })
    }
}
