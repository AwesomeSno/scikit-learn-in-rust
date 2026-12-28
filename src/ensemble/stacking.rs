//! Learn from out-of-fold predictions, then use full-data refits at inference.
use super::{Predictor, SyncTrainer, Trainer};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, classes,
    folds::{Fold, Folds},
    kfold,
    model_selection::{Split, validate_partitions},
    parallel::try_map_bounded,
    stratified_kfold, supervised,
};
use ndarray::s;
use std::{collections::BTreeMap, num::NonZeroUsize};

/// Each base regressor supplies one column to the final estimator.
pub struct StackingRegressor {
    /// Unshuffled `KFold`, as for scikit-learn's integer `cv`.
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

/// One-hot encode hard predictions in sorted class order for each member.
pub struct StackingClassifier {
    /// Unshuffled `StratifiedKFold`, preserving input order within each split.
    pub folds: usize,
    pub base: Vec<Trainer<usize>>,
    pub final_estimator: Trainer<usize>,
}

/// The fitted base models and the estimator trained on their held-out features.
pub struct Stack<T> {
    models: Vec<Predictor<T>>,
    meta: Predictor<T>,
    width: usize,
    encoding: Encoding<T>,
}

struct Encoding<T> {
    columns: usize,
    block: Box<dyn Fn(Array1<T>) -> Result<Matrix> + Send + Sync>,
}

impl<T> Encoding<T> {
    fn predict(&self, model: &Predictor<T>, x: &Matrix) -> Result<Matrix> {
        let predictions = model(x)?;
        if predictions.len() != x.nrows() {
            return Err("base estimator returned wrong row count");
        }
        (self.block)(predictions)
    }

    fn held_out(
        &self,
        fold: &Fold<T>,
        train: &impl Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>>,
    ) -> Result<Matrix> {
        let model = train(&fold.train, &fold.targets)?;
        self.predict(&model, &fold.test)
    }
}

impl<T> Stack<T> {
    /// Features from the full-data refits, in base estimator order. Even on
    /// training rows these differ from the out-of-fold features used to fit
    /// the final estimator.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_bounded(x, NonZeroUsize::MIN)
    }

    /// Evaluate independent base models in batches. The cap includes completed
    /// blocks waiting for earlier models; columns stay in base estimator order.
    /// Choose this separately from the training width, even after a serial fit.
    pub fn transform_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Matrix> {
        check(x, self.width)?;
        let cols = self.encoding.columns;
        let mut out = Matrix::zeros((x.nrows(), cols * self.models.len()));
        if width.get() == 1 {
            for (mut dest, model) in out.axis_chunks_iter_mut(Axis(1), cols).zip(&self.models) {
                dest.assign(&self.encoding.predict(model, x)?);
            }
        } else {
            try_map_bounded(
                self.models.len(),
                width,
                |j| self.encoding.predict(&self.models[j], x),
                |j, block| {
                    out.slice_mut(s![.., j * cols..(j + 1) * cols])
                        .assign(&block)
                },
            )?;
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Array1<T>> {
        self.predict_bounded(x, NonZeroUsize::MIN)
    }

    /// Use [`Self::transform_bounded`] and apply the final estimator once.
    pub fn predict_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Array1<T>> {
        let predictions = (self.meta)(&self.transform_bounded(x, width)?)?;
        if predictions.len() != x.nrows() {
            return Err("final estimator returned wrong row count");
        }
        Ok(predictions)
    }
}

enum Members<'a, T> {
    Serial(&'a [Trainer<T>]),
    Bounded(&'a [SyncTrainer<T>], NonZeroUsize),
}

enum Cv<'a> {
    Count(usize),
    Splits(&'a [Split], Option<&'a [usize]>),
}

enum Plan<'a> {
    Generated(Folds),
    Explicit(&'a [Split]),
}

impl<'a> Cv<'a> {
    fn plan(self, rows: usize, labels: Option<&Labels>) -> Result<Plan<'a>> {
        let (splits, groups) = match self {
            Self::Count(k) => {
                return Ok(Plan::Generated(match labels {
                    Some(y) => stratified_kfold(y, k)?,
                    None => kfold(rows, k)?,
                }));
            }
            Self::Splits(splits, groups) => (splits, groups),
        };
        validate_partitions(rows, splits)?;
        if groups.is_some_and(|keys| keys.len() != rows) {
            return Err("expected one group per row");
        }
        // With complementary training sets, group isolation is equivalent
        // to every row of a group belonging to the same test fold.
        let mut held = vec![false; rows];
        let mut owner = BTreeMap::new();
        for (fold, split) in splits.iter().enumerate() {
            if split.train.len() + split.test.len() != rows {
                return Err("stacking requires complementary training and test rows");
            }
            for &i in &split.test {
                if std::mem::replace(&mut held[i], true) {
                    return Err("repeated held-out row in stacking splits");
                }
                if let Some(keys) = groups
                    && *owner.entry(keys[i]).or_insert(fold) != fold
                {
                    return Err("group appears in both training and test rows");
                }
            }
        }
        if held.contains(&false) {
            return Err("missing held-out row in stacking splits");
        }
        Ok(Plan::Explicit(splits))
    }
}

impl Plan<'_> {
    fn visit<T: Clone>(
        &self,
        x: &Matrix,
        y: &Array1<T>,
        mut visit: impl FnMut(&Fold<T>) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Generated(folds) => folds.visit(x, y, visit),
            Self::Explicit(splits) => {
                for split in *splits {
                    visit(&Fold::indexed(x, y, split))?;
                }
                Ok(())
            }
        }
    }
}

fn stack<T: Clone + Sync>(
    x: &Matrix,
    y: &Array1<T>,
    splits: Plan<'_>,
    members: Members<'_, T>,
    meta: &Trainer<T>,
    encoding: Encoding<T>,
) -> Result<Stack<T>> {
    let count = match members {
        Members::Serial(base) => base.len(),
        Members::Bounded(base, _) => base.len(),
    };
    if count == 0 {
        return Err("empty ensemble");
    }
    let cols = encoding.columns;
    let mut z = Matrix::zeros((x.nrows(), cols * count));
    let mut place = |j: usize, test: &[usize], block: Matrix| {
        for ((r, c), &v) in block.indexed_iter() {
            z[[test[r], j * cols + c]] = v;
        }
    };
    let mut models = Vec::with_capacity(count);
    match members {
        Members::Serial(base) => {
            // Serial trainers can share local state. Keep their original call order.
            for (j, train) in base.iter().enumerate() {
                splits.visit(x, y, |fold| {
                    place(j, &fold.indices, encoding.held_out(fold, train)?);
                    Ok(())
                })?;
                models.push(train(x, y)?);
            }
        }
        Members::Bounded(base, width) => {
            splits.visit(x, y, |fold| {
                try_map_bounded(
                    count,
                    width,
                    |j| encoding.held_out(fold, &base[j]),
                    |j, block| place(j, &fold.indices, block),
                )
            })?;
            try_map_bounded(
                count,
                width,
                |j| base[j](x, y),
                |_, model| models.push(model),
            )?;
        }
    }
    Ok(Stack {
        models,
        meta: meta(&z, y)?,
        width: x.ncols(),
        encoding,
    })
}

impl StackingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<Stack<f64>> {
        Self::train(
            Cv::Count(self.folds),
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Use explicit folds instead of `self.folds`. Each split must partition
    /// all rows, and each row must be held out exactly once. With `groups`,
    /// each group must be held out together. All checks precede training.
    /// Trainers see the supplied index order; the final estimator sees input
    /// order. For nested validation build new splits on each outer training set.
    ///
    /// ```
    /// use sklearn_rust::{array, ensemble::{StackingRegressor, regressor_trainer},
    ///     linear_model::Ridge, model_selection::group_k_fold};
    /// let groups = [7, 8, 9, 7, 8, 9];
    /// let x = array![[0.], [1.], [2.], [0.], [1.], [2.]];
    /// let y = array![0., 1., 4., 0., 1., 4.];
    /// let stack = StackingRegressor {
    ///     folds: 5,
    ///     base: vec![regressor_trainer(Ridge::new(1.))],
    ///     final_estimator: regressor_trainer(Ridge::new(1.)),
    /// };
    /// let splits = group_k_fold(&groups, 3, 71)?;
    /// let model = stack.fit_with_splits(&x, &y, &splits, Some(&groups))?;
    /// assert_eq!(model.predict(&array![[3.]])?.len(), 1);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_splits(
        &self,
        x: &Matrix,
        y: &Vector,
        splits: &[Split],
        groups: Option<&[usize]>,
    ) -> Result<Stack<f64>> {
        Self::train(
            Cv::Splits(splits, groups),
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Share one split across independent trainers. Fit at most `parallel_fits`
    /// members at a time, visiting folds in order and doing full-data refits
    /// last. Within a batch, the lowest failing member determines the error.
    /// The final estimator runs once on the caller's thread.
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<f64>],
        final_estimator: &Trainer<f64>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        Self::train(
            Cv::Count(folds),
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    /// Combine the partition checks of [`Self::fit_with_splits`] with the
    /// shared fold buffers and ordered errors of [`Self::fit_bounded`].
    pub fn fit_bounded_with_splits(
        splits: &[Split],
        groups: Option<&[usize]>,
        base: &[SyncTrainer<f64>],
        final_estimator: &Trainer<f64>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        Self::train(
            Cv::Splits(splits, groups),
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        cv: Cv<'_>,
        members: Members<'_, f64>,
        meta: &Trainer<f64>,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        supervised(x, y)?;
        let encoding = Encoding {
            columns: 1,
            block: Box::new(|pred: Vector| Ok(pred.insert_axis(Axis(1)))),
        };
        stack(x, y, cv.plan(x.nrows(), None)?, members, meta, encoding)
    }
}

impl StackingClassifier {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Stack<usize>> {
        Self::train(
            Cv::Count(self.folds),
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Override `self.folds` as in [`StackingRegressor::fit_with_splits`].
    /// Hard votes always use the sorted classes of the entire input. A class
    /// absent from a training fold keeps its column. Base estimators unable
    /// to fit the remaining classes return their usual error.
    pub fn fit_with_splits(
        &self,
        x: &Matrix,
        y: &Labels,
        splits: &[Split],
        groups: Option<&[usize]>,
    ) -> Result<Stack<usize>> {
        Self::train(
            Cv::Splits(splits, groups),
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Bound independent member fits as in [`StackingRegressor::fit_bounded`].
    /// Uses the same one-hot blocks and stable class order as [`Self::fit`].
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<usize>],
        final_estimator: &Trainer<usize>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        Self::train(
            Cv::Count(folds),
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    /// Fit on [`Self::fit_with_splits`] partitions with the same member cap
    /// and error order as [`Self::fit_bounded`].
    pub fn fit_bounded_with_splits(
        splits: &[Split],
        groups: Option<&[usize]>,
        base: &[SyncTrainer<usize>],
        final_estimator: &Trainer<usize>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        Self::train(
            Cv::Splits(splits, groups),
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        cv: Cv<'_>,
        members: Members<'_, usize>,
        meta: &Trainer<usize>,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        let labels = classes(x, y)?;
        let encoding = Encoding {
            columns: labels.len(),
            block: Box::new(move |pred: Labels| {
                let mut block = Matrix::zeros((pred.len(), labels.len()));
                for (i, v) in pred.iter().enumerate() {
                    let j = labels
                        .binary_search(v)
                        .map_err(|_| "unknown class prediction")?;
                    block[[i, j]] = 1.;
                }
                Ok(block)
            }),
        };
        stack(x, y, cv.plan(x.nrows(), Some(y))?, members, meta, encoding)
    }
}
