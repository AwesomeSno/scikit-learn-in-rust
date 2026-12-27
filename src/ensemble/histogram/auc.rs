use super::{FittedHistGradientBoostingClassifier, HistGradientBoostingClassifier, Target, train};
use crate::{
    Axis, Labels, Matrix, Result, Vector,
    logit::binary_log_probabilities,
    metrics::{roc_auc_score, roc_auc_score_with_sample_weight},
    model_selection::{Split, validate_partitions},
    sample_weight::{self, Rules},
};

/// Validation AUC is maximized. The fitted model retains every iteration
/// through the stop, so callers can also inspect and use other prefixes.
#[derive(Debug)]
pub struct HistAucSelection {
    pub model: FittedHistGradientBoostingClassifier,
    /// Includes the constant initial prediction at index zero.
    pub validation_auc: Vec<f64>,
    /// Earliest maximizer among fitted stages 1 through `stopping_stage`.
    pub best_stage: usize,
    pub best_auc: f64,
    pub stopping_stage: usize,
}

impl HistAucSelection {
    /// Reuse the selected trees without a refit.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.model.predict_proba_at(x, self.best_stage)
    }
}

pub(super) struct Monitor<'a> {
    pub split: &'a Split,
    labels: Labels,
    weights: Option<Vector>,
    history: Vec<f64>,
}

impl Monitor<'_> {
    pub fn record(&mut self, raw: &Matrix) -> Result<&[f64]> {
        // The same probability and tie rounding as staged_predict_proba.
        let scores = Vector::from_iter(
            self.split
                .test
                .iter()
                .map(|&i| binary_log_probabilities(raw[[i, 0]])[1].exp()),
        );
        let score = match &self.weights {
            Some(w) => roc_auc_score_with_sample_weight(&self.labels, &scores, w)?,
            None => roc_auc_score(&self.labels, &scores)?,
        };
        self.history.push(score);
        Ok(&self.history)
    }
}

impl HistGradientBoostingClassifier {
    /// Fit only `split.train` and maximize ROC AUC for the larger binary
    /// label on `split.test`. Both classes need positive weight on each
    /// side. The explicit split replaces `validation_fraction`; gaps are
    /// allowed. Loss and AUC histories include the baseline at index 0.
    ///
    /// `early_stopping` follows the usual setting. Stop if no score in the
    /// last `n_iter_no_change` stages exceeds the preceding score by **more**
    /// than `tol`. The tolerance affects patience only. Exact ties for the
    /// highest observed AUC retain the first fitted stage.
    pub fn fit_with_auc_validation(
        &self,
        x: &Matrix,
        y: &Labels,
        weights: Option<&Vector>,
        split: &Split,
    ) -> Result<HistAucSelection> {
        if y.len() != x.nrows() {
            return Err("expected one label per sample");
        }
        validate_partitions(y.len(), std::slice::from_ref(split))?;
        sample_weight::check(weights, y.len(), Rules::FINITE_MASS)?;
        let mut classes = y.select(Axis(0), &split.train).to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() != 2 {
            return Err("ROC AUC monitoring requires exactly two training classes");
        }
        for rows in [&split.train, &split.test] {
            let mut present = [false; 2];
            for &i in rows {
                let class = classes
                    .binary_search(&y[i])
                    .map_err(|_| "validation label absent from training")?;
                present[class] |= super::weight(weights, i) > 0.;
            }
            if present.contains(&false) {
                return Err(
                    "ROC AUC requires positive mass in both classes on both sides of the split",
                );
            }
        }
        let mut monitor = Monitor {
            split,
            labels: y.select(Axis(0), &split.test),
            weights: weights.map(|w| w.select(Axis(0), &split.test)),
            history: vec![0.5],
        };
        let codes = y.mapv(|v| usize::from(v == classes[1]));
        let model = train(
            x,
            Target::Classes(&codes, 2),
            weights,
            self.options,
            self.options.seeds()?,
            Some(&mut monitor),
        )?;
        let validation_auc = monitor.history;
        let stopping_stage = model.n_iter();
        let mut best_stage = 1;
        for stage in 2..=stopping_stage {
            if validation_auc[stage] > validation_auc[best_stage] {
                best_stage = stage;
            }
        }
        Ok(HistAucSelection {
            model: FittedHistGradientBoostingClassifier { model, classes },
            best_stage,
            best_auc: validation_auc[best_stage],
            stopping_stage,
            validation_auc,
        })
    }
}
