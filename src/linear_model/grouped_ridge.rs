use super::{LinearModel, Ridge};
use crate::{Axis, Matrix, Result, Vector, supervised};
use std::collections::BTreeMap;

/// Generalized least squares with known, independent group intercept errors.
///
/// Within a group the covariance is `residual_variance * I + shared_variance * 11ᵀ`.
/// Minimize the sum of precision-weighted squared residuals plus `alpha * ||coef||²`
/// once, with a free population intercept. At zero penalty the dense SVD returns
/// the minimum-norm slopes at its numerical rank. No variance estimation or
/// group-specific prediction offsets are performed.
///
/// ```
/// use sklearn_rust::{array, linear_model::GroupedRidge};
/// let gls = GroupedRidge { alpha: 1., residual_variance: 1., shared_variance: 1. };
/// let model = gls.fit(&array![[0.],[1.],[2.],[3.]], &array![0.,1.,5.,6.], &[0,0,1,1])?;
/// assert!((model.predict_one(&[4.])? - 6.25).abs() < 1e-12);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GroupedRidge {
    pub alpha: f64,
    pub residual_variance: f64,
    pub shared_variance: f64,
}

impl GroupedRidge {
    /// Rows may be interleaved; group keys need not be consecutive. The working
    /// design has one deviation row per reading and one mean row per group.
    /// The returned [`LinearModel`] can predict without group membership.
    pub fn fit(&self, x: &Matrix, y: &Vector, groups: &[usize]) -> Result<LinearModel> {
        supervised(x, y)?;
        if groups.len() != y.len() {
            return Err("expected one group per reading");
        }
        if !self.residual_variance.is_finite()
            || self.residual_variance <= 0.
            || !self.shared_variance.is_finite()
            || self.shared_variance < 0.
            || !self.alpha.is_finite()
            || self.alpha < 0.
        {
            return Err(
                "expected positive residual variance and nonnegative shared variance and penalty, all finite",
            );
        }
        let mut by_group = BTreeMap::<usize, Vec<usize>>::new();
        for (i, &group) in groups.iter().enumerate() {
            by_group.entry(group).or_default().push(i);
        }
        let (n, p) = x.dim();
        let residual = self.residual_variance.sqrt();
        let shared = self.shared_variance.sqrt();
        // sqrt(m / (residual_variance + m * shared_variance)), without
        // forming a potentially overflowing product or reciprocal variance.
        let roots: Vec<_> = by_group
            .values()
            .map(|ids| (residual / (ids.len() as f64).sqrt()).hypot(shared).recip())
            .collect();
        let largest = roots.iter().copied().fold(0., f64::max);
        let weights: Vec<_> = roots.iter().map(|r| (r / largest).powi(2)).collect();
        let mass = weights.iter().sum::<f64>();
        let mut design = Matrix::zeros((n + roots.len(), p));
        let mut target = Vector::zeros(design.nrows());
        let mut centers = Vector::zeros(p);
        // Subtract an observed value *before* averaging. A half-unit offset
        // at 2^52 cannot be stored in an absolute f64 mean.
        let transform = |values: ndarray::ArrayView1<'_, f64>,
                         mut out: ndarray::ArrayViewMut1<'_, f64>| {
            let mut center = 0.;
            for (g, ids) in by_group.values().enumerate() {
                let origin = values[ids[0]];
                let mut delta = 0.;
                for (j, &i) in ids.iter().enumerate() {
                    delta += ((values[i] - origin) - delta) / (j + 1) as f64;
                }
                for &i in ids {
                    out[i] = ((values[i] - origin) - delta) / residual;
                }
                out[n + g] = (origin - values[0]) + delta;
                center += (weights[g] / mass) * out[n + g];
            }
            for (g, root) in roots.iter().enumerate() {
                out[n + g] = (out[n + g] - center) * root;
            }
            center
        };
        for (j, col) in x.columns().into_iter().enumerate() {
            centers[j] = transform(col, design.column_mut(j));
        }
        let offset = transform(y.view(), target.view_mut());
        let mut model = Ridge { alpha: self.alpha }
            .solve(&design, target.view().insert_axis(Axis(1)), None, false)?
            .single();
        model.intercept = (y[0] - x.row(0).dot(&model.coef)) + (offset - centers.dot(&model.coef));
        if !model.intercept.is_finite() || model.coef.iter().any(|v| !v.is_finite()) {
            return Err("grouped ridge solution overflow");
        }
        Ok(model)
    }
}
