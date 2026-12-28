//! Within-group training contrasts and independently centered kernel queries.
use crate::{Matrix, Result, Vector};
use std::collections::HashMap;
use std::hash::Hash;

/// Fitted within-group kernel centering with a global training reference.
///
/// For `H = I - P`, where `P` averages rows within each training group,
/// [`Self::transform_training`] returns `H K H`. A query kernel `R` instead
/// uses `(R - 1 mean_rows(K)) H`; no query group or other query is needed.
/// Every training row, including a singleton, contributes to `mean_rows(K)`.
///
/// Fit and training transformation take O(n²) time, query transformation
/// takes O(mn), and fitted state takes O(n) space. Neither the input kernel
/// nor a dense projector is retained. Matrices returned by the transformations
/// occupy their ordinary dense output space.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GroupKernelCenterer {
    group_index: Vec<usize>,
    column_mean: Vector,
    #[cfg_attr(feature = "serde", serde(skip))]
    group_size: Vec<usize>,
}

impl GroupKernelCenterer {
    /// Fit on a nonempty finite symmetric training Gram matrix and one group
    /// key per row. Keys need only support equality and hashing; they are not
    /// stored. Symmetry is checked to `1e-12` relative to the larger absolute
    /// entry or 1, and accepted pairs are averaged before use.
    pub fn fit<G: Eq + Hash>(kernel: &Matrix, groups: &[G]) -> Result<Self> {
        check_training(kernel)?;
        let n = kernel.nrows();
        if groups.len() != n {
            return Err("expected one group per training row");
        }
        let mut ids = HashMap::new();
        let mut group_index = Vec::with_capacity(n);
        for group in groups {
            let next = ids.len();
            group_index.push(*ids.entry(group).or_insert(next));
        }
        let mut column_mean = Vector::zeros(n);
        let weight = 1. / n as f64;
        for j in 0..n {
            for i in 0..n {
                column_mean[j] += kernel[[i, j]].midpoint(kernel[[j, i]]) * weight;
            }
        }
        Self::from_parts(group_index, column_mean)
    }

    /// Number of rows in the training kernel.
    pub fn training_len(&self) -> usize {
        self.group_index.len()
    }

    /// Number of distinct training groups.
    pub fn group_count(&self) -> usize {
        self.group_size.len()
    }

    /// Training column means used as the global query reference.
    pub fn column_mean(&self) -> &Vector {
        &self.column_mean
    }

    /// Center both axes of a training Gram matrix with the fitted groups.
    ///
    /// Use the same training kernel supplied to [`Self::fit`] when combining
    /// these training contrasts with queries from [`Self::transform_query`].
    /// This method does not change the fitted query reference.
    pub fn transform_training(&self, kernel: &Matrix) -> Result<Matrix> {
        check_training(kernel)?;
        if kernel.nrows() != self.training_len() {
            return Err("training kernel dimension differs from fit");
        }
        let n = self.training_len();
        let mut output =
            Matrix::from_shape_fn((n, n), |(i, j)| kernel[[i, j]].midpoint(kernel[[j, i]]));
        self.center_column_groups(&mut output)?;
        self.center_row_groups(&mut output)?;
        Ok(output)
    }

    /// Transform query-by-training kernels independently of query siblings.
    /// A zero-row query is permitted.
    pub fn transform_query(&self, kernel: &Matrix) -> Result<Matrix> {
        if kernel.ncols() != self.training_len() || kernel.iter().any(|v| !v.is_finite()) {
            return Err("expected finite query kernel with one column per training row");
        }
        let mut output = kernel.clone();
        for mut row in output.rows_mut() {
            row -= &self.column_mean;
        }
        finite(&output)?;
        self.center_column_groups(&mut output)?;
        Ok(output)
    }

    /// Subtract each group's training mean from each target column.
    pub fn transform_targets(&self, targets: &Matrix) -> Result<Matrix> {
        if targets.nrows() != self.training_len() || targets.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target row per training row");
        }
        let mut output = targets.clone();
        self.center_row_groups(&mut output)?;
        Ok(output)
    }

    fn from_parts(group_index: Vec<usize>, column_mean: Vector) -> Result<Self> {
        if group_index.is_empty()
            || column_mean.len() != group_index.len()
            || column_mean.iter().any(|v| !v.is_finite())
        {
            return Err("invalid fitted group kernel state");
        }
        let mut group_size = Vec::<usize>::new();
        for &group in &group_index {
            if group == group_size.len() {
                group_size.push(0);
            } else if group > group_size.len() {
                return Err("invalid fitted group indices");
            }
            group_size[group] += 1;
        }
        Ok(Self {
            group_index,
            column_mean,
            group_size,
        })
    }

    fn center_column_groups(&self, matrix: &mut Matrix) -> Result<()> {
        let mut means = vec![0.; self.group_count()];
        for mut row in matrix.rows_mut() {
            means.fill(0.);
            for (j, &group) in self.group_index.iter().enumerate() {
                means[group] += row[j] / self.group_size[group] as f64;
            }
            for (j, &group) in self.group_index.iter().enumerate() {
                row[j] -= means[group];
            }
        }
        finite(matrix)
    }

    fn center_row_groups(&self, matrix: &mut Matrix) -> Result<()> {
        let mut means = vec![0.; self.group_count()];
        for mut column in matrix.columns_mut() {
            means.fill(0.);
            for (i, &group) in self.group_index.iter().enumerate() {
                means[group] += column[i] / self.group_size[group] as f64;
            }
            for (i, &group) in self.group_index.iter().enumerate() {
                column[i] -= means[group];
            }
        }
        finite(matrix)
    }
}

fn check_training(kernel: &Matrix) -> Result<()> {
    let n = kernel.nrows();
    if n == 0 || kernel.ncols() != n || kernel.iter().any(|v| !v.is_finite()) {
        return Err("expected a nonempty finite square training kernel");
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (kernel[[i, j]], kernel[[j, i]]);
            let scale = a.abs().max(b.abs()).max(1.);
            if (a / scale - b / scale).abs() > 1e-12 {
                return Err("training kernel is not symmetric within tolerance");
            }
        }
    }
    Ok(())
}

fn finite(matrix: &Matrix) -> Result<()> {
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err("group kernel centering overflow");
    }
    Ok(())
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GroupKernelCenterer {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "GroupKernelCenterer", deny_unknown_fields)]
        struct State {
            group_index: Vec<usize>,
            column_mean: Vector,
        }
        let state = State::deserialize(d)?;
        Self::from_parts(state.group_index, state.column_mean).map_err(serde::de::Error::custom)
    }
}
