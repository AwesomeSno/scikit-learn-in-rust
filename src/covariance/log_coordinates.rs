//! Fitted arithmetic-reference log coordinates for small covariance matrices.
use super::symmetric_eigen;
use crate::{Matrix, Result};
use ndarray::linalg::general_mat_mul;
use std::f64::consts::SQRT_2;
use std::mem::size_of;

/// Configure an arithmetic-reference covariance log transform.
///
/// By default each input must be symmetric positive definite. If explicitly
/// set, `eigenvalue_floor` clips each input's eigenvalues in covariance units
/// before fitting or transforming. This includes non-positive eigenvalues:
/// callers choosing a floor are responsible for that regularization policy.
/// The fitted reference is the arithmetic mean of the resulting calibration
/// matrices, not an affine-invariant or log-Euclidean mean.
///
/// `symmetry_tolerance` is a relative entrywise tolerance in `[0, 1]`: for
/// each pair `(i, j)`, the difference divided by the larger absolute entry
/// must not exceed it. Accepted pairs are averaged before decomposition.
#[derive(Clone, Copy, Debug)]
pub struct CovarianceLogTransform {
    pub eigenvalue_floor: Option<f64>,
    pub symmetry_tolerance: f64,
}

impl Default for CovarianceLogTransform {
    fn default() -> Self {
        Self {
            eigenvalue_floor: None,
            symmetry_tolerance: 1e-12,
        }
    }
}

impl CovarianceLogTransform {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of upper-triangle coordinates for a nonzero input dimension.
    pub fn feature_count(dim: usize) -> Result<usize> {
        if dim == 0 {
            return Err("expected a positive covariance dimension");
        }
        let next = dim
            .checked_add(1)
            .ok_or("covariance feature count overflow")?;
        let (left, right) = if dim.is_multiple_of(2) {
            (dim / 2, next)
        } else {
            (dim, next / 2)
        };
        left.checked_mul(right)
            .ok_or("covariance feature count overflow")
    }

    fn validate(&self) -> Result<()> {
        if self
            .eigenvalue_floor
            .is_some_and(|x| !x.is_finite() || x <= 0.)
        {
            return Err("eigenvalue_floor must be finite and positive");
        }
        if !self.symmetry_tolerance.is_finite() || !(0.0..=1.).contains(&self.symmetry_tolerance) {
            return Err("symmetry_tolerance must be finite and in [0, 1]");
        }
        Ok(())
    }

    /// Fit on complete calibration matrices only.
    ///
    /// With a floor, each calibration matrix is clipped before averaging.
    /// Query matrices and their labels do not participate in the fit.
    pub fn fit(&self, calibration: &[Matrix]) -> Result<FittedCovarianceLogTransform> {
        self.validate()?;
        let first = calibration
            .first()
            .ok_or("expected nonempty calibration matrices")?;
        let dim = first.nrows();
        Self::feature_count(dim)?;
        let mut scratch = CovarianceLogWorkspace::new();
        scratch.ensure(dim)?;
        let mut reference = zero_matrix(dim, dim)?;
        let weight = 1. / calibration.len() as f64;
        for covariance in calibration {
            self.prepare(covariance, dim, &mut scratch.input)?;
            for (mean, value) in reference.iter_mut().zip(&scratch.input) {
                *mean += weight * value;
                if !mean.is_finite() {
                    return Err("covariance reference overflow");
                }
            }
        }
        FittedCovarianceLogTransform::from_prepared(reference, *self)
    }

    /// Fit from a caller-supplied arithmetic reference.
    ///
    /// The configured input floor is applied to this matrix as well. Passing
    /// [`FittedCovarianceLogTransform::reference`] from a calibration fit
    /// reproduces that fit up to floating-point roundoff.
    pub fn fit_reference(&self, reference: &Matrix) -> Result<FittedCovarianceLogTransform> {
        self.validate()?;
        let dim = reference.nrows();
        Self::feature_count(dim)?;
        let mut prepared = zero_matrix(dim, dim)?;
        self.prepare(reference, dim, &mut prepared)?;
        FittedCovarianceLogTransform::from_prepared(prepared, *self)
    }

    fn prepare(&self, input: &Matrix, dim: usize, output: &mut Matrix) -> Result<()> {
        if input.dim() != (dim, dim) || dim == 0 {
            return Err("expected square covariance matrices of the fitted dimension");
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err("covariance matrices must be finite");
        }
        for i in 0..dim {
            for j in i..dim {
                let (a, b) = (input[[i, j]], input[[j, i]]);
                let scale = a.abs().max(b.abs());
                if scale != 0. && (a / scale - b / scale).abs() > self.symmetry_tolerance {
                    return Err("covariance matrix is not symmetric within tolerance");
                }
                let value = a.midpoint(b);
                output[[i, j]] = value;
                output[[j, i]] = value;
            }
        }
        let (mut values, vectors) = symmetric_eigen(output)?;
        if let Some(floor) = self.eigenvalue_floor {
            let mut clipped = false;
            for value in &mut values {
                if *value < floor {
                    *value = floor;
                    clipped = true;
                }
            }
            if clipped {
                let scaled = &vectors * &values;
                general_mat_mul(1., &scaled, &vectors.t(), 0., output);
                symmetrize(output)?;
            }
        } else if values.iter().any(|value| *value <= 0.) {
            return Err("covariance matrix must be positive definite");
        }
        Ok(())
    }
}

/// Immutable fitted arithmetic reference and its symmetric inverse square root.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FittedCovarianceLogTransform {
    reference: Matrix,
    eigenvalue_floor: Option<f64>,
    symmetry_tolerance: f64,
    #[cfg_attr(feature = "serde", serde(skip))]
    whitener: Matrix,
}

impl FittedCovarianceLogTransform {
    fn from_prepared(reference: Matrix, config: CovarianceLogTransform) -> Result<Self> {
        let dim = reference.nrows();
        let (mut values, vectors) = symmetric_eigen(&reference)?;
        for value in &mut values {
            if *value <= 0. {
                return Err("arithmetic reference must be positive definite");
            }
            *value = value.sqrt().recip();
            if !value.is_finite() {
                return Err("reference inverse square root overflow");
            }
        }
        let mut whitener = zero_matrix(dim, dim)?;
        let scaled = &vectors * &values;
        general_mat_mul(1., &scaled, &vectors.t(), 0., &mut whitener);
        symmetrize(&mut whitener)?;
        Ok(Self {
            reference,
            eigenvalue_floor: config.eigenvalue_floor,
            symmetry_tolerance: config.symmetry_tolerance,
            whitener,
        })
    }

    pub fn reference(&self) -> &Matrix {
        &self.reference
    }

    pub fn input_dim(&self) -> usize {
        self.reference.nrows()
    }

    pub fn output_dim(&self) -> usize {
        // Fitting checked this dimension before creating the model.
        CovarianceLogTransform::feature_count(self.input_dim()).expect("validated dimension")
    }

    pub fn eigenvalue_floor(&self) -> Option<f64> {
        self.eigenvalue_floor
    }

    pub fn symmetry_tolerance(&self) -> f64 {
        self.symmetry_tolerance
    }

    /// Return one dense row per covariance in upper-triangle row order.
    ///
    /// Off-diagonal entries are multiplied by √2, preserving Frobenius inner
    /// products between symmetric matrix logarithms. Queries are independent;
    /// an empty query slice returns a zero-row matrix of the fitted width.
    pub fn transform(&self, input: &[Matrix]) -> Result<Matrix> {
        self.transform_with_workspace(input, &mut CovarianceLogWorkspace::new())
    }

    /// As [`Self::transform`], retaining O(p²) intermediate arrays for reuse.
    ///
    /// A failed call returns no output. The workspace may be changed, but can
    /// be reused after the error; it never retains the supplied matrix stack.
    pub fn transform_with_workspace(
        &self,
        input: &[Matrix],
        workspace: &mut CovarianceLogWorkspace,
    ) -> Result<Matrix> {
        let dim = self.input_dim();
        let mut result = zero_matrix(input.len(), self.output_dim())?;
        if input.is_empty() {
            return Ok(result);
        }
        workspace.ensure(dim)?;
        let config = CovarianceLogTransform {
            eigenvalue_floor: self.eigenvalue_floor,
            symmetry_tolerance: self.symmetry_tolerance,
        };
        for (row, covariance) in input.iter().enumerate() {
            config.prepare(covariance, dim, &mut workspace.input)?;
            general_mat_mul(
                1.,
                &self.whitener,
                &workspace.input,
                0.,
                &mut workspace.product,
            );
            general_mat_mul(
                1.,
                &workspace.product,
                &self.whitener.t(),
                0.,
                &mut workspace.whitened,
            );
            symmetrize(&mut workspace.whitened)?;
            let (mut values, vectors) = symmetric_eigen(&workspace.whitened)?;
            for value in &mut values {
                if *value <= 0. {
                    return Err("whitened covariance is not positive definite");
                }
                *value = value.ln();
            }
            let mut column = 0;
            for i in 0..dim {
                for j in i..dim {
                    let mut value = 0.;
                    for k in 0..dim {
                        value += vectors[[i, k]] * values[k] * vectors[[j, k]];
                    }
                    if i != j {
                        value *= SQRT_2;
                    }
                    if !value.is_finite() {
                        return Err("covariance log coordinate overflow");
                    }
                    result[[row, column]] = value;
                    column += 1;
                }
            }
        }
        Ok(result)
    }
}

/// Reusable buffers retain intermediate values from the last call, not the
/// complete query stack.
#[derive(Debug)]
pub struct CovarianceLogWorkspace {
    dim: usize,
    input: Matrix,
    product: Matrix,
    whitened: Matrix,
}

impl Default for CovarianceLogWorkspace {
    fn default() -> Self {
        Self {
            dim: 0,
            input: Matrix::zeros((0, 0)),
            product: Matrix::zeros((0, 0)),
            whitened: Matrix::zeros((0, 0)),
        }
    }
}

impl CovarianceLogWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes in retained matrix elements, excluding headers and allocator overhead.
    pub fn retained_bytes(&self) -> usize {
        self.dim
            .saturating_mul(self.dim)
            .saturating_mul(3 * size_of::<f64>())
    }

    fn ensure(&mut self, dim: usize) -> Result<()> {
        if self.dim != dim {
            let input = zero_matrix(dim, dim)?;
            let product = zero_matrix(dim, dim)?;
            let whitened = zero_matrix(dim, dim)?;
            self.input = input;
            self.product = product;
            self.whitened = whitened;
            self.dim = dim;
        }
        Ok(())
    }
}

fn zero_matrix(rows: usize, cols: usize) -> Result<Matrix> {
    let len = rows.checked_mul(cols).ok_or("matrix size overflow")?;
    if len > isize::MAX as usize / size_of::<f64>() {
        return Err("matrix size overflow");
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| "matrix allocation failed")?;
    values.resize(len, 0.);
    Matrix::from_shape_vec((rows, cols), values).map_err(|_| "invalid matrix shape")
}

fn symmetrize(matrix: &mut Matrix) -> Result<()> {
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err("non-finite covariance intermediate");
    }
    for i in 0..matrix.nrows() {
        for j in (i + 1)..matrix.ncols() {
            let value = matrix[[i, j]].midpoint(matrix[[j, i]]);
            matrix[[i, j]] = value;
            matrix[[j, i]] = value;
        }
    }
    Ok(())
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde::{Deserialize, Deserializer, de::Error};

    impl<'de> Deserialize<'de> for FittedCovarianceLogTransform {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "FittedCovarianceLogTransform", deny_unknown_fields)]
            struct State {
                #[serde(deserialize_with = "crate::matrix_state::read")]
                reference: Matrix,
                eigenvalue_floor: Option<f64>,
                symmetry_tolerance: f64,
            }
            let saved = State::deserialize(deserializer)?;
            let config = CovarianceLogTransform {
                eigenvalue_floor: saved.eigenvalue_floor,
                symmetry_tolerance: saved.symmetry_tolerance,
            };
            config.validate().map_err(D::Error::custom)?;
            let dim = saved.reference.nrows();
            CovarianceLogTransform::feature_count(dim).map_err(D::Error::custom)?;
            if saved.reference.ncols() != dim {
                return Err(D::Error::custom("saved reference must be square"));
            }
            for i in 0..dim {
                for j in (i + 1)..dim {
                    if saved.reference[[i, j]].to_bits() != saved.reference[[j, i]].to_bits() {
                        return Err(D::Error::custom(
                            "saved reference must be exactly symmetric",
                        ));
                    }
                }
            }
            let mut reference = zero_matrix(dim, dim).map_err(D::Error::custom)?;
            CovarianceLogTransform {
                eigenvalue_floor: None,
                symmetry_tolerance: config.symmetry_tolerance,
            }
            .prepare(&saved.reference, dim, &mut reference)
            .map_err(D::Error::custom)?;
            if let Some(floor) = config.eigenvalue_floor {
                let (values, _) = symmetric_eigen(&reference).map_err(D::Error::custom)?;
                let slack = values[0].max(floor) * (16. * dim as f64 * f64::EPSILON);
                if values[dim - 1] < floor && floor - values[dim - 1] > slack {
                    return Err(D::Error::custom(
                        "saved reference is below the configured floor",
                    ));
                }
            }
            FittedCovarianceLogTransform::from_prepared(reference, config).map_err(D::Error::custom)
        }
    }
}
