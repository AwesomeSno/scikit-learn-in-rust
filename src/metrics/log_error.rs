//! Squared natural-log errors. The domain also applies to zero-weight rows.
use super::regression_stats::average_outputs;
use crate::{
    Matrix, Result, Vector,
    sample_weight::{self, Rules},
    sum_squares::Squares,
};

fn log(value: f64) -> Result<f64> {
    if value.is_finite() && value > -1. {
        Ok(value.ln_1p())
    } else {
        Err("log error requires finite targets and predictions greater than -1")
    }
}

/// Mean squared difference of `ln(1 + value)` on matching nonempty
/// vectors. Both arguments must be finite and strictly greater than -1.
pub fn mean_squared_log_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
    let sum = vector_sum(actual, predicted)?;
    Ok(sum.ratio(Squares::plain(actual.len() as f64)))
}

/// Root mean squared log error on the same domain as [`mean_squared_log_error`].
/// The root is computed before a very small mean square can round to zero.
pub fn root_mean_squared_log_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
    Ok(vector_sum(actual, predicted)?.rms(actual.len() as f64))
}

fn vector_sum(actual: &Vector, predicted: &Vector) -> Result<Squares> {
    if actual.is_empty() || actual.len() != predicted.len() {
        return Err("expected matching nonempty log error vectors");
    }
    let mut sum = Squares::default();
    for (&a, &p) in actual.iter().zip(predicted) {
        sum = sum.plus(Squares::weighted(1., log(a)? - log(p)?));
    }
    Ok(sum)
}

/// Mergeable log-domain summary. Negative values in (-1, 0) are valid;
/// nothing is clipped. Invalid rows, including masked ones, reject the
/// whole update. The empty default state has no score. Batches take
/// O(outputs) scratch space and never materialize the transformed data.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LogErrorStats {
    rows: usize,
    mass: f64,
    sums: Vec<Squares>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LogErrorStats {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            rows: usize,
            mass: f64,
            sums: Vec<Squares>,
        }
        let State { rows, mass, sums } = State::deserialize(d)?;
        if !mass.is_finite()
            || mass < 0.
            || (rows == 0) != sums.is_empty()
            || (rows == 0) != (mass == 0.)
            || sums
                .iter()
                .any(|s| !s.valid_log_sum() || s.rms(mass) > 1024.)
        {
            return Err(serde::de::Error::custom("invalid log error summary"));
        }
        Ok(Self { rows, mass, sums })
    }
}

impl LogErrorStats {
    pub fn from_vectors(actual: &Vector, predicted: &Vector) -> Result<Self> {
        Ok(Self {
            rows: actual.len(),
            mass: actual.len() as f64,
            sums: vec![vector_sum(actual, predicted)?],
        })
    }

    /// Each column is a separate output. Supply one nonnegative weight
    /// per row with positive finite total mass, or `None` for unit weights.
    pub fn from_batch(
        actual: &Matrix,
        predicted: &Matrix,
        weights: Option<&Vector>,
    ) -> Result<Self> {
        if actual.is_empty() || actual.dim() != predicted.dim() {
            return Err("expected matching nonempty log error matrices");
        }
        let rows = actual.nrows();
        let mass = sample_weight::check(weights, rows, Rules::FINITE_MASS)?;
        let mut sums = vec![Squares::default(); actual.ncols()];
        for (i, (a, p)) in actual.rows().into_iter().zip(predicted.rows()).enumerate() {
            let weight = weights.map_or(1., |w| w[i]);
            for ((&v, &u), sum) in a.iter().zip(p).zip(&mut sums) {
                *sum = sum.add_log_sum(Squares::log_term(weight, log(v)? - log(u)?));
            }
        }
        Ok(Self { rows, mass, sums })
    }

    pub fn partial_fit(
        &mut self,
        actual: &Matrix,
        predicted: &Matrix,
        weights: Option<&Vector>,
    ) -> Result<()> {
        self.merge(&Self::from_batch(actual, predicted, weights)?)
    }

    pub fn partial_fit_one(&mut self, actual: f64, predicted: f64) -> Result<()> {
        self.append(
            1,
            1.,
            &[Squares::weighted(1., log(actual)? - log(predicted)?)],
        )
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    pub fn weight_sum(&self) -> f64 {
        self.mass
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.append(other.rows, other.mass, &other.sums)
    }

    fn append(&mut self, rows: usize, mass: f64, sums: &[Squares]) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.rows != 0 && sums.len() != self.sums.len() {
            return Err("inconsistent log error output count");
        }
        let rows = self.rows.checked_add(rows).ok_or("sample count overflow")?;
        let mass = self.mass + mass;
        if !mass.is_finite() {
            return Err("sample weight overflow");
        }
        if self.rows == 0 {
            self.sums.extend_from_slice(sums);
        } else {
            for (sum, &other) in self.sums.iter_mut().zip(sums) {
                *sum = sum.add_log_sum(other);
            }
        }
        self.mass = mass;
        self.rows = rows;
        Ok(())
    }

    fn raw(&self, score: impl Fn(Squares) -> f64) -> Result<Vector> {
        if self.rows == 0 {
            return Err("log error requires a nonempty summary");
        }
        Ok(Vector::from_iter(self.sums.iter().copied().map(score)))
    }

    pub fn raw_msle(&self) -> Result<Vector> {
        self.raw(|s| s.ratio(Squares::plain(self.mass)))
    }

    pub fn raw_rmsle(&self) -> Result<Vector> {
        self.raw(|s| s.rms(self.mass))
    }

    /// Uniform average by default, or a nonnegative weight per output.
    pub fn msle(&self, output_weights: Option<&Vector>) -> Result<f64> {
        average_outputs(self.raw_msle()?, output_weights)
    }

    /// Average the per-output roots, with optional output weights.
    pub fn rmsle(&self, output_weights: Option<&Vector>) -> Result<f64> {
        average_outputs(self.raw_rmsle()?, output_weights)
    }
}
