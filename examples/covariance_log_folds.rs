//! Machine-held-out covariance coordinates against a mean log-power baseline.
use sklearn_rust::{
    Labels, Matrix, Result, covariance::CovarianceLogTransform, linear_model::RidgeClassifier,
};

fn cycle(machine: usize, cycle: usize) -> (Matrix, usize) {
    let label = usize::from(cycle.is_multiple_of(2));
    let sign = if label == 1 { 1. } else { -1. };
    let diagonal: Vec<_> = (0..5)
        .map(|sensor| 1. + 0.09 * machine as f64 + 0.04 * sensor as f64 + 0.01 * cycle as f64)
        .collect();
    let mut covariance = Matrix::zeros((5, 5));
    for i in 0..5 {
        covariance[[i, i]] = diagonal[i];
    }
    let shared = sign * 0.45 * (diagonal[0] * diagonal[1]).sqrt();
    covariance[[0, 1]] = shared;
    covariance[[1, 0]] = shared;
    (covariance, label)
}

fn mean_log_power(matrices: &[Matrix]) -> Result<Matrix> {
    let values = matrices
        .iter()
        .map(|m| m.diag().iter().map(|v| v.ln()).sum::<f64>() / m.nrows() as f64)
        .collect();
    Matrix::from_shape_vec((matrices.len(), 1), values).map_err(|_| "invalid baseline shape")
}

fn main() -> Result<()> {
    let mut log_correct = 0;
    let mut power_correct = 0;
    let mut disagreements = 0;
    let mut evaluated = 0;
    for held_out_fold in 0..5 {
        let mut train = Vec::new();
        let mut test = Vec::new();
        let mut train_y = Vec::new();
        let mut test_y = Vec::new();
        for machine in 0..10 {
            for observation in 0..6 {
                let (matrix, label) = cycle(machine, observation);
                if machine % 5 == held_out_fold {
                    test.push(matrix);
                    test_y.push(label);
                } else {
                    train.push(matrix);
                    train_y.push(label);
                }
            }
        }
        // The reference is fitted only on the training machines in this fold.
        let projection = CovarianceLogTransform::new().fit(&train)?;
        let mut scratch = Default::default();
        let train_log = projection.transform_with_workspace(&train, &mut scratch)?;
        let test_log = projection.transform_with_workspace(&test, &mut scratch)?;
        let target = Labels::from_vec(train_y);
        let log_labels = RidgeClassifier::new(1.)
            .fit(&train_log, &target)?
            .predict(&test_log)?;
        let power_labels = RidgeClassifier::new(1.)
            .fit(&mean_log_power(&train)?, &target)?
            .predict(&mean_log_power(&test)?)?;
        for ((&log, &power), &truth) in log_labels.iter().zip(&power_labels).zip(&test_y) {
            log_correct += usize::from(log == truth);
            power_correct += usize::from(power == truth);
            disagreements += usize::from(log != power);
            evaluated += 1;
        }
    }
    println!(
        "invented machine-held-out cycles={evaluated} log_accuracy={:.3} mean_log_power_accuracy={:.3} disagreements={disagreements}",
        log_correct as f64 / evaluated as f64,
        power_correct as f64 / evaluated as f64,
    );
    Ok(())
}
