//! Independent checks for arithmetic-reference covariance log coordinates.
use sklearn_rust::{
    Matrix, Result, array,
    covariance::{CovarianceLogTransform, CovarianceLogWorkspace},
};
use std::mem::size_of;

fn close(actual: &Matrix, expected: &Matrix, tolerance: f64) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tolerance, "{a} differs from {b}");
    }
}

#[test]
fn supplied_noncommuting_reference_and_query() -> Result<()> {
    let calibration = [array![[2.5, 1.], [1., 1.5]], array![[1.5, 1.], [1., 2.5]]];
    let reference = array![[2., 1.], [1., 2.]];
    let query = array![[4., 0.], [0., 1.]];
    let fit = CovarianceLogTransform::new().fit(&calibration)?;
    assert_eq!(fit.reference(), &reference);
    assert_eq!((fit.input_dim(), fit.output_dim()), (2, 3));
    let input = [reference.clone(), reference.dot(&reference), query.clone()];
    let output = fit.transform(&input)?;
    let expected = array![
        [0., 0., 0.],
        [0.5493061443340549, 0.776836199212093, 0.5493061443340549],
        [0.799532800060, -0.892283472188, -0.511850727608]
    ];
    close(&output, &expected, 1e-10);
    let explicit = CovarianceLogTransform::new().fit_reference(&reference)?;
    close(&explicit.transform(&input)?, &output, 1e-13);

    let mut workspace = CovarianceLogWorkspace::new();
    let one = fit.transform_with_workspace(std::slice::from_ref(&query), &mut workspace)?;
    let siblings = [query.clone(), &reference * 1000.];
    let batch = fit.transform_with_workspace(&siblings, &mut workspace)?;
    assert_eq!(one.row(0), batch.row(0));
    assert_eq!(one, fit.transform_with_workspace(&[query], &mut workspace)?);
    Ok(())
}

// Closed form for log of a 2x2 symmetric positive-definite matrix.
fn analytic_log(a: &Matrix) -> Matrix {
    let (x, y, z) = (a[[0, 0]], a[[0, 1]], a[[1, 1]]);
    let delta = ((x - z).powi(2) + 4. * y * y).sqrt();
    if delta == 0. {
        return array![[x.ln(), 0.], [0., x.ln()]];
    }
    let hi = (x + z + delta) / 2.;
    let lo = (x + z - delta) / 2.;
    let beta = (hi.ln() - lo.ln()) / delta;
    let alpha = hi.ln() - beta * hi;
    array![[alpha + beta * x, beta * y], [beta * y, alpha + beta * z]]
}

#[test]
fn vector_inner_products_match_independent_frobenius_products() -> Result<()> {
    let matrices = [
        array![[2., 0.4], [0.4, 1.]],
        array![[1.2, -0.3], [-0.3, 3.]],
        array![[4., 0.], [0., 4.]],
    ];
    let fit = CovarianceLogTransform::new().fit_reference(&Matrix::eye(2))?;
    let codes = fit.transform(&matrices)?;
    let logs: Vec<_> = matrices.iter().map(analytic_log).collect();
    for i in 0..matrices.len() {
        for j in 0..matrices.len() {
            let expected: f64 = logs[i].iter().zip(&logs[j]).map(|(a, b)| a * b).sum();
            assert!((codes.row(i).dot(&codes.row(j)) - expected).abs() < 1e-11);
        }
    }
    let permuted = fit.transform(&[
        matrices[2].clone(),
        matrices[0].clone(),
        matrices[1].clone(),
    ])?;
    for (row, original) in [2, 0, 1].into_iter().enumerate() {
        assert_eq!(permuted.row(row), codes.row(original));
    }
    for (i, matrix) in matrices.iter().enumerate() {
        assert_eq!(
            fit.transform(std::slice::from_ref(matrix))?.row(0),
            codes.row(i)
        );
    }
    Ok(())
}

#[test]
fn scalar_repeated_eigenvalues_signs_and_empty_query() -> Result<()> {
    let scalar = CovarianceLogTransform::new().fit_reference(&array![[4.]])?;
    close(
        &scalar.transform(&[array![[16.]], array![[1.]]])?,
        &array![[4_f64.ln()], [-4_f64.ln()]],
        1e-13,
    );
    let fit = CovarianceLogTransform::new().fit_reference(&Matrix::eye(2))?;
    let codes = fit.transform(&[
        array![[3., 0.], [0., 3.]],
        array![[2., 0.5], [0.5, 2.]],
        array![[2., -0.5], [-0.5, 2.]],
    ])?;
    assert!((codes[[0, 0]] - 3_f64.ln()).abs() < 1e-13);
    assert_eq!(codes[[0, 1]], 0.);
    assert!((codes[[0, 2]] - 3_f64.ln()).abs() < 1e-13);
    assert!((codes[[1, 0]] - codes[[2, 0]]).abs() < 1e-13);
    assert!((codes[[1, 1]] + codes[[2, 1]]).abs() < 1e-13);
    assert!((codes[[1, 2]] - codes[[2, 2]]).abs() < 1e-13);
    assert_eq!(fit.transform(&[])?.dim(), (0, 3));
    Ok(())
}

#[test]
fn strict_scale_invariance() -> Result<()> {
    let train = [array![[2.5, 1.], [1., 1.5]], array![[1.5, 1.], [1., 2.5]]];
    let query = array![[4., 0.], [0., 1.]];
    let expected = CovarianceLogTransform::new()
        .fit(&train)?
        .transform(std::slice::from_ref(&query))?;
    for scale in [1e-150, 1e-8, 1e-4, 1e4, 1e8, 1e150] {
        let scaled_train = train.each_ref().map(|m| m * scale);
        let got = CovarianceLogTransform::new()
            .fit(&scaled_train)?
            .transform(&[&query * scale])?;
        close(&got, &expected, 1e-10);
    }
    Ok(())
}

#[test]
fn rejects_invalid_inputs_and_keeps_reusable_workspace() -> Result<()> {
    let builder = CovarianceLogTransform::new();
    assert!(builder.fit(&[]).is_err());
    assert!(builder.fit_reference(&Matrix::zeros((0, 0))).is_err());
    assert!(builder.fit_reference(&Matrix::zeros((1, 2))).is_err());
    assert!(builder.fit_reference(&array![[1., 0.], [0., 0.]]).is_err());
    assert!(
        builder
            .fit_reference(&array![[1., 0.], [0., -0.1]])
            .is_err()
    );
    assert!(
        builder
            .fit_reference(&array![[1., 0.2], [0.1, 1.]])
            .is_err()
    );
    assert!(builder.fit_reference(&array![[f64::NAN]]).is_err());
    assert!(builder.fit_reference(&array![[f64::INFINITY]]).is_err());
    assert!(CovarianceLogTransform::feature_count(0).is_err());
    assert!(CovarianceLogTransform::feature_count(usize::MAX).is_err());
    assert_eq!(CovarianceLogTransform::feature_count(5)?, 15);
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        let config = CovarianceLogTransform {
            eigenvalue_floor: Some(bad),
            ..builder
        };
        assert!(config.fit_reference(&Matrix::eye(2)).is_err());
    }
    for bad in [-1., 2., f64::NAN, f64::INFINITY] {
        let config = CovarianceLogTransform {
            symmetry_tolerance: bad,
            ..builder
        };
        assert!(config.fit_reference(&Matrix::eye(2)).is_err());
    }
    let fit = builder.fit_reference(&Matrix::eye(2))?;
    let good = array![[2., 0.2], [0.2, 1.]];
    assert!(builder.fit(&[good.clone(), array![[1.]]]).is_err());
    assert!(fit.transform(&[array![[1., 0.], [0., f64::NAN]]]).is_err());
    assert!(
        fit.transform(&[array![[1., 0.], [0., f64::INFINITY]]])
            .is_err()
    );
    let mut workspace = CovarianceLogWorkspace::new();
    let expected = fit.transform_with_workspace(std::slice::from_ref(&good), &mut workspace)?;
    assert_eq!(workspace.retained_bytes(), 3 * 2 * 2 * size_of::<f64>());
    assert!(
        fit.transform_with_workspace(&[good.clone(), array![[1.]]], &mut workspace)
            .is_err()
    );
    assert!(
        fit.transform_with_workspace(&[good.clone(), array![[1., 1.], [1., 1.]]], &mut workspace)
            .is_err()
    );
    assert_eq!(
        fit.transform_with_workspace(&[good], &mut workspace)?,
        expected
    );
    Ok(())
}

#[test]
fn accepted_asymmetry_and_overflow_do_not_poison_scratch() -> Result<()> {
    let builder = CovarianceLogTransform::new();
    let close_pair = array![[2., 1.], [1. + 5e-13, 2.]];
    let fit = builder.fit_reference(&close_pair)?;
    assert_eq!(fit.reference()[[0, 1]], fit.reference()[[1, 0]]);
    let exact = CovarianceLogTransform {
        symmetry_tolerance: 0.,
        ..builder
    };
    assert!(exact.fit_reference(&close_pair).is_err());

    let tiny = array![[1e-200, 0.], [0., 1e-200]];
    let model = builder.fit_reference(&tiny)?;
    let mut workspace = CovarianceLogWorkspace::new();
    let before = model.transform_with_workspace(std::slice::from_ref(&tiny), &mut workspace)?;
    let too_large = array![[1e200, 0.], [0., 1e200]];
    assert!(
        model
            .transform_with_workspace(&[too_large], &mut workspace)
            .is_err()
    );
    assert_eq!(
        model.transform_with_workspace(&[tiny], &mut workspace)?,
        before
    );
    Ok(())
}

#[test]
fn explicitly_floored_inputs_have_an_arithmetic_reference() -> Result<()> {
    let builder = CovarianceLogTransform {
        eigenvalue_floor: Some(0.5),
        ..Default::default()
    };
    let fit = builder.fit(&[array![[4., 0.], [0., 0.]], array![[1., 0.], [0., -0.1]]])?;
    let expected = array![[2.5, 0.], [0., 0.5]];
    close(fit.reference(), &expected, 1e-13);
    assert_eq!(fit.eigenvalue_floor(), Some(0.5));
    let explicit = builder.fit_reference(&expected)?;
    let queries = [array![[4., 0.], [0., 0.]], array![[1., 0.], [0., -0.1]]];
    close(
        &fit.transform(&queries)?,
        &explicit.transform(&queries)?,
        1e-12,
    );
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoint_round_trip_and_corruption() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use sklearn_rust::covariance::FittedCovarianceLogTransform;
    let config = CovarianceLogTransform {
        eigenvalue_floor: Some(0.5),
        ..Default::default()
    };
    let fit = config.fit(&[array![[4., 0.], [0., 0.]], array![[1., 0.], [0., -0.1]]])?;
    let query = [array![[2., 0.3], [0.3, 1.]]];
    let saved = serde_json::to_value(&fit)?;
    let restored: FittedCovarianceLogTransform = serde_json::from_value(saved.clone())?;
    close(&fit.transform(&query)?, &restored.transform(&query)?, 1e-12);
    let mut invalid = saved.clone();
    invalid["eigenvalue_floor"] = serde_json::json!(-1.);
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved.clone();
    invalid["symmetry_tolerance"] = serde_json::json!(2.);
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved.clone();
    invalid["reference"] = serde_json::to_value(array![[1., 2.]])?;
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved.clone();
    invalid["reference"] = serde_json::to_value(array![[1., 0.], [0., -1.]])?;
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved.clone();
    invalid["reference"] = serde_json::to_value(array![[1., 0.], [0., 0.1]])?;
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved.clone();
    invalid["reference"] = serde_json::to_value(array![[2., 1.], [1. + 5e-13, 2.]])?;
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    let mut invalid = saved;
    invalid["whitener"] = serde_json::json!([[1.]]);
    assert!(serde_json::from_value::<FittedCovarianceLogTransform>(invalid).is_err());
    Ok(())
}
