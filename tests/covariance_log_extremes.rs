//! Common scaling must not change strict log coordinates within f64 limits.
use sklearn_rust::{
    Matrix, Result, array,
    covariance::{CovarianceLogTransform, CovarianceLogWorkspace},
};
use std::mem::size_of;

#[test]
fn common_extreme_scales_preserve_the_noncommuting_query() -> Result<()> {
    let calibration = [array![[2.5, 1.], [1., 1.5]], array![[1.5, 1.], [1., 2.5]]];
    let query = array![[4., 0.], [0., 1.]];
    let expected = CovarianceLogTransform::new()
        .fit(&calibration)?
        .transform(std::slice::from_ref(&query))?;
    for scale in [1e-300, 1e-200, 1e200, 1e300] {
        let scaled = calibration.each_ref().map(|matrix| matrix * scale);
        let actual = CovarianceLogTransform::new()
            .fit(&scaled)?
            .transform(&[&query * scale])?;
        for (&a, &b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-10, "scale {scale}: {a} != {b}");
        }
    }
    Ok(())
}

#[test]
fn floor_and_workspace_reuse_do_not_mix_queries_or_dimensions() -> Result<()> {
    let builder = CovarianceLogTransform {
        eigenvalue_floor: Some(0.1),
        ..Default::default()
    };
    let fit = builder.fit_reference(&Matrix::eye(2))?;
    let query = array![[1., 0.5], [0.5, 0.25]];
    let other = array![[1e10, 0.], [0., 1e10]];
    let mut workspace = CovarianceLogWorkspace::new();
    let alone = fit.transform_with_workspace(std::slice::from_ref(&query), &mut workspace)?;
    let together = fit.transform_with_workspace(&[other, query.clone()], &mut workspace)?;
    assert_eq!(alone.row(0), together.row(1));

    let scalar = builder.fit_reference(&array![[2.]])?;
    scalar.transform_with_workspace(&[array![[4.]]], &mut workspace)?;
    assert_eq!(workspace.retained_bytes(), 3 * size_of::<f64>());
    assert_eq!(
        fit.transform_with_workspace(&[query], &mut workspace)?,
        alone
    );
    assert_eq!(workspace.retained_bytes(), 3 * 2 * 2 * size_of::<f64>());
    Ok(())
}
