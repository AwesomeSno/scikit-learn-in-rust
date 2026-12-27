use sklearn_rust::{
    Result, array,
    metrics::{LogErrorStats, mean_squared_log_error, root_mean_squared_log_error},
};

#[test]
fn log_error_reverses_the_raw_ranking_and_preserves_tiny_values() -> Result<()> {
    let y = array![0., 9999., 1., 10.];
    let a = array![1., 9999., 1., 10.];
    let b = array![0., 10049., 1., 10.];
    let rmsle = root_mean_squared_log_error;
    assert_eq!(rmsle(&y, &a)?, 2f64.ln() / 2.);
    assert!((rmsle(&y, &b)? - 0.005f64.ln_1p() / 2.).abs() < 1e-14);
    assert_eq!(mean_squared_log_error(&y, &a)?, 2f64.ln().powi(2) / 4.);
    let s = 2f64.powi(-600);
    assert_eq!(rmsle(&array![0.], &array![s])?, s);
    assert_eq!(rmsle(&array![0.], &array![-0.5])?, 2f64.ln());
    let mut stream = LogErrorStats::default();
    for (&v, &p) in y.iter().zip(&a) {
        stream.partial_fit_one(v, p)?;
    }
    assert_eq!(stream.rmsle(None)?, rmsle(&y, &a)?);
    Ok(())
}

#[test]
fn average_roots_after_weighting_rows() -> Result<()> {
    let y = array![[0., 0.], [0., 0.], [0., 0.]];
    let p = array![[7., 0.], [1., 0.], [f64::MAX, 999.]];
    let expected = 3f64.sqrt() * 2f64.ln();
    for factor in [1., 7., 2f64.powi(-400), f64::from_bits(1), 2f64.powi(1021)] {
        let s = LogErrorStats::from_batch(&y, &p, Some(&(array![1., 3., 0.] * factor)))?;
        assert!((s.raw_msle()?[0] - 3. * 2f64.ln().powi(2)).abs() < 1e-14);
        assert_eq!(s.raw_rmsle()?[1], 0.);
        assert!((s.rmsle(None)? - expected / 2.).abs() < 1e-14);
        assert!((s.rmsle(Some(&array![1., 3.]))? - expected / 4.).abs() < 1e-14);
        assert!(s.msle(Some(&array![0., 0.])).is_err());
    }
    let mut a = LogErrorStats::from_batch(&array![[0., 0.]], &array![[7., 0.]], None)?;
    let mut b = LogErrorStats::from_batch(&array![[0., 0.]], &array![[1., 0.]], Some(&array![3.]))?;
    #[cfg(feature = "serde")]
    {
        b = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
    }
    let first = a.clone();
    a.merge(&b)?;
    b.merge(&first)?;
    for s in [a, b] {
        assert!((s.rmsle(None)? - expected / 2.).abs() < 1e-14);
    }
    Ok(())
}

#[test]
fn a_large_finite_weight_cannot_overflow_the_normalized_log_error() -> Result<()> {
    let batch =
        || LogErrorStats::from_batch(&array![[0.]], &array![[3.]], Some(&array![f64::MAX / 2.]));
    let mut stats = batch()?;
    stats.merge(&batch()?)?;
    assert_eq!(stats.weight_sum(), f64::MAX);
    assert!(stats.merge(&batch()?).is_err());
    assert_eq!(stats.count(), 2);
    assert!((stats.rmsle(None)? - 4f64.ln()).abs() < 1e-14);
    let extreme =
        LogErrorStats::from_batch(&array![[0.]], &array![[f64::MAX]], Some(&array![f64::MAX]))?;
    assert!((extreme.rmsle(None)? - f64::MAX.ln()).abs() < 1e-12);
    #[cfg(feature = "serde")]
    {
        let data = serde_json::to_value(&extreme).unwrap();
        let loaded: LogErrorStats = serde_json::from_value(data.clone()).unwrap();
        assert_eq!(loaded.msle(None)?, extreme.msle(None)?);
        let mut bad = data;
        bad["sums"][0]["shift"] = i32::MAX.into();
        assert!(serde_json::from_value::<LogErrorStats>(bad).is_err());
    }
    Ok(())
}

#[test]
fn masked_rows_are_validated_before_committing() -> Result<()> {
    let mut s = LogErrorStats::default();
    s.partial_fit_one(0., 1.)?;
    let y = array![[1.], [2.]];
    for v in [-1., -2., f64::NAN, f64::INFINITY] {
        assert!(
            s.partial_fit(&y, &array![[1.], [v]], Some(&array![1., 0.]))
                .is_err()
        );
        assert!(s.partial_fit_one(v, 0.).is_err());
    }
    assert!(s.partial_fit(&y, &y, Some(&array![0., 0.])).is_err());
    assert!(s.partial_fit(&y, &array![[1.]], None).is_err());
    assert!(mean_squared_log_error(&array![], &array![]).is_err());
    assert_eq!(s.count(), 1);
    assert_eq!(s.rmsle(None)?, 2f64.ln());
    Ok(())
}
