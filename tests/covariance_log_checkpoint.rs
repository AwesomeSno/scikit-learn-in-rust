#![cfg(feature = "serde")]
//! Check serialized bytes, not just an in-memory serde value.
use sklearn_rust::{
    Result, array,
    covariance::{CovarianceLogTransform, FittedCovarianceLogTransform},
};

#[test]
fn json_bytes_round_trip_preserves_strict_and_floored_predictions() -> Result<()> {
    let calibration = [array![[2.5, 1.], [1., 1.5]], array![[1.5, 1.], [1., 2.5]]];
    for floor in [None, Some(0.2)] {
        let model = CovarianceLogTransform {
            eigenvalue_floor: floor,
            ..Default::default()
        }
        .fit(&calibration)?;
        let mut queries = vec![array![[4., 0.], [0., 1.]]];
        if floor.is_some() {
            queries.push(array![[1., 0.5], [0.5, 0.25]]);
        }
        let expected = model.transform(&queries)?;
        let bytes = serde_json::to_vec(&model).map_err(|_| "checkpoint serialization failed")?;
        let restored: FittedCovarianceLogTransform =
            serde_json::from_slice(&bytes).map_err(|_| "checkpoint restoration failed")?;
        assert_eq!(restored.reference(), model.reference());
        assert_eq!(restored.eigenvalue_floor(), floor);
        assert_eq!(restored.transform(&queries)?, expected);
    }
    Ok(())
}
