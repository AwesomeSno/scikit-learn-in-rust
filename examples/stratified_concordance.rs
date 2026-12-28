//! Compare predictions within two fleets, then expose a third without pairs.
use sklearn_rust::survival::{RiskDirection, within_stratum_concordance};

fn main() -> sklearn_rust::Result<()> {
    let time = [1., 1., 1., 3., 4., 2., 3., 4., 5.];
    let failed = [true, false, true, true, false, true, false, true, false];
    let risk = [5., 5., 4., 3., 1., 1., 3., 2., 0.];
    let fleet = [0, 0, 0, 0, 0, 1, 1, 1, 2];
    let report = within_stratum_concordance(
        &time,
        &failed,
        &risk,
        &fleet,
        RiskDirection::HigherIsEarlier,
    )?;
    assert_eq!((report.supported_groups, report.unsupported_groups), (2, 1));
    assert!((report.macro_score.ok_or("no supported fleet")? - 11. / 28.).abs() < 1e-14);
    assert!((report.pair_weighted_score.ok_or("no comparable pairs")? - 11. / 18.).abs() < 1e-14);
    assert!(report.require_complete().is_err());
    println!(
        "supported-only mean: {:.6}; pair-weighted: {:.6}; missing fleet rejected",
        report.macro_score.unwrap(),
        report.pair_weighted_score.unwrap()
    );
    Ok(())
}
