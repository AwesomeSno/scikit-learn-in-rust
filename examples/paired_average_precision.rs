//! Fixed scores and whole-group resampling on twelve invented observations.
use sklearn_rust::{Labels, Vector, metrics::PairedAveragePrecisionBootstrap};

fn main() -> sklearn_rust::Result<()> {
    let y = Labels::from(vec![1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]);
    let a = Vector::from(vec![
        0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.30, 0.20, 0.10, 0.95, 0.85, 0.65,
    ]);
    let b = Vector::from(vec![
        0.90, 0.30, 0.10, 0.80, 0.80, 0.20, 0.70, 0.10, 0.10, 0.50, 0.40, 0.25,
    ]);
    let groups = [7, 7, 7, 23, 23, 23, 91, 91, 91, 105, 105, 105];
    let plan = PairedAveragePrecisionBootstrap::new(&y, &b, &a, &groups)?;
    assert_eq!(plan.groups(), [7, 23, 91, 105]);
    let draws = (0..256).map(|i| {
        let mut counts = [0; 4];
        for group in [i / 64, i / 16 % 4, i / 4 % 4, i % 4] {
            counts[group] += 1;
        }
        counts
    });
    let report = plan.resample(draws)?;
    assert_eq!(
        (report.wins, report.ties, report.losses, report.undefined),
        (230, 6, 19, 1)
    );
    println!(
        "B minus A: observed {:.6}; {} wins, {} ties, {} losses, {} undefined",
        report.observed.ok_or("no positives")?,
        report.wins,
        report.ties,
        report.losses,
        report.undefined
    );
    Ok(())
}
