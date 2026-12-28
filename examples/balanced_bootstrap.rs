//! Fixed predictions and unequal groups; no data files are required.
use sklearn_rust::{Labels, Result, metrics::PairedBalancedAccuracyBootstrap};

fn main() -> Result<()> {
    let cases = [
        (7, 4, 6, 6, 2),
        (7, 17, 1, 0, 1),
        (23, 4, 3, 2, 0),
        (23, 17, 2, 2, 1),
        (91, 4, 3, 2, 1),
        (91, 91, 1, 0, 1),
        (105, 17, 1, 0, 1),
        (105, 91, 2, 1, 2),
    ];
    let (mut labels, mut a, mut b, mut groups) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (group, class, rows, a_correct, b_correct) in cases {
        for i in 0..rows {
            let wrong = if class == 4 { 17 } else { 4 };
            labels.push(class);
            a.push(if i < a_correct { class } else { wrong });
            b.push(if i < b_correct { class } else { wrong });
            groups.push(group);
        }
    }
    let plan = PairedBalancedAccuracyBootstrap::new(
        &Labels::from(labels),
        &Labels::from(b),
        &Labels::from(a),
        &groups,
    )?;
    let all_draws = (0..256).map(|i| {
        let mut counts = [0; 4];
        for group in [i / 64, i / 16 % 4, i / 4 % 4, i % 4] {
            counts[group] += 1;
        }
        counts
    });
    let report = plan.resample(all_draws)?;
    assert_eq!(
        (report.wins, report.ties, report.losses, report.undefined),
        (194, 6, 38, 18)
    );
    assert!((report.observed - 1. / 9.).abs() < 1e-14);
    println!(
        "B − A: {:.6}; wins/ties/losses/undefined = {}/{}/{}/{}",
        report.observed, report.wins, report.ties, report.losses, report.undefined
    );
    Ok(())
}
