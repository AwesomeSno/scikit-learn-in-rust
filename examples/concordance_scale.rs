//! In-memory scale check; process RSS includes inputs and both reports.
use sklearn_rust::survival::{RiskDirection, harrell_concordance, within_stratum_concordance};
use std::time::Instant;

fn main() -> sklearn_rust::Result<()> {
    const N: usize = 100_000;
    const GROUPS: usize = 1_000;
    let time: Vec<_> = (0..N).map(|i| i as f64).collect();
    let risk: Vec<_> = (0..N).map(|i| (N - i) as f64).collect();
    let failed = vec![true; N];
    let groups: Vec<_> = (0..N).map(|i| i % GROUPS).collect();

    let start = Instant::now();
    let all = harrell_concordance(&time, &failed, &risk, RiskDirection::HigherIsEarlier)?;
    let ungrouped = start.elapsed();
    assert_eq!(all.comparable, N as u128 * (N as u128 - 1) / 2);
    assert_eq!(all.score, Some(1.));

    let start = Instant::now();
    let by_group = within_stratum_concordance(
        &time,
        &failed,
        &risk,
        &groups,
        RiskDirection::HigherIsEarlier,
    )?;
    let grouped = start.elapsed();
    let per_group = (N / GROUPS) as u128;
    assert_eq!(
        by_group.totals.comparable,
        GROUPS as u128 * per_group * (per_group - 1) / 2
    );
    assert_eq!(by_group.pair_weighted_score, Some(1.));
    by_group.require_complete()?;
    println!(
        "{N} generated rows: {} pairs in {:.6}s; {} groups, {} pairs in {:.6}s",
        all.comparable,
        ungrouped.as_secs_f64(),
        by_group.groups.len(),
        by_group.totals.comparable,
        grouped.as_secs_f64()
    );
    Ok(())
}
