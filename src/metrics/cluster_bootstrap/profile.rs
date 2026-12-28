use super::{AucBootstrapReport, Labels, PairedAucBootstrap, Result, Vector};
use crate::profile::{Clock, Pair};
use serde_json::json;
use std::hint::black_box;

fn run(
    fit: impl FnOnce() -> Result<PairedAucBootstrap>,
    draws: usize,
    seed: u32,
    use_table: bool,
) -> Result<(AucBootstrapReport, [Pair; 3])> {
    let total = Clock::start();
    let plan = fit()?;
    let table = use_table.then(|| plan.prepare_draws()).transpose()?;
    let preparation = total.elapsed();
    let clock = Clock::start();
    let report = match &table {
        Some(table) => table.sample(draws, seed)?,
        None => plan.sample(draws, seed)?,
    };
    Ok((
        black_box(report),
        [preparation, clock.elapsed(), total.elapsed()],
    ))
}

#[test]
#[ignore = "single-threaded release benchmark with process CPU and elapsed clocks"]
fn profile_paired_draw_table() -> Result<()> {
    assert_eq!(rayon::current_num_threads(), 1);
    for (rows, groups, draws) in [
        (1_000, 32, 1),
        (50_000, 16, 500),
        (50_000, 128, 500),
        (50_000, 512, 500),
    ] {
        let ids: Vec<_> = (0..rows).map(|i| 101 + (i % groups) * 7).collect();
        let y = Labels::from_shape_fn(rows, |i| [7, 53][(i / groups + i) % 2]);
        let first = Vector::from_shape_fn(rows, |i| ((i * 13 + y[i] * 29) % 1901) as f64);
        let second = Vector::from_shape_fn(rows, |i| ((i * 43 + y[i] * 71) % 2029) as f64);
        let fit = || PairedAucBootstrap::new(black_box(&y), &first, &second, &ids);
        let usable = fit()?.prepare_draws().is_ok();
        assert_eq!(usable, groups <= 128);
        let warm = run(fit, draws, 42, false)?.0;
        if usable {
            assert_eq!(run(fit, draws, 42, true)?.0, warm);
        }
        for round in 0..6 {
            for call in 0..3 {
                let seed = 42 + round * 3 + call;
                let (scan, table) = if !usable {
                    (run(fit, draws, seed, false)?, None)
                } else if round % 2 == 0 {
                    (
                        run(fit, draws, seed, false)?,
                        Some(run(fit, draws, seed, true)?),
                    )
                } else {
                    let table = run(fit, draws, seed, true)?;
                    (run(fit, draws, seed, false)?, Some(table))
                };
                if let Some((report, _)) = &table {
                    assert_eq!(*report, scan.0);
                }
                println!(
                    "paired_draw={}",
                    json!({
                        "rows": rows, "groups": groups, "draws": draws, "round": round + 1,
                        "call": call + 1, "seed": seed,
                        "scan": scan.1, "table": table.map(|(_, times)| times),
                    })
                );
            }
        }
    }
    Ok(())
}
