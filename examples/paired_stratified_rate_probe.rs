//! JSON-lines probe for an independent exact-fraction checker.
use sklearn_rust::metrics::PairedStratifiedRateBootstrap;
use std::io::{self, BufRead};

type Case = (Vec<[u64; 4]>, Vec<usize>, Vec<Vec<usize>>);

fn evaluate(line: &str) -> std::result::Result<serde_json::Value, String> {
    let (groups, strata, draws): Case = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let plan = PairedStratifiedRateBootstrap::new(&groups, &strata).map_err(str::to_owned)?;
    let report = plan.resample_indices(&draws).map_err(str::to_owned)?;
    let quantiles = [0., 0.1, 0.25, 0.5, 0.75, 0.9, 1.]
        .into_iter()
        .map(|p| report.quantile(p).map_err(str::to_owned))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(serde_json::json!({
        "observed": report.observed,
        "attempted": report.attempted,
        "valid": report.valid,
        "undefined": report.undefined,
        "wins": report.wins,
        "ties": report.ties,
        "losses": report.losses,
        "quantiles": quantiles
    }))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let result = match evaluate(&line) {
            Ok(value) => value,
            Err(error) => serde_json::json!({ "error": error }),
        };
        println!("{result}");
    }
    Ok(())
}
