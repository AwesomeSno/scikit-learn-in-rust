//! JSON-lines probe for independent crossed-group regression checks.
use sklearn_rust::{Vector, metrics::CrossedPairedRegressionBootstrap};
use std::io::{self, BufRead};

type Draw = (Vec<usize>, Vec<usize>);
type Case = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<usize>,
    Vec<usize>,
    Vec<Draw>,
);

fn evaluate(line: &str) -> std::result::Result<serde_json::Value, String> {
    let (y, incumbent, candidate, left, right, draws): Case =
        serde_json::from_str(line).map_err(|e| e.to_string())?;
    let plan = CrossedPairedRegressionBootstrap::new(
        &Vector::from_vec(y),
        &Vector::from_vec(incumbent),
        &Vector::from_vec(candidate),
        &left,
        &right,
    )
    .map_err(str::to_owned)?;
    let results = draws
        .iter()
        .map(|(l, r)| {
            plan.difference(l, r)
                .map(|value| value.map(|change| [change.mae, change.rmse]))
                .map_err(str::to_owned)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let observed = plan.observed();
    Ok(serde_json::json!({
        "left": plan.left_groups(), "right": plan.right_groups(),
        "intersections": plan.observed_intersections(),
        "observed": [observed.mae, observed.rmse], "draws": results
    }))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let value = match evaluate(&line) {
            Ok(value) => value,
            Err(error) => serde_json::json!({ "error": error }),
        };
        println!("{value}");
    }
    Ok(())
}
