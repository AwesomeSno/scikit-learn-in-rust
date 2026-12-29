//! JSON-lines probe for independent shortlist-cost checks.
use sklearn_rust::{
    Matrix, Vector,
    metrics::{DecisionScoreOrder, ranked_decision_costs},
};
use std::io::{self, BufRead};

type Case = (
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<usize>,
    bool,
    Option<Vec<f64>>,
);

fn matrix(rows: Vec<Vec<f64>>) -> std::result::Result<Matrix, String> {
    let width = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != width) {
        return Err("ragged matrix".into());
    }
    let count = rows.len();
    Matrix::from_shape_vec((count, width), rows.into_iter().flatten().collect())
        .map_err(|e| e.to_string())
}

fn evaluate(line: &str) -> std::result::Result<serde_json::Value, String> {
    let (cost, score, cutoffs, higher, weights): Case =
        serde_json::from_str(line).map_err(|e| e.to_string())?;
    let cost = matrix(cost)?;
    let score = matrix(score)?;
    let weights = weights.map(Vector::from_vec);
    let direction = if higher {
        DecisionScoreOrder::HigherFirst
    } else {
        DecisionScoreOrder::LowerFirst
    };
    let report = ranked_decision_costs(&cost, &score, &cutoffs, direction, weights.as_ref())
        .map_err(str::to_owned)?;
    let cuts: Vec<_> = report
        .cutoffs
        .iter()
        .map(|cut| {
            serde_json::json!({
                "cutoff": cut.cutoff,
                "evaluated_actions": cut.evaluated_actions,
                "realized_cost": cut.realized_cost,
                "oracle_cost": cut.oracle_cost,
                "excess_cost": cut.excess_cost,
                "weighted_mean_excess": cut.weighted_mean_excess,
                "optimal_rows": cut.optimal_rows,
                "weighted_optimal_rows": cut.weighted_optimal_rows,
                "chosen_actions": cut.chosen_actions,
                "chosen_costs": cut.chosen_costs,
                "row_excesses": cut.row_excesses
            })
        })
        .collect();
    Ok(serde_json::json!({
        "total_weight": report.total_weight,
        "oracle_costs": report.oracle_costs,
        "cutoffs": cuts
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
