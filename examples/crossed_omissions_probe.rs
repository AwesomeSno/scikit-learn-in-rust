//! JSON-lines probe for independent crossed-omission checks.
use sklearn_rust::{
    Vector,
    metrics::{CrossedAxisOmission, CrossedPairedRegressionBootstrap, RegressionChange},
};
use std::io::{self, BufRead};

type Case = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>);

fn pair(change: Option<RegressionChange>) -> Option<[f64; 2]> {
    change.map(|value| [value.mae, value.rmse])
}

fn axes(
    entries: impl Iterator<Item = sklearn_rust::Result<CrossedAxisOmission>>,
) -> std::result::Result<Vec<serde_json::Value>, String> {
    entries
        .map(|entry| {
            let entry = entry.map_err(str::to_owned)?;
            Ok(serde_json::json!([
                entry.key,
                entry.omitted_rows,
                entry.retained_rows,
                pair(entry.change)
            ]))
        })
        .collect()
}

fn evaluate(line: &str) -> std::result::Result<serde_json::Value, String> {
    let (y, first, second, left, right): Case =
        serde_json::from_str(line).map_err(|e| e.to_string())?;
    let plan = CrossedPairedRegressionBootstrap::new(
        &Vector::from_vec(y),
        &Vector::from_vec(first),
        &Vector::from_vec(second),
        &left,
        &right,
    )
    .map_err(str::to_owned)?;
    let cells = plan
        .leave_one_intersection_out()
        .map(|entry| {
            let entry = entry.map_err(str::to_owned)?;
            Ok(serde_json::json!([
                entry.left_key,
                entry.right_key,
                entry.omitted_rows,
                entry.retained_rows,
                pair(entry.change)
            ]))
        })
        .collect::<std::result::Result<Vec<_>, String>>()?;
    Ok(serde_json::json!({
        "observed": pair(Some(plan.observed())),
        "cells": cells,
        "left": axes(plan.leave_one_left_out())?,
        "right": axes(plan.leave_one_right_out())?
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
