//! JSON-lines probe for independent fixed-prediction AUC decomposition checks.
use sklearn_rust::{
    Labels, Vector,
    metrics::{AucPairPartition, PairedAucBootstrap},
};
use std::io::{self, BufRead};

type Case = (Vec<usize>, Vec<f64>, Vec<f64>, Vec<usize>);

fn part(value: &AucPairPartition) -> serde_json::Value {
    serde_json::json!([
        value.pairs,
        value.double_credit_change,
        value.conditional_change,
        value.pooled_contribution
    ])
}

fn evaluate(line: &str) -> std::result::Result<serde_json::Value, String> {
    let (y, first, second, groups): Case = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let plan = PairedAucBootstrap::new(
        &Labels::from_vec(y),
        &Vector::from_vec(first),
        &Vector::from_vec(second),
        &groups,
    )
    .map_err(str::to_owned)?;
    let report = plan.decompose();
    let cells = plan
        .prepare_draws()
        .map(|table| {
            table
                .group_pairs()
                .map(|cell| {
                    serde_json::json!([
                        cell.positive_group,
                        cell.negative_group,
                        cell.pairs,
                        cell.double_credit_change
                    ])
                })
                .collect::<Vec<_>>()
        })
        .ok();
    Ok(serde_json::json!({
        "groups": plan.groups(),
        "within": part(&report.within),
        "between": part(&report.between),
        "total": part(&report.total),
        "cells": cells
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
