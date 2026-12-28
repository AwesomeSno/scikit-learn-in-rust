//! JSON-lines interface for independent numerical checks of the native model.
use serde_json::{Value, json};
use sklearn_rust::{Matrix, covariance::CovarianceLogTransform};
use std::io::{self, BufRead};

fn matrix(value: &Value) -> std::result::Result<Matrix, String> {
    let rows = value.as_array().ok_or("expected matrix rows")?;
    let width = rows
        .first()
        .and_then(Value::as_array)
        .ok_or("expected matrix columns")?
        .len();
    let mut values = Vec::new();
    for row in rows {
        let row = row.as_array().ok_or("expected a matrix row")?;
        if row.len() != width {
            return Err("inconsistent matrix width".into());
        }
        for value in row {
            values.push(value.as_f64().ok_or("expected a finite number")?);
        }
    }
    Matrix::from_shape_vec((rows.len(), width), values).map_err(|error| error.to_string())
}

fn matrices(value: &Value) -> std::result::Result<Vec<Matrix>, String> {
    value
        .as_array()
        .ok_or("expected a matrix list")?
        .iter()
        .map(matrix)
        .collect()
}

fn nested(matrix: &Matrix) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|row| row.to_vec()).collect()
}

fn run(value: &Value) -> std::result::Result<Value, String> {
    let mut config = CovarianceLogTransform::new();
    if let Some(floor) = value.get("floor").filter(|v| !v.is_null()) {
        config.eigenvalue_floor = Some(floor.as_f64().ok_or("expected numeric floor")?);
    }
    let fitted = if let Some(reference) = value.get("reference") {
        config.fit_reference(&matrix(reference)?)
    } else {
        config.fit(&matrices(
            value.get("calibration").ok_or("missing calibration")?,
        )?)
    }
    .map_err(str::to_owned)?;
    let query = matrices(value.get("query").ok_or("missing query")?)?;
    let coordinates = fitted.transform(&query).map_err(str::to_owned)?;
    Ok(json!({"reference": nested(fitted.reference()), "coordinates": nested(&coordinates)}))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let input: Value = serde_json::from_str(&line)?;
        let result = run(&input).unwrap_or_else(|error| json!({"error": error}));
        println!("{}", serde_json::to_string(&result)?);
    }
    Ok(())
}
