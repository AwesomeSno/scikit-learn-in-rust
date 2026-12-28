//! Line-oriented adapter for the independent rational comparison.
use sklearn_rust::{Labels, Vector, metrics::PairedAveragePrecisionBootstrap};
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let input: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let integers = |key: &str| -> Vec<usize> {
            input[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
                .collect()
        };
        let floats = |key: &str| -> Vector {
            Vector::from_iter(
                input[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap()),
            )
        };
        let y = Labels::from(integers("y"));
        let first = floats("first");
        let second = floats("second");
        let groups = integers("groups");
        let counts = integers("counts");
        let plan = PairedAveragePrecisionBootstrap::new(&y, &first, &second, &groups).unwrap();
        let report = plan.resample([counts.as_slice()]).unwrap();
        println!(
            "{}",
            serde_json::json!({
                "groups": plan.groups(),
                "difference": plan.difference(&counts).unwrap(),
                "observed": report.observed,
                "wins": report.wins,
                "ties": report.ties,
                "losses": report.losses,
                "undefined": report.undefined,
            })
        );
    }
}
