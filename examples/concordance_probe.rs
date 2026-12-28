//! Line-oriented adapter for the optional independent lifelines check.
use sklearn_rust::survival::{RiskDirection, within_stratum_concordance};
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let input: serde_json::Value = serde_json::from_str(&line).unwrap();
        let floats = |key: &str| -> Vec<f64> {
            input[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        };
        let event: Vec<_> = input["event"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let group: Vec<_> = input["group"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let direction = if input["lower"].as_bool().unwrap() {
            RiskDirection::LowerIsEarlier
        } else {
            RiskDirection::HigherIsEarlier
        };
        let report =
            within_stratum_concordance(&floats("time"), &event, &floats("risk"), &group, direction)
                .unwrap();
        let groups: Vec<_> = report
            .groups
            .iter()
            .map(|g| {
                serde_json::json!({
                    "group": g.group,
                    "counts": [g.counts.comparable, g.counts.concordant,
                               g.counts.discordant, g.counts.tied],
                    "score": g.counts.score,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "groups": groups,
                "supported": report.supported_groups,
                "unsupported": report.unsupported_groups,
                "macro": report.macro_score,
                "pair_weighted": report.pair_weighted_score,
            })
        );
    }
}
