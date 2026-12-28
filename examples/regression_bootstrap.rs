//! Unequal item sizes, fixed predictions. See docs/research/grouped-statistics.md.
use sklearn_rust::{Result, Vector, metrics::PairedRegressionBootstrap};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    let mode = std::env::args().nth(1);
    let (n, groups) = match mode.as_deref() {
        Some("few") => (16384, 16),
        Some("medium") => (16384, 128),
        Some("many") => (16384, 1024),
        Some("long") => (65536, 128),
        _ => return Err("choose few, medium, many or long"),
    };
    // Half the items have a single reading. The others divide the rest.
    let keys: Vec<_> = (0..n)
        .map(|i| {
            if i < groups {
                i
            } else {
                groups / 2 + i % (groups / 2)
            }
        })
        .collect();
    let y = Vector::from_shape_fn(n, |i| 1e9 + (i % 123) as f64);
    let forecast =
        |stride| Vector::from_shape_fn(n, |i| y[i] + ((i * stride % 101) as f64 - 50.) / 16.);
    let (incumbent, candidate) = (forecast(37), forecast(59));
    for _ in 0..3 {
        let start = Instant::now();
        let plan = PairedRegressionBootstrap::new(&y, &incumbent, &candidate, &keys)?;
        let report = black_box(plan.sample(2000, 42)?);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!((report.items, report.defined), (groups, 2000));
        println!("{elapsed:.6} {}", report.joint[2][2]);
    }
    Ok(())
}
