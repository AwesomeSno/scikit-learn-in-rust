//! Isolated synthetic resource checks. See docs/research/grouped-statistics.md.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector,
    linear_model::GroupedRidge,
    metrics::{PairedAucBootstrap, roc_auc_score_with_sample_weight},
    survival::RiskSet,
};
use std::{hint::black_box, time::Instant};

fn time(mut run: impl FnMut() -> Result<f64>) -> Result<()> {
    for _ in 0..3 {
        let start = Instant::now();
        let value = black_box(run()?);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        println!("{elapsed:.6} {value:.15}");
    }
    Ok(())
}

fn ridge(groups: usize, n: usize) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(766);
    let x = Matrix::from_shape_fn((n, 8), |_| rng.random::<f64>());
    let y = Vector::from_shape_fn(n, |i| x[[i, 0]] + rng.random::<f64>());
    let ids: Vec<_> = (0..n).map(|i| i % groups).collect();
    let solver = GroupedRidge {
        alpha: 1.,
        residual_variance: 1.,
        shared_variance: 1.,
    };
    time(|| Ok(solver.fit(&x, &y, &ids)?.coef[0]))
}

fn risk(copy: bool) -> Result<()> {
    let x = Matrix::from_shape_fn((24_576, 64), |(i, j)| ((i + j) % 47) as f64);
    let durations = vec![8.; x.nrows()];
    let events = vec![false; x.nrows()];
    time(|| {
        let set = RiskSet::new(&durations, &events, &[1., 2., 3., 4., 5., 6., 7., 8.])?;
        if copy {
            let ids: Vec<_> = set.rows().map(|r| r.row).collect();
            let expanded = black_box(x.select(Axis(0), &ids));
            Ok(expanded.column(0).sum())
        } else {
            Ok(set.rows().map(|r| x[[r.row, 0]]).sum())
        }
    })
}

fn auc(cached: bool, tied: bool) -> Result<()> {
    const GROUPS: usize = 256;
    const N: usize = 4096;
    let mut rng = StdRng::seed_from_u64(768);
    let y = Labels::from_shape_fn(N, |i| i % 2);
    let mut score = || {
        Vector::from_shape_fn(N, |_| {
            let s = rng.random::<f64>();
            if tied { (s * 16.).floor() } else { s }
        })
    };
    let (a, b) = (score(), score());
    let groups: Vec<_> = (0..N).map(|i| i / 16).collect();
    time(|| {
        let mut rng = StdRng::seed_from_u64(42);
        let draws = (0..2000).map(|_| {
            let mut m = [0usize; GROUPS];
            for _ in 0..GROUPS {
                m[rng.random_range(0..GROUPS)] += 1;
            }
            m
        });
        if cached {
            let plan = PairedAucBootstrap::new(&y, &a, &b, &groups)?;
            let report = plan.resample(draws)?;
            assert_eq!(report.valid, 2000);
            Ok(report.quantile(0.5)?.unwrap())
        } else {
            let mut w = Vector::zeros(N);
            let mut gaps = Vec::with_capacity(2000);
            for m in draws {
                for (weight, &g) in w.iter_mut().zip(&groups) {
                    *weight = m[g] as f64;
                }
                gaps.push(
                    roc_auc_score_with_sample_weight(&y, &a, &w)?
                        - roc_auc_score_with_sample_weight(&y, &b, &w)?,
                );
            }
            gaps.sort_unstable_by(f64::total_cmp);
            Ok((gaps[999] + gaps[1000]) * 0.5)
        }
    })
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("small") => ridge(1024, 4096),
        Some("medium") => ridge(4096, 16384),
        Some("large") => ridge(16384, 65536),
        Some("long") => ridge(1, 65536),
        Some("lazy") => risk(false),
        Some("copy") => risk(true),
        Some("ties") => auc(true, true),
        Some("ties-weighted") => auc(false, true),
        Some("continuous") => auc(true, false),
        Some("continuous-weighted") => auc(false, false),
        _ => Err(
            "choose small, medium, large, long, lazy, copy, ties, ties-weighted, continuous or continuous-weighted",
        ),
    }
}
