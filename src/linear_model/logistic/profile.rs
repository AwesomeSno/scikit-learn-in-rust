//! Instrumented native fits only. The installed wheels have no timers.
use super::{Labels, LogisticRegression, Matrix, Result};
use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

thread_local! {
    pub(super) static EVALUATIONS: RefCell<Vec<Duration>> = const { RefCell::new(Vec::new()) };
}

#[test]
#[ignore = "local BenchAtlas inputs; run benchmarks/benchatlas_solver_phases.py"]
fn profile_logistic_fit() -> Result<()> {
    let dim = |key| std::env::var(key).unwrap().parse::<usize>().unwrap();
    let n = dim("BENCHATLAS_ROWS");
    let p = dim("BENCHATLAS_WIDTH");
    let bytes = std::fs::read(std::env::var("BENCHATLAS_TRAIN").unwrap()).unwrap();
    let (chunks, tail) = bytes.as_chunks::<8>();
    assert!(tail.is_empty());
    let mut values = chunks.iter().copied().map(f64::from_le_bytes);
    let x = Matrix::from_shape_vec((n, p), values.by_ref().take(n * p).collect()).unwrap();
    let y = Labels::from_iter(values.by_ref().take(n).map(|v| v as usize));
    let q = Matrix::from_shape_vec((values.len() / p, p), values.collect()).unwrap();
    drop(bytes);
    let spec = LogisticRegression::new().with_tol(1e-4).with_max_iter(500);
    let reference = spec.fit(&x, &y)?;
    let expected = reference.predict_proba(&q)?;
    let packed: Vec<_> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(std::env::var("BENCHATLAS_OUTPUT").unwrap(), packed).unwrap();
    for _ in 0..3 {
        EVALUATIONS.with_borrow_mut(Vec::clear);
        let start = Instant::now();
        let model = spec.fit(&x, &y)?;
        let fit = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let predicted = model.predict_proba(&q)?;
        let response = start.elapsed().as_secs_f64();
        assert_eq!(predicted, expected);
        assert_eq!(model.coef, reference.coef);
        assert_eq!(model.intercept, reference.intercept);
        assert_eq!(model.n_iter, reference.n_iter);
        EVALUATIONS.with_borrow(|times| {
            let calls = times.len();
            let total = times.iter().sum::<Duration>().as_secs_f64();
            println!("solver={},{calls},{total},{fit},{response}", model.n_iter);
        });
    }
    Ok(())
}
