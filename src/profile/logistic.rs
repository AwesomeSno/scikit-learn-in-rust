use super::{Clock, Pair, dense, output};
use crate::{Result, linear_model::LogisticRegression};
use serde_json::json;
use std::cell::RefCell;

#[derive(Default)]
struct Trace {
    calls: Vec<Pair>,
    // End offset into calls, acceptance of the last trial, inclusive duration.
    searches: Vec<(usize, bool, Pair)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub fn start() -> Option<Clock> {
    TRACE.with_borrow(|t| t.as_ref().map(|_| Clock::start()))
}

pub struct Evaluation(Clock);

pub fn evaluation() -> Option<Evaluation> {
    start().map(Evaluation)
}

impl Drop for Evaluation {
    fn drop(&mut self) {
        let elapsed = self.0.elapsed();
        TRACE.with_borrow_mut(|t| t.as_mut().unwrap().calls.push(elapsed));
    }
}

pub fn finish(start: Option<Clock>, accepted: bool) {
    if let Some(clock) = start {
        let elapsed = clock.elapsed();
        TRACE.with_borrow_mut(|t| {
            let t = t.as_mut().unwrap();
            t.searches.push((t.calls.len(), accepted, elapsed));
        });
    }
}

#[test]
#[ignore = "local BenchAtlas inputs; run benchmarks/benchatlas_native.py"]
fn linear() -> Result<()> {
    let (x, targets, q) = dense();
    let y = targets.mapv(|v| v as usize);
    let spec = LogisticRegression::new().with_tol(1e-4).with_max_iter(500);
    let reference = spec.fit(&x, &y)?;
    let expected = reference.predict_proba(&q)?;
    output(expected.iter().copied());
    for _ in 0..3 {
        TRACE.set(Some(Trace::default()));
        let start = Clock::start();
        let model = spec.fit(&x, &y)?;
        let fit = start.elapsed();
        let trace = TRACE.take().unwrap();
        let start = Clock::start();
        let predicted = model.predict_proba(&q)?;
        let predict = start.elapsed();
        assert_eq!(model.n_iter, reference.n_iter);
        assert_eq!(model.stop_reason(), reference.stop_reason());
        assert_eq!(model.classes(), reference.classes());
        assert_eq!(model.weight_matrix(), reference.weight_matrix());
        assert_eq!(model.intercept_vec(), reference.intercept_vec());
        assert_eq!(predicted, expected);
        assert_eq!(trace.searches.iter().filter(|s| s.1).count(), model.n_iter);
        let trial = json!({"fit": fit, "predict": predict, "steps": model.n_iter,
                           "calls": trace.calls, "searches": trace.searches});
        println!("\ntrial={trial}");
    }
    Ok(())
}
