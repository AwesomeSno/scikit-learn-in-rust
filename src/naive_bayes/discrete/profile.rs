//! Time the training stages in place. Replay the fused query as two passes
//! using the same sparse accumulator, normalizer and final exponential.
use super::{Likelihood, MultinomialNB, add_sparse_counts};
use crate::{
    Axis, Labels, Matrix, Result,
    csr::CsrMatrix,
    naive_bayes::normalize_log,
    profile::{Clock, Pair, floats, input, output},
};
use rayon::prelude::*;
use serde_json::json;
use std::cell::RefCell;

thread_local! {
    static FIT: RefCell<Option<Vec<Pair>>> = const { RefCell::new(None) };
}

pub(super) fn start() -> Option<Clock> {
    FIT.with_borrow(|times| times.as_ref().map(|_| Clock::start()))
}

pub(super) fn next(timer: Option<Clock>) -> Option<Clock> {
    timer.map(|clock| {
        let elapsed = clock.elapsed();
        FIT.with_borrow_mut(|t| t.as_mut().unwrap().push(elapsed));
        Clock::start()
    })
}

pub(super) struct Tables(pub Option<Clock>);

impl Drop for Tables {
    fn drop(&mut self) {
        if let Some(clock) = &self.0 {
            let elapsed = clock.elapsed();
            FIT.with_borrow_mut(|t| t.as_mut().unwrap().push(elapsed));
        }
    }
}

fn csr(bytes: &mut &[u8], n: usize, p: usize) -> Result<CsrMatrix> {
    let mut indices = |len| {
        let (head, rest) = bytes.split_at(4 * len);
        *bytes = rest;
        head.as_chunks::<4>()
            .0
            .iter()
            .map(|&v| usize::try_from(i32::from_le_bytes(v)).unwrap())
            .collect::<Vec<_>>()
    };
    let offsets = indices(n + 1);
    let count = offsets[n];
    CsrMatrix::new((n, p), offsets, indices(count), floats(bytes, count))
}

#[test]
#[ignore = "local BenchAtlas inputs; run benchmarks/benchatlas_native.py"]
fn nb() -> Result<()> {
    let ([n, p, m], raw) = input();
    let mut bytes = raw.as_slice();
    let x = csr(&mut bytes, n, p)?;
    let y = Labels::from_iter(floats(&mut bytes, n).into_iter().map(|v| v as usize));
    let q = csr(&mut bytes, m, p)?;
    assert!(bytes.is_empty());
    drop(raw);
    let spec = MultinomialNB::new(0.1);
    let reference = spec.fit(&x, &y)?;
    let expected = reference.predict_proba(&q)?;
    output(expected.iter().chain(reference.feature_count()).copied());
    for round in 0..4 {
        FIT.set(Some(Vec::with_capacity(3)));
        let start = Clock::start();
        let model = spec.fit_with_classes(&x, &y, reference.classes())?;
        let fit = start.elapsed();
        let parts = FIT.take().unwrap();
        assert_eq!(parts.len(), 3);
        let start = Clock::start();
        let predicted = model.predict_proba(&q)?;
        let predict = start.elapsed();
        assert_eq!(predicted, expected);
        assert_eq!(model.feature_count(), reference.feature_count());
        assert_eq!(model.class_log_prior(), reference.class_log_prior());
        assert_eq!(model.feature_log_prob(), reference.feature_log_prob());

        let start = Clock::start();
        Likelihood::Counts.validate((&q).into())?;
        let query_check = start.elapsed();
        let weights = model.feature_log_prob();
        let classes = model.classes().len();
        assert_eq!(weights.strides(), [1, classes as isize]);
        let packed = weights.as_slice_memory_order().unwrap();
        let start = Clock::start();
        let mut scores = Matrix::zeros((m, classes));
        scores
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, mut row)| {
                row.assign(model.class_log_prior());
                add_sparse_counts(row.as_slice_mut().unwrap(), packed, q.row(i));
            });
        let accumulate = start.elapsed();
        let start = Clock::start();
        scores
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .try_for_each(normalize_log)?;
        let normalized = scores.mapv_into(f64::exp);
        let normalize = start.elapsed();
        assert_eq!(normalized, predicted);
        if round > 0 {
            let trial = json!({"fit":fit, "predict":predict, "train_check":parts[0],
                               "counts":parts[1], "tables":parts[2], "query_check":query_check,
                               "accumulate":accumulate, "normalize":normalize});
            println!("\ntrial={trial}");
        }
    }
    Ok(())
}
