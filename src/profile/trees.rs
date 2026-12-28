use super::{Clock, dense, output};
use crate::{
    Matrix, Result,
    tree::{
        Node, Tree,
        forest::{ExtraTreesClassifier, ExtraTreesRegressor, Forest},
    },
};
use serde_json::json;
use std::{
    cell::RefCell,
    ops::Deref,
    time::{Duration, Instant},
};

// Use elapsed time for the short per-node intervals. Reading the process
// clock at every node would dominate the small allocations.
#[derive(Default)]
struct Trace {
    nodes: usize,
    growths: usize,
    scans: usize,
    candidates: usize,
    range_rows: usize,
    threshold_rows: usize,
    stats: Duration,
    storage: Duration,
    growth: Duration,
    search: Duration,
}

thread_local! {
    static TRACE: RefCell<Trace> = RefCell::default();
}

pub fn search(start: Instant, rows: usize, scans: usize, candidates: usize) {
    let elapsed = start.elapsed();
    TRACE.with_borrow_mut(|t| {
        t.search += elapsed;
        t.scans += scans;
        t.candidates += candidates;
        t.range_rows += rows * scans;
        t.threshold_rows += rows * candidates;
    });
}

pub fn stats(start: Instant) {
    let elapsed = start.elapsed();
    TRACE.with_borrow_mut(|t| t.stats += elapsed);
}

pub struct Storage(usize, Instant);

impl Storage {
    pub fn start(capacity: usize) -> Self {
        Self(capacity, Instant::now())
    }
    pub fn record(self, capacity: usize) {
        let elapsed = self.1.elapsed();
        TRACE.with_borrow_mut(|t| {
            t.nodes += 1;
            t.storage += elapsed;
            if capacity != self.0 {
                t.growths += 1;
                t.growth += elapsed;
            }
        });
    }
}

fn same_tree(left: &Tree, right: &Tree) {
    assert_eq!(left.depth(), right.depth());
    assert_eq!(left.nodes().len(), right.nodes().len());
    for (a, b) in left.nodes().iter().zip(right.nodes()) {
        match (a, b) {
            (Node::Leaf(x), Node::Leaf(y)) => assert_eq!(x, y),
            (
                Node::Split {
                    feature: i,
                    threshold: x,
                    missing_left: l,
                    right: r,
                },
                Node::Split {
                    feature: j,
                    threshold: y,
                    missing_left: m,
                    right: s,
                },
            ) => {
                assert_eq!((i, x.to_bits(), l, r), (j, y.to_bits(), m, s));
            }
            _ => panic!("different node kinds"),
        }
    }
}

fn measure<M: Deref<Target = Forest>>(
    x: &Matrix,
    train: impl Fn(&Matrix) -> Result<M>,
    predict: impl Fn(&M) -> Result<Matrix>,
) -> Result<()> {
    let copy = || x.t().as_standard_layout().into_owned().reversed_axes();
    let reference = train(&copy())?;
    let expected = predict(&reference)?;
    let leaves = reference.apply(x)?;
    output(
        expected
            .iter()
            .copied()
            .chain(leaves.iter().map(|&i| i as f64)),
    );
    for _ in 0..3 {
        let start = Clock::start();
        let columns = copy();
        let layout = start.elapsed();
        TRACE.take();
        let start = Clock::start();
        let model = train(&columns)?;
        let fit = start.elapsed();
        let t = TRACE.take();
        let start = Clock::start();
        let predicted = predict(&model)?;
        let predict = start.elapsed();
        assert_eq!(predicted, expected);
        assert_eq!(model.trees().len(), 32);
        for (a, b) in model.trees().iter().zip(reference.trees()) {
            same_tree(a, b);
        }
        let depths: Vec<_> = model.trees().iter().map(Tree::depth).collect();
        let leaves: Vec<_> = model.trees().iter().map(Tree::n_leaves).collect();
        assert_eq!(t.nodes, 2 * leaves.iter().sum::<usize>() - 32);
        let trial = json!({
            "layout": layout, "fit": fit, "predict": predict, "depths": depths, "leaves": leaves,
            "nodes": t.nodes, "growths": t.growths, "scans": t.scans, "candidates": t.candidates,
            "range_rows": t.range_rows, "threshold_rows": t.threshold_rows,
            "stats_ns": t.stats.as_nanos(), "storage_ns": t.storage.as_nanos(),
            "growth_ns": t.growth.as_nanos(), "search_ns": t.search.as_nanos()
        });
        println!("\ntrial={trial}");
    }
    Ok(())
}

#[test]
#[ignore = "local BenchAtlas inputs; run benchmarks/benchatlas_native.py"]
fn extra() -> Result<()> {
    let (x, y, q) = dense();
    // Keep the thread-local counters on the same worker as every tree.
    rayon::scope(|_| {
        if std::env::var("BENCHATLAS_METHOD").unwrap() == "predict_proba" {
            let labels = y.mapv(|v| v as usize);
            let spec = ExtraTreesClassifier::new()
                .with_n_estimators(32)
                .with_max_depth(Some(16))
                .with_random_state(42);
            measure(&x, |a| spec.fit(a, &labels), |m| m.predict_proba(&q))
        } else {
            let spec = ExtraTreesRegressor::new()
                .with_n_estimators(32)
                .with_max_depth(Some(16))
                .with_random_state(42);
            measure(
                &x,
                |a| spec.fit(a, &y),
                |m| Ok(m.predict(&q)?.insert_axis(crate::Axis(1))),
            )
        }
    })
}
