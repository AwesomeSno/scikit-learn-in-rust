//! Fresh-process worker for benchmarks/stacking_splits.py.
use sklearn_rust::{
    Matrix, Vector,
    ensemble::{StackingRegressor, SyncTrainer, Trainer},
    linear_model::Ridge,
    model_selection::group_k_fold,
};
use std::{
    cell::RefCell,
    io::{self, Read, Write},
    num::NonZeroUsize,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

const TRAIN: usize = 8645;
const TEST: usize = 8734;
const COLS: usize = 68;
const ALPHAS: [f64; 4] = [1., 10., 100., 1000.];

fn values(n: usize) -> Vec<f64> {
    let mut bytes = vec![0; n * 8];
    io::stdin().lock().read_exact(&mut bytes).unwrap();
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_le_bytes)
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bounded = match std::env::args().nth(1).as_deref() {
        Some("serial") => false,
        Some("bounded") => true,
        _ => return Err("run benchmarks/stacking_splits.py with the release binary".into()),
    };
    let x = Matrix::from_shape_vec((TRAIN, COLS), values(TRAIN * COLS))?;
    let y = Vector::from_vec(values(TRAIN));
    let groups: Vec<_> = values(TRAIN).into_iter().map(|v| v as usize).collect();
    let q = Matrix::from_shape_vec((TEST, COLS), values(TEST * COLS))?;
    let splits = group_k_fold(&groups, 5, 71)?;
    let fits = Arc::new(AtomicUsize::new(0));
    let ridge = |alpha| -> SyncTrainer<f64> {
        let fits = Arc::clone(&fits);
        Box::new(move |x, y| {
            fits.fetch_add(1, Relaxed);
            let model = Ridge::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| model.predict(q)))
        })
    };
    let seen = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = Rc::clone(&seen);
    let meta = ridge(1.);
    let serial = StackingRegressor {
        folds: splits.len(),
        base: ALPHAS
            .into_iter()
            .map(|a| -> Trainer<f64> { ridge(a) })
            .collect(),
        final_estimator: Box::new(move |z, y| {
            capture.borrow_mut().clone_from(z);
            meta(z, y)
        }),
    };
    let base = ALPHAS.map(ridge);
    let width = NonZeroUsize::new(2).unwrap();
    let mut times = Vec::new();
    let mut reference = None;
    for trial in 0..4 {
        let start = Instant::now();
        let stack = if bounded {
            StackingRegressor::fit_bounded_with_splits(
                &splits,
                Some(&groups),
                &base,
                &serial.final_estimator,
                width,
                &x,
                &y,
            )?
        } else {
            serial.fit_with_splits(&x, &y, &splits, Some(&groups))?
        };
        let fit = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let prediction = if bounded {
            stack.predict_bounded(&q, width)?
        } else {
            stack.predict(&q)?
        };
        let predict = start.elapsed().as_secs_f64() * 1000.;
        let calls = fits.swap(0, Relaxed);
        assert_eq!(calls, (splits.len() + 1) * base.len() + 1);
        if trial == 0 {
            reference = Some((seen.borrow().clone(), prediction));
        } else {
            let (columns, output) = reference.as_ref().unwrap();
            assert_eq!(columns, &*seen.borrow());
            assert_eq!(output, &prediction);
            times.push((fit, predict, calls));
        }
    }
    let (columns, prediction) = reference.unwrap();
    let mut fold = vec![u8::MAX; TRAIN];
    for (i, split) in splits.iter().enumerate() {
        for &row in &split.test {
            fold[row] = i as u8;
        }
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "{}", serde_json::to_string(&times)?)?;
    out.write_all(&fold)?;
    for value in columns.iter().chain(&prediction) {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
