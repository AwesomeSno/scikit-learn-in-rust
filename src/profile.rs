//! Single-worker, ignored BenchAtlas tests. No timers in the library or wheels.
use crate::{Matrix, Vector};
use rustix::time::{ClockId, clock_gettime};
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    time::Instant,
};

pub mod logistic;
pub mod trees;

// Durations in nanoseconds, always [process CPU, elapsed]. The process
// clock covers computation on the Rayon worker as well as the caller.
pub type Pair = [u64; 2];
pub struct Clock(u64, Instant);

fn cpu() -> u64 {
    let t = clock_gettime(ClockId::ProcessCPUTime);
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

impl Clock {
    pub fn start() -> Self {
        Self(cpu(), Instant::now())
    }
    pub fn elapsed(&self) -> Pair {
        let wall = self.1.elapsed();
        [cpu() - self.0, wall.as_nanos() as u64]
    }
}

pub fn input() -> ([usize; 3], Vec<u8>) {
    assert_eq!(rayon::current_num_threads(), 1);
    let shape = serde_json::from_str(&std::env::var("BENCHATLAS_SHAPE").unwrap()).unwrap();
    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).unwrap();
    (shape, raw)
}

pub fn floats(bytes: &mut &[u8], n: usize) -> Vec<f64> {
    let (head, rest) = bytes.split_at(8 * n);
    *bytes = rest;
    head.as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_le_bytes)
        .collect()
}

pub fn dense() -> (Matrix, Vector, Matrix) {
    let ([n, p, m], raw) = input();
    let mut data = raw.as_slice();
    let x = Matrix::from_shape_vec((n, p), floats(&mut data, n * p)).unwrap();
    let y = Vector::from(floats(&mut data, n));
    let q = Matrix::from_shape_vec((m, p), floats(&mut data, m * p)).unwrap();
    assert!(data.is_empty());
    (x, y, q)
}

// Only the coordinator sees the comparison buffers. It discards them once
// it has checked the digests against the public wheel and frozen screen.
pub fn output(values: impl Iterator<Item = f64>) {
    let file = File::create_new(std::env::var("BENCHATLAS_OUTPUT").unwrap()).unwrap();
    let mut out = BufWriter::new(file);
    for v in values {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
    out.flush().unwrap();
}
