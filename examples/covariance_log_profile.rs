//! One-thread invented-data sanity profile; stdout is a small JSON recording.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod profile {
    use rustix::time::{ClockId, clock_gettime};
    use sklearn_rust::{Matrix, covariance::CovarianceLogTransform};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    struct Tracked;
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);

    fn add(size: usize) {
        let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
        PEAK.fetch_max(live, Ordering::Relaxed);
    }

    unsafe impl GlobalAlloc for Tracked {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                add(layout.size());
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let next = unsafe { System.realloc(ptr, layout, size) };
            if !next.is_null() {
                if size >= layout.size() {
                    add(size - layout.size());
                } else {
                    LIVE.fetch_sub(layout.size() - size, Ordering::Relaxed);
                }
            }
            next
        }
    }

    #[global_allocator]
    static ALLOC: Tracked = Tracked;

    fn cpu_ns() -> u64 {
        let t = clock_gettime(ClockId::ProcessCPUTime);
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    fn measure<T>(op: impl FnOnce() -> T) -> (T, serde_json::Value) {
        let baseline = LIVE.load(Ordering::Relaxed);
        PEAK.store(baseline, Ordering::Relaxed);
        let cpu = cpu_ns();
        let wall = Instant::now();
        let result = black_box(op());
        let elapsed = wall.elapsed().as_nanos() as u64;
        let cpu = cpu_ns() - cpu;
        let peak = PEAK.load(Ordering::Relaxed).saturating_sub(baseline);
        let retained = LIVE.load(Ordering::Relaxed).saturating_sub(baseline);
        (
            result,
            serde_json::json!({
                "cpu_ns": cpu, "wall_ns": elapsed,
                "peak_above_baseline_bytes": peak,
                "retained_above_baseline_bytes": retained
            }),
        )
    }

    fn covariance(index: usize) -> Matrix {
        let t = (index + 1) as f64;
        let factors = Matrix::from_shape_fn((5, 5), |(i, j)| {
            0.3 * (0.031 * t + 0.37 * i as f64 + 0.19 * j as f64).sin()
                + if i == j { 0.8 } else { 0. }
        });
        let mut matrix = factors.dot(&factors.t());
        matrix.diag_mut().mapv_inplace(|v| v + 0.2);
        matrix
    }

    pub fn run() -> sklearn_rust::Result<()> {
        let calibration: Vec<_> = (0..50).map(covariance).collect();
        let query: Vec<_> = (50..90).map(covariance).collect();
        let builder = CovarianceLogTransform::new();
        let warm = builder.fit(&calibration)?;
        let mut workspace = Default::default();
        drop(warm.transform_with_workspace(&query, &mut workspace)?);
        let mut fit = Vec::with_capacity(6);
        let mut transform = Vec::with_capacity(6);
        for _ in 0..6 {
            let (fitted, sample) = measure(|| builder.fit(&calibration));
            drop(fitted?);
            fit.push(sample);
        }
        let fitted = builder.fit(&calibration)?;
        for _ in 0..6 {
            let (output, sample) =
                measure(|| fitted.transform_with_workspace(&query, &mut workspace));
            assert_eq!(output?.dim(), (40, 15));
            transform.push(sample);
        }
        println!(
            "{}",
            serde_json::json!({
                "schema": 1,
                "case": "invented-covariance-log",
                "sensors": 5,
                "calibration_matrices": 50,
                "query_matrices": 40,
                "calls": 6,
                "workspace_matrix_bytes": workspace.retained_bytes(),
                "output_element_bytes": 40 * 15 * size_of::<f64>(),
                "fit": fit,
                "transform_reused_workspace": transform
            })
        );
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() -> sklearn_rust::Result<()> {
    profile::run()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() {
    eprintln!("This profile needs a process CPU clock on Linux or macOS.");
}
