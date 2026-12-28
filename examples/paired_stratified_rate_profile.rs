//! Invented-data allocation and timing sanity profile for stratified rates.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod profile {
    use rustix::time::{ClockId, clock_gettime};
    use sklearn_rust::metrics::PairedStratifiedRateBootstrap;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    const GROUPS: usize = 10_000;
    const STRATA: usize = 10;
    const DRAWS: usize = 2_000;
    const SEED: u32 = 811;
    const CALLS: usize = 6;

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

    fn group(index: usize) -> [u64; 4] {
        let n = if index.is_multiple_of(23) {
            0
        } else {
            30 + index * 17 % 71
        } as u64;
        let m = if index.is_multiple_of(19) {
            0
        } else {
            25 + index * 29 % 73
        } as u64;
        let a = n * (30 + index as u64 % 41) / 100;
        let b = m * (32 + (index as u64 * 7) % 37) / 100;
        [a, n, b, m]
    }

    pub fn run() -> sklearn_rust::Result<()> {
        let groups: Vec<_> = (0..GROUPS).map(group).collect();
        let strata: Vec<_> = (0..GROUPS).map(|i| i % STRATA).collect();
        let warm = PairedStratifiedRateBootstrap::new(&groups, &strata)?;
        assert_eq!(warm.stratum_count(), STRATA);
        drop(warm.sample(16, SEED)?);
        let mut preprocessing = Vec::with_capacity(CALLS);
        let mut sampling = Vec::with_capacity(CALLS);
        for _ in 0..CALLS {
            let (model, sample) = measure(|| PairedStratifiedRateBootstrap::new(&groups, &strata));
            let model = model?;
            assert_eq!(model.observed(), warm.observed());
            drop(model);
            preprocessing.push(sample);
        }
        let mut outcomes = None;
        for _ in 0..CALLS {
            let (report, sample) = measure(|| warm.sample(DRAWS, SEED));
            let report = report?;
            assert_eq!(report.attempted, DRAWS);
            assert_eq!(report.valid + report.undefined, DRAWS);
            assert_eq!(report.wins + report.ties + report.losses, report.valid);
            let counts = [
                report.valid,
                report.undefined,
                report.wins,
                report.ties,
                report.losses,
            ];
            if let Some(previous) = outcomes {
                assert_eq!(previous, counts);
            }
            outcomes = Some(counts);
            drop(report);
            sampling.push(sample);
        }
        let [valid, undefined, wins, ties, losses] = outcomes.unwrap();
        println!(
            "{}",
            serde_json::json!({
                "schema": 1, "case": "invented-paired-stratified-rates",
                "groups": GROUPS, "strata": STRATA, "draws": DRAWS,
                "seed": SEED, "calls": CALLS, "observed": warm.observed(),
                "outcomes": {
                    "valid": valid, "undefined": undefined,
                    "wins": wins, "ties": ties, "losses": losses
                },
                "preprocessing": preprocessing, "sampling": sampling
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
