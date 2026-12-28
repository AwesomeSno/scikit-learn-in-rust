//! Matched one-thread synthetic comparison; write stdout to a fresh recording.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod profile {
    use rustix::time::{ClockId, clock_gettime};
    use sklearn_rust::{
        Labels, Vector,
        metrics::{PairedAveragePrecisionBootstrap, average_precision_score_with_sample_weight},
    };
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    const N: usize = 512;
    const GROUPS: usize = 32;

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

    struct Measurement {
        clocks: [u64; 2],
        peak: usize,
        retained: usize,
    }

    fn measure<T>(op: impl FnOnce() -> T) -> (T, Measurement) {
        let baseline = LIVE.load(Ordering::Relaxed);
        PEAK.store(baseline, Ordering::Relaxed);
        let cpu = cpu_ns();
        let wall = Instant::now();
        let result = black_box(op());
        let elapsed = [cpu_ns() - cpu, wall.elapsed().as_nanos() as u64];
        let peak = PEAK.load(Ordering::Relaxed).saturating_sub(baseline);
        let retained = LIVE.load(Ordering::Relaxed).saturating_sub(baseline);
        (
            result,
            Measurement {
                clocks: elapsed,
                peak,
                retained,
            },
        )
    }

    fn next_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn scalar(
        y: &Labels,
        a: &Vector,
        b: &Vector,
        groups: &[usize],
        draws: &[[usize; GROUPS]],
        weights: &mut Vector,
    ) -> f64 {
        let mut sum = 0.;
        for draw in draws {
            for (weight, &group) in weights.iter_mut().zip(groups) {
                *weight = draw[group] as f64;
            }
            let first = average_precision_score_with_sample_weight(y, a, weights).unwrap();
            let second = average_precision_score_with_sample_weight(y, b, weights).unwrap();
            sum += first - second;
        }
        sum
    }

    fn cached(plan: &PairedAveragePrecisionBootstrap, draws: &[[usize; GROUPS]]) -> f64 {
        draws
            .iter()
            .map(|draw| plan.difference(draw).unwrap().unwrap())
            .sum()
    }

    fn emit(
        case: &str,
        stage: &str,
        mode: &str,
        round: usize,
        call: usize,
        measurement: Measurement,
    ) {
        println!(
            "{}",
            serde_json::json!({
                "case": case, "stage": stage, "mode": mode, "round": round,
                "call": call, "cpu_ns": measurement.clocks[0], "wall_ns": measurement.clocks[1],
                "peak_above_baseline_bytes": measurement.peak,
                "retained_above_baseline_bytes": measurement.retained,
            })
        );
    }

    pub fn run() {
        assert_eq!(std::env::var("RAYON_NUM_THREADS").as_deref(), Ok("1"));
        let pilot = std::env::args().nth(1).as_deref() == Some("--pilot");
        let (rounds, calls, attempts) = if pilot { (1, 1, 100) } else { (6, 3, 4_000) };
        let groups: Vec<_> = (0..N).map(|i| i % GROUPS).collect();
        let y = Labels::from_iter(
            (0..N).map(|i| usize::from(i < GROUPS || (i * 7919 + 123) % 101 < 17)),
        );
        let mut state = 802;
        let draws: Vec<_> = (0..attempts)
            .map(|_| {
                let mut count = [0; GROUPS];
                for _ in 0..GROUPS {
                    count[next_random(&mut state) as usize % GROUPS] += 1;
                }
                count
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "schema":"paired-ap-profile-v1", "rows":N, "groups":GROUPS,
                "attempts_per_call":attempts, "rounds":rounds, "calls":calls,
                "seed":802, "pilot":pilot,
            })
        );
        for case in ["few", "many"] {
            let scores = |multiplier: usize, offset: usize| {
                Vector::from_iter((0..N).map(|i| {
                    let rank = (i * multiplier + offset) % N;
                    if case == "few" {
                        (rank % 16) as f64
                    } else {
                        rank as f64
                    }
                }))
            };
            let a = scores(2053, 17);
            let b = scores(3011, 53);
            let plan = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups).unwrap();
            let mut weights = Vector::zeros(N);
            let mut max_error = 0f64;
            for draw in &draws {
                let fast = plan.difference(draw).unwrap().unwrap();
                let reference = scalar(
                    &y,
                    &a,
                    &b,
                    &groups,
                    std::slice::from_ref(draw),
                    &mut weights,
                );
                assert!(
                    (fast - reference).abs() < 1e-11,
                    "{case}: {fast} != {reference}"
                );
                max_error = max_error.max((fast - reference).abs());
            }
            println!(
                "{}",
                serde_json::json!({
                    "case": case, "stage": "quality", "verified_draws": draws.len(),
                    "thresholds": if case == "few" { 16 } else { N },
                    "max_absolute_error": max_error,
                })
            );
            black_box(cached(&plan, &draws));
            black_box(scalar(&y, &a, &b, &groups, &draws, &mut weights));
            for round in 0..rounds {
                let order = if round % 2 == 0 {
                    ["cached", "scalar"]
                } else {
                    ["scalar", "cached"]
                };
                for mode in order {
                    for call in 0..calls {
                        if mode == "cached" {
                            let (model, measurement) = measure(|| {
                                PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups).unwrap()
                            });
                            emit(case, "setup", mode, round, call, measurement);
                            drop(model);
                        } else {
                            let (scratch, measurement) = measure(|| Vector::zeros(N));
                            emit(case, "setup", mode, round, call, measurement);
                            drop(scratch);
                        }
                    }
                }
                for mode in order {
                    for call in 0..calls {
                        let (_, measurement) = if mode == "cached" {
                            measure(|| cached(&plan, &draws))
                        } else {
                            measure(|| scalar(&y, &a, &b, &groups, &draws, &mut weights))
                        };
                        emit(case, "draws", mode, round, call, measurement);
                    }
                }
            }
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn main() {
    profile::run();
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn main() {
    eprintln!("This profile needs a process CPU clock on macOS or Linux.");
}
