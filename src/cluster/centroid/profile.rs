//! Replay the short, unweighted v9 cases. Keep clocks out of release wheels.
use super::{Batch, Distances, Matrix, Result, Tiles, nearest_labels, shift};
use crate::profile::{Clock, floats, input, output};
use serde_json::json;

#[test]
#[ignore = "requires the BenchAtlas short-row coordinator and one Rayon worker"]
fn short_rows() -> Result<()> {
    let ([n, p, m], raw) = input();
    assert!(matches!((n, p, m), (1797, 64, 1797) | (60000, 32, 10000)));
    let mut bytes = raw.as_slice();
    let mut matrix =
        |rows| Matrix::from_shape_vec((rows, p), floats(&mut bytes, rows * p)).unwrap();
    let x = matrix(n);
    let q = matrix(m);
    let initial = matrix(10);
    assert!(bytes.is_empty());
    drop(raw);
    let batch = Batch::new((&x).into(), None)?;
    let threshold = batch.tolerance(1e-4)?;
    let (expected, fit, iterations) = batch.lloyd(initial.clone(), 30, threshold)?;
    let prediction = nearest_labels((&q).into(), &expected)?;
    output(
        prediction
            .iter()
            .map(|&i| i as f64)
            .chain(expected.iter().copied()),
    );

    // Logical payloads, measured outside the loop. These buffers need not
    // coexist. The allocator, input snapshot and returned model are excluded.
    let packed = match Distances::for_search((&x).into(), &initial, n)?.tiles {
        Some(Tiles::Ten(v)) => size_of_val(v.as_slice()),
        _ => return Err("expected ten packed centers"),
    };
    assert!(super::bounds::workspace(batch, &initial).is_none());

    for _ in 0..3 {
        let mut centers = initial.clone();
        let clock = Clock::start();
        let tol = batch.tolerance(1e-4)?;
        let tolerance = clock.elapsed();
        assert_eq!(tol, threshold);
        let clock = Clock::start();
        let mut assigned = batch.assign(&centers)?;
        let first = clock.elapsed();
        let mut updates = Vec::new();
        let mut searches = Vec::new();
        let mut changed = true;
        let mut steps = 0;
        while steps < 30 {
            steps += 1;
            if !changed {
                break;
            }
            let clock = Clock::start();
            let (next, mass) = batch.update(&centers, &assigned, None)?;
            updates.push(clock.elapsed());
            assert!(mass.iter().all(|&count| count > 0.));
            let moved = shift(&centers, &next);
            let clock = Clock::start();
            changed = batch.reassign(&next, &mut assigned, None)?;
            searches.push(clock.elapsed());
            centers = next;
            if moved <= tol {
                break;
            }
        }
        assert_eq!(steps, iterations);
        assert!(centers == expected && assigned.rows == fit.rows);
        assert_eq!(assigned.inertia, fit.inertia);
        let clock = Clock::start();
        let labels = nearest_labels((&q).into(), &centers)?;
        let query = clock.elapsed();
        assert!(labels == prediction);
        let trial = json!({
            "steps": steps, "inertia": assigned.inertia,
            "tolerance": tolerance, "first": first, "updates": updates,
            "searches": searches, "query": query,
            "bytes": {"assignments": size_of_val(assigned.rows.as_slice()),
                      "packed": packed, "sums": centers.len() * size_of::<f64>(),
                      "counts": centers.nrows() * size_of::<f64>()}
        });
        println!("trial={trial}");
    }
    Ok(())
}
