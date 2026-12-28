//! Deterministic small-matrix comparisons with explicit dense projectors.
use sklearn_rust::{Matrix, Result, preprocessing::GroupKernelCenterer};

fn next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 32) % 2_001) as f64 - 1_000.) / 173.
}

fn max_error(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f64::max)
}

#[test]
fn independent_dense_projectors_match_ninety_six_varied_cases() -> Result<()> {
    let mut state = 0x5101_812c_0ffe_e123;
    let mut worst: f64 = 0.;
    let mut cases = 0;
    for n in 1..=12 {
        for trial in 0..8 {
            let max_groups = 1 + trial % n.min(4);
            let groups: Vec<usize> = (0..n)
                .map(|_| ((next(&mut state).abs() * 31.) as usize) % max_groups)
                .collect();
            let mut k = Matrix::zeros((n, n));
            for i in 0..n {
                for j in i..n {
                    let value = next(&mut state);
                    k[[i, j]] = value;
                    k[[j, i]] = value;
                }
            }
            let queries = Matrix::from_shape_fn((1 + trial % 4, n), |_| next(&mut state));
            let targets = Matrix::from_shape_fn((n, 3), |_| next(&mut state));
            let h = Matrix::from_shape_fn((n, n), |(i, j)| {
                let size = groups.iter().filter(|&&group| group == groups[i]).count();
                f64::from(i == j) - f64::from(groups[i] == groups[j]) / size as f64
            });
            let mean = Matrix::from_shape_fn(queries.dim(), |(_, j)| {
                k.column(j).iter().sum::<f64>() / n as f64
            });
            let fitted = GroupKernelCenterer::fit(&k, &groups)?;
            worst = worst.max(max_error(
                &fitted.transform_training(&k)?,
                &h.dot(&k).dot(&h),
            ));
            worst = worst.max(max_error(
                &fitted.transform_query(&queries)?,
                &(&queries - &mean).dot(&h),
            ));
            worst = worst.max(max_error(
                &fitted.transform_targets(&targets)?,
                &h.dot(&targets),
            ));
            cases += 1;
        }
    }
    println!("group kernel projector cases={cases} maximum absolute error={worst:.3e}");
    assert_eq!(cases, 96);
    assert!(worst < 1e-12, "maximum absolute error {worst}");
    Ok(())
}
