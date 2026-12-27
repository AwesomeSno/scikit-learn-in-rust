//! Tall indicator matrices contain many repeated column pairs. Tally
//! XᵀX once, then solve on the features without scanning every observation
//! at each iteration. Center with the rank-one correction for an intercept.
use super::{CsrMatrix, MultiLinearModel};
use crate::{Axis, Vector};
use ndarray::ArrayView1;

pub(super) fn solve(
    x: &CsrMatrix,
    y: ArrayView1<'_, f64>,
    intercept: bool,
    alpha: f64,
) -> Option<MultiLinearModel> {
    let (n, p) = x.shape();
    let start = |j: usize| j * (j + 1) / 2;
    // Keep the temporary triangular count table under 33 MiB. The
    // penalty must bound conditioning before forming normal equations.
    if p > 4096
        || n < 1024
        || n / p < 16
        || n > u32::MAX as usize
        || x.nnz() > n.saturating_mul(16)
        || !(alpha.is_normal() && alpha > 0. && alpha >= f64::EPSILON.sqrt() * x.nnz() as f64)
        || x.entries().any(|(_, value)| value != 1.)
    {
        return None;
    }
    // Above the triangular table's budget, handle exactly two active
    // columns per row. Store one lower-triangle index per observation.
    // The width bound above makes every stored index fit in u16.
    let sparse_pairs = start(p) > x.nnz();
    if sparse_pairs && (n > 1 << 20 || x.nnz() != 2 * n) {
        return None;
    }
    let center = if intercept {
        y[0] + y.iter().map(|v| v - y[0]).sum::<f64>() / n as f64
    } else {
        0.
    };
    let mut counts = vec![0_u32; if sparse_pairs { p } else { start(p) }];
    let mut neighbors = vec![Vec::<u16>::new(); if sparse_pairs { p } else { 0 }];
    let mut rhs = Vector::zeros(p);
    let mut target_sum = 0.;
    for (i, &target) in y.iter().enumerate() {
        let columns = x.row_indices(i);
        if columns.len() > 32 {
            return None;
        }
        let target = target - center;
        target_sum += target;
        if sparse_pairs {
            let &[left, right] = columns else {
                return None;
            };
            neighbors[right].push(left as u16);
            for &j in columns {
                rhs[j] += target;
                counts[j] += 1;
            }
            continue;
        }
        for (k, &j) in columns.iter().enumerate() {
            rhs[j] += target;
            let row = &mut counts[start(j)..start(j + 1)];
            for &l in &columns[..=k] {
                row[l] += 1;
            }
        }
    }

    // A constant column disappears after centering. Remove its edges,
    // so cancellation against the rank-one term cannot give it a slope.
    let mass = Vector::from_shape_fn(p, |j| {
        let frequency = f64::from(counts[if sparse_pairs { j } else { start(j) + j }]);
        if intercept && frequency == n as f64 {
            0.
        } else {
            frequency
        }
    });
    let mean = if intercept {
        &mass / n as f64
    } else {
        Vector::zeros(p)
    };
    let diagonal = &mass + alpha;
    let mut offsets = Vec::with_capacity(p + 1);
    let mut indices = Vec::new();
    let mut pairs = Vec::new();
    offsets.push(0);
    for j in 0..p {
        if mass[j] != 0. {
            rhs[j] -= mean[j] * target_sum;
            if sparse_pairs {
                neighbors[j].sort_unstable();
                for group in neighbors[j].chunk_by(|a, b| a == b) {
                    let l = usize::from(group[0]);
                    if mass[l] != 0. {
                        indices.push(l);
                        pairs.push(group.len() as f64);
                    }
                }
            } else {
                for (l, &value) in counts[start(j)..start(j) + j].iter().enumerate() {
                    if value != 0 && mass[l] != 0. {
                        indices.push(l);
                        pairs.push(f64::from(value));
                    }
                }
            }
        } else {
            rhs[j] = 0.;
        }
        offsets.push(indices.len());
    }
    drop(counts);
    drop(neighbors);
    let gram = CsrMatrix::new((p, p), offsets, indices, pairs).ok()?;
    let apply = |v: &Vector, out: &mut Vector| {
        let offset = mean.dot(v);
        for (j, entry) in out.iter_mut().enumerate() {
            *entry = diagonal[j] * v[j] - mass[j] * offset;
        }
        for j in 0..p {
            let mut sum = 0.;
            for (l, count) in gram.row(j) {
                out[l] += count * v[j];
                sum += count * v[l];
            }
            out[j] += sum;
        }
    };
    let scale = &diagonal - &(&mass * &mean);
    let slopes = conjugate_gradient(rhs, &scale, apply)?;
    MultiLinearModel::from_centered(
        slopes.insert_axis(Axis(0)),
        &mean,
        Vector::from_elem(1, center),
    )
    .ok()
}

// Jacobi-preconditioned conjugate gradients. Check the actual residual
// before accepting the solution: recurrence error can hide slow convergence.
fn conjugate_gradient(
    rhs: Vector,
    diagonal: &Vector,
    apply: impl Fn(&Vector, &mut Vector),
) -> Option<Vector> {
    let p = rhs.len();
    let bound = rhs.dot(&rhs) * 1e-26; // Squared relative residual of 1e-13.
    let mut slopes = Vector::zeros(p);
    if !bound.is_finite() {
        return None;
    }
    if rhs.iter().all(|&v| v == 0.) {
        return Some(slopes);
    }
    let mut residual = rhs.clone();
    let mut direction = &residual / diagonal;
    let mut norm = residual.dot(&direction);
    let mut product = Vector::zeros(p);
    for _ in 0..(4 * p + 8).min(512) {
        apply(&direction, &mut product);
        let step = norm / direction.dot(&product);
        if !step.is_finite() || step <= 0. {
            return None;
        }
        slopes.scaled_add(step, &direction);
        residual.scaled_add(-step, &product);
        if residual.dot(&residual) <= bound {
            apply(&slopes, &mut product);
            product -= &rhs;
            return (product.dot(&product) <= 4. * bound).then_some(slopes);
        }
        let mut next = 0.;
        for (&v, &d) in residual.iter().zip(diagonal) {
            next += v * (v / d);
        }
        direction *= next / norm;
        for ((v, &r), &d) in direction.iter_mut().zip(&residual).zip(diagonal) {
            *v += r / d;
        }
        norm = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Matrix, Result, csr::Features, linear_model::Ridge};

    #[test]
    fn two_indicators_match_lsqr_with_repeated_pairs_and_unused_columns() -> Result<()> {
        let (n, p) = (4096, 256);
        let y = Vector::from_shape_fn(n, |i| 8. + (i as f64 / 21.).sin());
        for fixed in [true, false] {
            let cols = (0..n)
                .flat_map(|i| [if fixed { 0 } else { i % 47 }, 50 + (i % 991) % 149])
                .collect();
            let x = CsrMatrix::new(
                (n, p),
                (0..=n).map(|i| 2 * i).collect(),
                cols,
                vec![1.; 2 * n],
            )?;
            for intercept in [true, false] {
                let fit = solve(&x, y.view(), intercept, 1.).expect("sparse pairs");
                let (lsqr, _) = Ridge::new(1.).solve_lsqr(
                    &x,
                    y.view().insert_axis(Axis(1)),
                    None,
                    intercept,
                    1e-13,
                    512,
                )?;
                assert!((&fit.coef - &lsqr.coef).iter().all(|v| v.abs() < 1e-9));
                assert!((fit.intercept[0] - lsqr.intercept[0]).abs() < 1e-9);
                assert_eq!(fit.coef[[0, p - 1]], 0.);
                if fixed && intercept {
                    assert_eq!(fit.coef[[0, 0]], 0.);
                }
            }
            assert!(solve(&x, y.view(), true, 1e-12).is_none());
        }
        // Two entries on average do not suffice: one triple and one singleton.
        let mut offsets: Vec<_> = (0..=n).map(|i| 2 * i).collect();
        offsets[1] = 3;
        let mut columns = [0, 1].repeat(n);
        columns[2] = 2;
        let x = CsrMatrix::new((n, p), offsets, columns, vec![1.; 2 * n])?;
        assert!(solve(&x, y.view(), true, 1.).is_none());
        Ok(())
    }

    #[test]
    fn indicator_products_preserve_the_penalized_fit() -> Result<()> {
        let x = Matrix::from_shape_fn((2048, 13), |(i, j)| {
            f64::from(match j {
                0 => true,
                1 | 2 => i % 13 < 6,
                3..=11 => (i / 13 + i % 5) % 9 == j - 3,
                _ => false,
            })
        });
        let y = Vector::from_shape_fn(x.nrows(), |i| 8. + (i as f64 / 21.).sin());
        let sparse = Features::from(&x).to_csr()?;
        for intercept in [true, false] {
            let ridge = Ridge::new(1.);
            let fit = solve(&sparse, y.view(), intercept, 1.).expect("indicator fit");
            let (lsqr, _) = ridge.solve_lsqr(
                &sparse,
                y.view().insert_axis(Axis(1)),
                None,
                intercept,
                1e-13,
                256,
            )?;
            assert!((&fit.coef - &lsqr.coef).iter().all(|v| v.abs() < 1e-9));
            assert!((fit.intercept[0] - lsqr.intercept[0]).abs() < 1e-9);
            assert_eq!(fit.coef[[0, 12]], 0.);
            if intercept {
                assert_eq!(fit.coef[[0, 0]], 0.);
            }
        }
        assert!(solve(&sparse, y.view(), true, 1e-12).is_none());
        assert!(solve(&Features::from(&(&x * 2.)).to_csr()?, y.view(), true, 1.).is_none());
        Ok(())
    }
}
