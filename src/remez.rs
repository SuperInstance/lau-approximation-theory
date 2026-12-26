//! Remez algorithm (exchange algorithm) for minimax polynomial approximation.

use crate::ApproxError;

/// Minimax polynomial of the given degree (at most 40) on `[a, b]`, by the
/// Remez exchange on a fine grid, searching between grid points around each
/// peak. Returns coefficients of `1, x, x^2, ...` and the largest error found.
/// A spike much narrower than the grid can still be missed.
///
/// `Err(NotConverged)` when the error could not be levelled, which happens for
/// high degrees or intervals far from zero. `f` must be continuous; that cannot be
/// checked from samples.
pub fn remez<F>(
    f: F,
    degree: usize,
    a: f64,
    b: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, f64), ApproxError>
where
    F: Fn(f64) -> f64,
{
    if degree > 40 || !(a.is_finite() && b.is_finite() && a < b) || !(b - a).is_finite() {
        return Err(ApproxError::BadInput("need degree <= 40 and finite a < b"));
    }
    let count = degree + 2;
    let (mid, half) = (a / 2.0 + b / 2.0, b / 2.0 - a / 2.0);
    // Grid on [-1, 1], denser towards the ends, including both of them.
    let size = 400 * count;
    let grid: Vec<f64> = (0..=size)
        .map(|k| -(k as f64 * std::f64::consts::PI / size as f64).cos())
        .collect();
    let mut grid = grid;
    let mut values: Vec<f64> = grid.iter().map(|t| f(mid + half * t)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ApproxError::BadInput("f must be finite on [a, b]"));
    }
    let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Interior points are nudged off centre: a symmetric start on an odd or even
    // function levels to zero error and cannot be exchanged.
    let start: Vec<usize> = (0..count)
        .map(|i| i * size / (count - 1))
        .map(|k| if k > 0 && k < size { k + 57 } else { k })
        .collect();
    // Positions, not indices: points are added to the grid as peaks are found.
    let mut reference: Vec<f64> = start.iter().map(|&k| grid[k]).collect();

    for _ in 0..max_iter.min(1000) {
        // p(t_j) + (-1)^j h = f(t_j)
        let mut matrix = Vec::with_capacity(count * count);
        for (j, &t) in reference.iter().enumerate() {
            let mut power = 1.0;
            for _ in 0..=degree {
                matrix.push(power);
                power *= t;
            }
            matrix.push(if j % 2 == 0 { 1.0 } else { -1.0 });
        }
        let rhs: Vec<f64> = reference.iter().map(|t| f(mid + half * t)).collect();
        let solution = gauss_solve(&matrix, &rhs, count).ok_or(ApproxError::Singular)?;
        let level = solution[degree + 1].abs();
        let coeffs = to_x(&solution[..=degree], mid, half);

        // Errors of the polynomial that would be returned.
        let error = |t: f64, v: f64| {
            let x = mid + half * t;
            v - coeffs.iter().rev().fold(0.0, |acc, c| acc * x + c)
        };
        // A peak can lie between grid points (a cusp of f): search around each
        // large local maximum and keep what is found as a new grid point.
        let sizes: Vec<f64> = grid
            .iter()
            .zip(&values)
            .map(|(&t, &v)| error(t, v).abs())
            .collect();
        let mut found: Vec<(f64, f64)> = Vec::new();
        for k in 0..grid.len() {
            let (before, after) = (k.saturating_sub(1), (k + 1).min(grid.len() - 1));
            if sizes[k] < 0.5 * level
                || sizes[k] <= 1e-12 * scale
                || sizes[k] < sizes[before]
                || sizes[k] < sizes[after]
                || found.len() > 4 * count
            {
                continue;
            }
            let (mut lo, mut hi) = (grid[before], grid[after]);
            for _ in 0..90 {
                let (p, q) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                if error(p, f(mid + half * p)).abs() < error(q, f(mid + half * q)).abs() {
                    lo = p;
                } else {
                    hi = q;
                }
            }
            let t = lo / 2.0 + hi / 2.0;
            let v = f(mid + half * t);
            if !v.is_finite() {
                return Err(ApproxError::BadInput("f must be finite on [a, b]"));
            }
            if error(t, v).abs() > sizes[k] * (1.0 + 1e-9) {
                found.push((t, v));
            }
        }
        for (t, v) in found {
            if let Err(at) = grid.binary_search_by(|g| g.total_cmp(&t)) {
                grid.insert(at, t);
                values.insert(at, v);
            }
        }
        let errors: Vec<f64> = grid
            .iter()
            .zip(&values)
            .map(|(&t, &v)| error(t, v))
            .collect();
        let worst = errors.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        if !worst.is_finite() {
            return Err(ApproxError::NotConverged);
        }
        if worst - level <= 1e-6 * level + 1e-12 * scale {
            return Ok((coeffs, worst));
        }

        // The largest error in each run of one sign.
        let mut peaks: Vec<usize> = Vec::new();
        for (k, e) in errors.iter().enumerate() {
            match peaks.last_mut() {
                Some(last) if (errors[*last] >= 0.0) == (*e >= 0.0) => {
                    if e.abs() > errors[*last].abs() {
                        *last = k;
                    }
                }
                _ => peaks.push(k),
            }
        }
        if peaks.len() < count {
            return Err(ApproxError::NotConverged);
        }
        // Keep the alternating window that holds the largest errors.
        while peaks.len() > count {
            let first = errors[peaks[0]].abs();
            let last = errors[peaks[peaks.len() - 1]].abs();
            if first < last {
                peaks.remove(0);
            } else {
                peaks.pop();
            }
        }
        let next: Vec<f64> = peaks.iter().map(|&k| grid[k]).collect();
        if next == reference {
            break;
        }
        reference = next;
    }
    Err(ApproxError::NotConverged)
}

/// Rewrite a polynomial in `t = (x - mid) / half` as a polynomial in `x`.
fn to_x(c: &[f64], mid: f64, half: f64) -> Vec<f64> {
    let mut out = vec![0.0; c.len()];
    for (i, &ci) in c.iter().enumerate().rev() {
        // out = out * (x - mid) / half + ci
        for k in (0..c.len() - i).rev() {
            let shifted = if k > 0 { out[k - 1] } else { 0.0 };
            out[k] = (shifted - mid * out[k]) / half;
        }
        out[0] += ci;
    }
    out
}

fn gauss_solve(mat: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = mat.to_vec();
    let mut b = rhs.to_vec();

    for col in 0..n {
        // Find pivot
        let mut max_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }
        if max_val < 1e-15 {
            return None;
        }

        // Swap rows
        if max_row != col {
            for j in 0..n {
                a.swap(col * n + j, max_row * n + j);
            }
            b.swap(col, max_row);
        }

        // Eliminate
        for row in (col + 1)..n {
            let factor = a[row * n + col] / a[col * n + col];
            for j in col..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    fn eval_poly(coeffs: &[f64], x: f64) -> f64 {
        let mut result = 0.0;
        let mut xp = 1.0;
        for &c in coeffs {
            result += c * xp;
            xp *= x;
        }
        result
    }

    #[test]
    fn test_remez_constant() {
        // Approximating a constant with degree 0
        let (coeffs, err) = remez(|_| 3.0, 0, -1.0, 1.0, 20).unwrap();
        assert!(approx_eq(coeffs[0], 3.0, 1e-6), "coeff={}", coeffs[0]);
        assert!(err < 1e-6, "error={err}");
    }

    #[test]
    fn test_remez_linear() {
        // Approximating 2x+1 with degree 1
        let (coeffs, _err) = remez(|x| 2.0 * x + 1.0, 1, -1.0, 1.0, 20).unwrap();
        assert!(approx_eq(coeffs[0], 1.0, 1e-4), "c0={}", coeffs[0]);
        assert!(approx_eq(coeffs[1], 2.0, 1e-4), "c1={}", coeffs[1]);
    }

    #[test]
    fn test_remez_quadratic_approx() {
        // Approximate x^2 with degree 1 on [0, 1]
        // Best linear approximation to x^2 on [0,1] is x - 1/8, max error = 1/8
        let (coeffs, err) = remez(|x| x * x, 1, 0.0, 1.0, 30).unwrap();
        assert!(err < 0.15, "error too large: {err}");
        // Check it's a reasonable approximation
        for x in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let diff = (x * x - eval_poly(&coeffs, x)).abs();
            assert!(diff < 0.2, "error at {x}: {diff}");
        }
    }

    #[test]
    fn test_remez_sin() {
        // Approximate sin(x) with degree 3 on [-1, 1]
        let (coeffs, err) = remez(|x| x.sin(), 3, -1.0, 1.0, 30).unwrap();
        assert!(err < 0.01, "error too large: {err}");
        // Check approximation quality
        for x in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            let diff = (x.sin() - eval_poly(&coeffs, x)).abs();
            assert!(diff < 0.02, "error at {x}: {diff}");
        }
    }
}
