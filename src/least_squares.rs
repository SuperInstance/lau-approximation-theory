//! Least squares approximation: linear and polynomial.

use crate::{check_pairs, ApproxError};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Linear least squares: fit y = a + b*x to data.
/// Returns (intercept, slope).
pub fn linear_least_squares(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    if check_pairs(xs, ys).is_err() || xs.iter().all(|&x| x == xs[0]) {
        return (f64::NAN, f64::NAN);
    }
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    // Scaled so that squares of very large or small xs stay in range.
    let scale = xs.iter().fold(0.0_f64, |m, x| m.max((x - mean_x).abs()));
    let sxx: f64 = xs.iter().map(|x| ((x - mean_x) / scale).powi(2)).sum();
    let sxy: f64 = xs
        .iter()
        .zip(ys)
        .map(|(x, y)| (x - mean_x) / scale * (y - mean_y))
        .sum();
    let b = sxy / sxx / scale;
    (mean_y - b * mean_x, b)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolynomialFit {
    /// Coefficients \[c0, c1, ..., c_degree\].
    pub coeffs: Vec<f64>,
    /// Degree of the polynomial.
    pub degree: usize,
}

impl PolynomialFit {
    /// Needs at least `degree + 1` distinct xs; degree at most 50.
    pub fn fit(xs: &[f64], ys: &[f64], degree: usize) -> Result<Self, ApproxError> {
        check_pairs(xs, ys)?;
        if degree > 50 || xs.len() <= degree {
            return Err(ApproxError::BadInput("need more points than the degree"));
        }
        let (n, m) = (xs.len(), degree + 1);
        let mut a = DMatrix::from_fn(n, m, |i, j| xs[i].powi(j as i32));
        // Scale each column to unit length, then solve by QR.
        let norms: Vec<f64> = (0..m).map(|j| a.column(j).norm()).collect();
        if norms.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(ApproxError::Singular);
        }
        for (j, norm) in norms.iter().enumerate() {
            a.column_mut(j).unscale_mut(*norm);
        }
        let qr = a.qr();
        let r = qr.r();
        if (0..m).any(|j| r[(j, j)].abs() <= 1e-12) {
            return Err(ApproxError::Singular);
        }
        let qtb = qr.q().transpose() * DVector::from_row_slice(ys);
        let solved = r
            .solve_upper_triangular(&qtb)
            .ok_or(ApproxError::Singular)?;
        let coeffs: Vec<f64> = solved.iter().zip(&norms).map(|(c, s)| c / s).collect();
        if coeffs.iter().any(|c| !c.is_finite()) {
            return Err(ApproxError::Singular);
        }
        Ok(PolynomialFit { coeffs, degree })
    }

    /// Evaluate the fitted polynomial at x.
    pub fn eval(&self, x: f64) -> f64 {
        let mut result = 0.0;
        let mut xp = 1.0;
        for &c in &self.coeffs {
            result += c * xp;
            xp *= x;
        }
        result
    }

    /// R² (coefficient of determination) on given data.
    pub fn r_squared(&self, xs: &[f64], ys: &[f64]) -> f64 {
        if check_pairs(xs, ys).is_err() {
            return f64::NAN;
        }
        let mean_y: f64 = ys.iter().sum::<f64>() / ys.len() as f64;
        let mut ss_tot = 0.0;
        let mut ss_res = 0.0;
        for i in 0..xs.len() {
            let pred = self.eval(xs[i]);
            ss_res += (ys[i] - pred).powi(2);
            ss_tot += (ys[i] - mean_y).powi(2);
        }
        if ss_tot == 0.0 {
            // Constant data: 1 for an exact fit, otherwise not defined.
            return if ss_res <= 1e-24 * mean_y * mean_y {
                1.0
            } else {
                f64::NAN
            };
        }
        1.0 - ss_res / ss_tot
    }
}

/// Convenience: polynomial least squares returning coefficients.
pub fn polynomial_least_squares(
    xs: &[f64],
    ys: &[f64],
    degree: usize,
) -> Result<Vec<f64>, ApproxError> {
    Ok(PolynomialFit::fit(xs, ys, degree)?.coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn test_linear_perfect() {
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        let (a, b) = linear_least_squares(&xs, &ys);
        assert!(approx_eq(a, 1.0, 1e-10), "intercept: {a}");
        assert!(approx_eq(b, 2.0, 1e-10), "slope: {b}");
    }

    #[test]
    fn test_linear_noisy() {
        let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let ys = vec![1.1, 2.9, 5.1, 6.9, 9.1]; // ~y = 2x + 1
        let (a, b) = linear_least_squares(&xs, &ys);
        assert!(approx_eq(a, 1.1, 0.2));
        assert!(approx_eq(b, 2.0, 0.1));
    }

    #[test]
    fn test_polynomial_linear() {
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys: Vec<f64> = xs.iter().map(|x| 3.0 * x + 2.0).collect();
        let fit = PolynomialFit::fit(&xs, &ys, 1).unwrap();
        assert!(approx_eq(fit.coeffs[0], 2.0, 1e-10));
        assert!(approx_eq(fit.coeffs[1], 3.0, 1e-10));
    }

    #[test]
    fn test_polynomial_quadratic() {
        let xs: Vec<f64> = (0..=10).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x * x - 2.0 * x + 1.0).collect();
        let fit = PolynomialFit::fit(&xs, &ys, 2).unwrap();
        assert!(approx_eq(fit.coeffs[0], 1.0, 1e-8), "c0={}", fit.coeffs[0]);
        assert!(approx_eq(fit.coeffs[1], -2.0, 1e-8), "c1={}", fit.coeffs[1]);
        assert!(approx_eq(fit.coeffs[2], 1.0, 1e-8), "c2={}", fit.coeffs[2]);
    }

    #[test]
    fn test_polynomial_r_squared() {
        let xs: Vec<f64> = (0..=10).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x * x).collect();
        let fit = PolynomialFit::fit(&xs, &ys, 2).unwrap();
        let r2 = fit.r_squared(&xs, &ys);
        assert!(approx_eq(r2, 1.0, 1e-10), "R² = {r2}");
    }

    #[test]
    fn test_polynomial_overfit() {
        // Degree = n-1 should interpolate exactly
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys = vec![1.0, 0.5, 2.0, 0.0];
        let fit = PolynomialFit::fit(&xs, &ys, 3).unwrap();
        for i in 0..xs.len() {
            assert!(
                approx_eq(fit.eval(xs[i]), ys[i], 1e-8),
                "point {i}: expected {}, got {}",
                ys[i],
                fit.eval(xs[i])
            );
        }
    }

    #[test]
    fn test_constant_fit() {
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![5.0, 5.0, 5.0];
        let fit = PolynomialFit::fit(&xs, &ys, 0).unwrap();
        assert!(approx_eq(fit.coeffs[0], 5.0, 1e-10));
    }
}
