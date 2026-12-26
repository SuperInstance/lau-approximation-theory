//! Polynomial interpolation: Lagrange and Newton divided differences.

use crate::{check_pairs, distinct, ApproxError};
use serde::{Deserialize, Serialize};

/// Lagrange interpolation at point `x` given data points `(xs[i], ys[i])`.
///
/// Returns `P(x)` where `P` is the unique degree-≤(n-1) polynomial passing
/// through all data points.
pub fn lagrange(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if check_pairs(xs, ys).is_err() || !distinct(xs) {
        return f64::NAN;
    }
    let mut result = 0.0;
    for (i, (&xi, &yi)) in xs.iter().zip(ys).enumerate() {
        let mut basis = 1.0;
        for (j, &xj) in xs.iter().enumerate() {
            if j != i {
                basis *= (x - xj) / (xi - xj);
            }
        }
        result += yi * basis;
    }
    result
}

pub fn lagrange_batch(xs: &[f64], ys: &[f64], query: &[f64]) -> Vec<f64> {
    query.iter().map(|&x| lagrange(xs, ys, x)).collect()
}

/// Newton divided-difference interpolation table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewtonTable {
    /// Sorted x values.
    pub xs: Vec<f64>,
    /// Divided-difference coefficients `f[x0], f[x0,x1], f[x0,x1,x2], ...`.
    pub coeffs: Vec<f64>,
}

impl NewtonTable {
    /// The xs must be distinct.
    pub fn build(xs: &[f64], ys: &[f64]) -> Result<Self, ApproxError> {
        check_pairs(xs, ys)?;
        if !distinct(xs) {
            return Err(ApproxError::Singular);
        }
        // Divided differences, overwriting one column.
        let mut coeffs = ys.to_vec();
        for j in 1..xs.len() {
            for i in (j..xs.len()).rev() {
                coeffs[i] = (coeffs[i] - coeffs[i - 1]) / (xs[i] - xs[i - j]);
            }
        }
        if coeffs.iter().any(|c| !c.is_finite()) {
            return Err(ApproxError::Singular);
        }
        Ok(NewtonTable {
            xs: xs.to_vec(),
            coeffs,
        })
    }

    pub fn eval(&self, x: f64) -> f64 {
        if self.xs.is_empty() || self.xs.len() != self.coeffs.len() {
            return f64::NAN;
        }
        let mut result = 0.0;
        for (c, xi) in self.coeffs.iter().zip(&self.xs).rev() {
            result = c + (x - xi) * result;
        }
        result
    }

    /// Add one point, keeping the table as it was if it cannot be added.
    pub fn add_point(&mut self, x: f64, y: f64) -> Result<(), ApproxError> {
        check_pairs(&[x], &[y])?;
        if self.xs.contains(&x) {
            return Err(ApproxError::Singular);
        }
        let weight: f64 = self.xs.iter().map(|xi| x - xi).product();
        let coeff = (y - if self.xs.is_empty() {
            0.0
        } else {
            self.eval(x)
        }) / weight;
        if !coeff.is_finite() {
            return Err(ApproxError::Singular);
        }
        self.xs.push(x);
        self.coeffs.push(coeff);
        Ok(())
    }
}

/// Convenience: Newton interpolation at a single point.
pub fn newton(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    NewtonTable::build(xs, ys).map_or(f64::NAN, |t| t.eval(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn test_lagrange_linear() {
        let xs = vec![0.0, 1.0];
        let ys = vec![0.0, 2.0];
        // f(x) = 2x
        assert!(approx_eq(lagrange(&xs, &ys, 0.5), 1.0, 1e-10));
        assert!(approx_eq(lagrange(&xs, &ys, 2.0), 4.0, 1e-10));
    }

    #[test]
    fn test_lagrange_quadratic() {
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![0.0, 1.0, 4.0]; // f(x) = x^2
        assert!(approx_eq(lagrange(&xs, &ys, 0.5), 0.25, 1e-10));
        assert!(approx_eq(lagrange(&xs, &ys, 1.5), 2.25, 1e-10));
        assert!(approx_eq(lagrange(&xs, &ys, 3.0), 9.0, 1e-10));
    }

    #[test]
    fn test_lagrange_single_point() {
        let xs = vec![5.0];
        let ys = vec![3.0];
        assert!(approx_eq(lagrange(&xs, &ys, 100.0), 3.0, 1e-10));
    }

    #[test]
    fn test_lagrange_passes_through_data() {
        let xs = vec![0.0, 1.0, -1.0, 2.0];
        let ys = vec![1.0, 2.0, 0.0, 5.0];
        for i in 0..xs.len() {
            assert!(approx_eq(lagrange(&xs, &ys, xs[i]), ys[i], 1e-10));
        }
    }

    #[test]
    fn test_newton_linear() {
        let xs = vec![0.0, 1.0];
        let ys = vec![1.0, 3.0]; // f(x) = 1 + 2x
        assert!(approx_eq(newton(&xs, &ys, 0.5), 2.0, 1e-10));
        assert!(approx_eq(newton(&xs, &ys, 2.0), 5.0, 1e-10));
    }

    #[test]
    fn test_newton_quadratic() {
        let xs = vec![-1.0, 0.0, 1.0];
        let ys = vec![1.0, 0.0, 1.0]; // f(x) = x^2
        assert!(approx_eq(newton(&xs, &ys, 0.5), 0.25, 1e-10));
        assert!(approx_eq(newton(&xs, &ys, 2.0), 4.0, 1e-10));
    }

    #[test]
    fn test_newton_table_eval() {
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys = vec![1.0, 2.0, 5.0, 10.0]; // f(x) = x^2 + 1
        let table = NewtonTable::build(&xs, &ys).unwrap();
        assert!(approx_eq(table.eval(1.5), 3.25, 1e-10));
        assert!(approx_eq(table.eval(4.0), 17.0, 1e-10));
    }

    #[test]
    fn test_newton_matches_lagrange() {
        let xs = vec![0.0, 0.5, 1.0, 1.5, 2.0];
        let ys: Vec<f64> = xs.iter().map(|x: &f64| x.sin()).collect();
        for x in [0.25, 0.75, 1.25, 1.75] {
            let l = lagrange(&xs, &ys, x);
            let n = newton(&xs, &ys, x);
            assert!(approx_eq(l, n, 1e-10), "at x={x}: lagrange={l}, newton={n}");
        }
    }

    #[test]
    fn test_lagrange_batch() {
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![0.0, 1.0, 4.0];
        let vals = lagrange_batch(&xs, &ys, &[0.5, 1.5, 3.0]);
        assert!(approx_eq(vals[0], 0.25, 1e-10));
        assert!(approx_eq(vals[1], 2.25, 1e-10));
        assert!(approx_eq(vals[2], 9.0, 1e-10));
    }
}
