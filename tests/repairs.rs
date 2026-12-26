//! Checks against published values and independent calculations.
use lau_approximation_theory::chebyshev::ChebyshevBasis;
use lau_approximation_theory::interpolation::{lagrange, NewtonTable};
use lau_approximation_theory::least_squares::{linear_least_squares, PolynomialFit};
use lau_approximation_theory::pade::pade_approximant;
use lau_approximation_theory::remez::remez;
use lau_approximation_theory::spline::{CubicSpline, SplineBoundary};
use lau_approximation_theory::ApproxError;

fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

fn max_error(c: &[f64], f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    (0..=20_000)
        .map(|k| a + (b - a) * f64::from(k) / 20_000.0)
        .map(|x| (f(x) - poly(c, x)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn remez_is_minimax_and_reports_its_true_error() {
    // Degree 2 on [-1, 1] for exp: minimax error 0.045017 (Trefethen,
    // Approximation Theory and Approximation Practice, chapter 10 method).
    let (c, err) = remez(f64::exp, 2, -1.0, 1.0, 50).unwrap();
    assert!((err - 0.045_017).abs() < 1e-5, "{err}");
    assert!((max_error(&c, f64::exp, -1.0, 1.0) - err).abs() < 1e-6);
    // No nearby polynomial does better.
    for i in 0..3 {
        for step in [-1e-3, 1e-3] {
            let mut other = c.clone();
            other[i] += step;
            assert!(max_error(&other, f64::exp, -1.0, 1.0) > err);
        }
    }
    // x^3 by a quadratic on [-1, 1] is 3x/4, error 1/4 (Chebyshev).
    let (c, err) = remez(|x| x * x * x, 2, -1.0, 1.0, 50).unwrap();
    assert!((c[1] - 0.75).abs() < 1e-6 && (err - 0.25).abs() < 1e-6);
    assert!(remez(f64::exp, 2, -1.0, 1.0, 0).is_err());
}

#[test]
fn chebyshev_derivative_matches_finite_differences_and_the_ends() {
    let t = ChebyshevBasis::new(8);
    assert_eq!(t.eval_deriv(3, 1.0), 9.0);
    assert_eq!(t.eval_deriv(3, -1.0), 9.0);
    for n in 0..8 {
        for x in [-1.3, -0.5, 0.0, 0.7, 2.0] {
            let numeric = (t.eval(n, x + 1e-6) - t.eval(n, x - 1e-6)) / 2e-6;
            assert!((t.eval_deriv(n, x) - numeric).abs() < 1e-3);
        }
    }
}

#[test]
fn pade_with_a_long_denominator() {
    // [0/2] of exp: 1 / (1 - x + x^2/2).
    let p = pade_approximant(&[1.0, 1.0, 0.5], 0, 2).unwrap();
    assert!((p.q[1] + 1.0).abs() < 1e-12 && (p.q[2] - 0.5).abs() < 1e-12);
    assert!(pade_approximant(&[1.0, 0.0, 0.0], 1, 1).is_err());
}

#[test]
fn input_that_cannot_be_answered_is_refused() {
    assert!(lagrange(&[1.0, 1.0], &[0.0, 1.0], 2.0).is_nan());
    assert_eq!(
        NewtonTable::build(&[1.0, 1.0], &[0.0, 1.0]).unwrap_err(),
        ApproxError::Singular
    );
    assert!(PolynomialFit::fit(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], 2).is_err());
    assert!(linear_least_squares(&[2.0, 2.0], &[1.0, 3.0]).1.is_nan());
    assert!(CubicSpline::new(&[0.0, 0.0], &[1.0, 2.0], &SplineBoundary::Natural).is_err());
    // Very small xs are still distinct.
    let (a, b) = linear_least_squares(&[1e-10, 2e-10, 3e-10], &[1.0, 2.0, 3.0]);
    assert!(a.abs() < 1e-9 && (b / 1e10 - 1.0).abs() < 1e-9);
}

#[test]
fn added_points_keep_the_table_exact() {
    let mut t = NewtonTable::build(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    t.add_point(2.0, 4.0).unwrap();
    t.add_point(3.0, 9.0).unwrap();
    assert!((t.eval(5.0) - 25.0).abs() < 1e-9);
    assert!(t.add_point(3.0, 1.0).is_err());
}

#[test]
fn lebesgue_constant_of_chebyshev_nodes_covers_the_whole_interval() {
    use lau_approximation_theory::error_bounds::lebesgue_constant_chebyshev;
    // Over [-1, 1] the largest value is at the ends: sqrt 2 for two nodes, 5/3 for three.
    assert!((lebesgue_constant_chebyshev(2) - 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((lebesgue_constant_chebyshev(3) - 5.0 / 3.0).abs() < 1e-12);
    // (1/n) * sum of cot((2k-1) pi / 4n), the closed form for these nodes.
    for n in [5_u32, 10, 20] {
        let exact: f64 = (1..=n)
            .map(|k| f64::from(2 * k - 1) * std::f64::consts::PI / f64::from(4 * n))
            .map(|a| 1.0 / a.tan())
            .sum::<f64>()
            / f64::from(n);
        let got = lebesgue_constant_chebyshev(n as usize);
        assert!((got - exact).abs() < 1e-9, "n={n}: {got} {exact}");
    }
}

#[test]
fn remez_sees_a_cusp_between_grid_points() {
    for (p, degree) in [(0.038_143, 6), (-0.355_083, 8), (0.173_46, 0)] {
        let f = move |x: f64| (x - p).abs().sqrt();
        let (c, err) = remez(f, degree, -1.0, 1.0, 200).unwrap();
        // The cusp itself is where a sampled grid misses the peak.
        let true_error = max_error(&c, f, -1.0, 1.0).max((f(p) - poly(&c, p)).abs());
        assert!(
            true_error <= err * (1.0 + 1e-5),
            "{degree}: {err} {true_error}"
        );
    }
}

#[test]
fn line_fit_survives_very_large_and_very_small_xs() {
    for s in [1e200, 1e-200] {
        let (a, b) = linear_least_squares(&[s, 2.0 * s, 3.0 * s], &[1.0, 2.0, 3.0]);
        assert!(a.abs() < 1e-9 && (b * s - 1.0).abs() < 1e-9, "{a} {b}");
    }
}
