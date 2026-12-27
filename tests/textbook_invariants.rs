use lau_approximation_theory::error_bounds::runge_error_chebyshev;
use lau_approximation_theory::*;

#[test]
fn interpolation_reproduces_polynomial() {
    for x in [-0.7, 0.0, 0.5, 0.9] {
        let y = lagrange(&[-1.0, 0.0, 1.0], &[1.0, 0.0, 1.0], x);
        assert!((y - x * x).abs() < 1e-12);
    }
}

#[test]
fn chebyshev_recurrence_values() {
    let basis = ChebyshevBasis::new(8);
    assert!((basis.eval(3, 0.5) + 1.0).abs() < 1e-12); // T3(0.5) = -1
    assert!((basis.eval(0, 0.3) - 1.0).abs() < 1e-12);
    assert!((basis.eval(1, 0.3) - 0.3).abs() < 1e-12);
}

#[test]
fn runge_equispaced_vs_chebyshev() {
    let equi = runge_error_estimate(20);
    let cheb = runge_error_chebyshev(20);
    assert!(equi > 10.0 * cheb, "equi={equi} cheb={cheb}");
}

#[test]
fn spline_interpolates_knots() {
    let s = CubicSpline::new(
        &[0.0, 1.0, 2.0, 3.0],
        &[0.0, 1.0, 0.0, 1.0],
        &SplineBoundary::Natural,
    )
    .unwrap();
    for (x, y) in [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0)] {
        assert!((s.eval(x) - y).abs() < 1e-12);
    }
}
