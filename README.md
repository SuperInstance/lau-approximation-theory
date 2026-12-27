# lau-approximation-theory

Approximating functions from samples: Lagrange/Newton interpolation,
cubic splines, least-squares fits, Chebyshev bases, Padé approximants,
Remez minimax polynomials, truncated Fourier series, and the error
analysis (Runge phenomenon, Lebesgue constants) that tells you when
interpolation is lying to you. Constructions that can fail return
`Result<_, ApproxError>`; evaluation functions that cannot signal
failure return NaN for "not known".

```toml
[dependencies]
lau-approximation-theory = "0.2.2"
```

## Why it exists

Given values at points, what function do you evaluate between them —
and how wrong can it be? The crate pairs each construction with its
error theory, because the constructions differ less in code than in
when they fail: equispaced polynomial interpolation diverges at the
edges (Runge), Chebyshev nodes fix it, splines localise error,
least squares trades exactness for noise tolerance, Remez minimises the
worst case. The negative space: no multivariate approximation, no
rational least squares, no symbolic regression, and the agent-behaviour
models are curve fits with agent names, not behavioural science.

## Theory

**Interpolation.** Through $n$ distinct nodes there is a unique
polynomial of degree $< n$. `lagrange(xs, ys, x)` evaluates it in
barycentric-free direct form, $O(n^2)$ per query; `NewtonTable` builds
divided differences once ($O(n^2)$) and evaluates in $O(n)$, with
`add_point` extending the table. Duplicate/non-finite nodes are refused
by `NewtonTable::build` (`ApproxError::BadInput`); bare `lagrange`
returns NaN on degenerate input. Error:
$f(x) - p(x) = f^{(n)}(\xi)/n! \prod (x - x_i)$ — the node polynomial
is why node placement matters more than degree.

**Runge / Lebesgue.** For $f(x) = 1/(1+25x^2)$ on $\[-1,1]$,
equispaced interpolation error *grows* with $n$ near the edges;
`runge_error_estimate(n)` measures the max error on a 501-point grid
(it is a measurement of this one function, not a bound for yours), and
`runge_error_chebyshev(n)` shows the same measurement at Chebyshev
nodes collapsing toward zero. The Lebesgue constant
$\Lambda = \max_x \sum_i |\ell_i(x)|$ bounds error amplification:
$\|f-p\| \le (1+\Lambda)\|f - p^*\|$. `lebesgue_constant` samples it on
a grid (a lower bound on the true constant); equispaced $\Lambda$
grows exponentially, Chebyshev $\Lambda \sim \frac2\pi\ln n$.

**Chebyshev.** $T_n(x) = \cos(n\arccos x)$ on $\[-1,1]$,
$T_{n+1} = 2xT_n - T_{n-1}$; `ChebyshevBasis` evaluates values and
derivatives by recurrence. `chebyshev_nodes(n)` are the roots
$\cos\frac{(2k-1)\pi}{2n}$ (interpolation nodes);
`chebyshev_roots`/`chebyshev_extrema` expose both conventions — check
which one a formula wants before mixing them.

**Splines.** `CubicSpline` is the $C^2$ piecewise cubic through the
knots, natural ($S''=0$ at ends) or clamped (prescribed end slopes),
solved by the Thomas algorithm in $O(n)$. Error $O(h^4)$ for smooth
$f$ with knot spacing $h$; evaluation outside the knot range
extrapolates the end cubic, which grows without bound — clamp queries
yourself.

**Least squares.** `linear_least_squares` is the closed-form line;
`PolynomialFit`/`polynomial_least_squares` solve the normal equations
for degree $d$ — normal equations square the condition number, so high
degrees on wide intervals lose precision before they lose rank;
`r_squared` reports fit quality on supplied points. Singular systems
return `ApproxError::Singular`.

**Padé.** `PadeApproximant::from_taylor` builds the $[m/n]$ rational
matching a Taylor series to order $m+n$; `numerical_taylor` estimates
coefficients by finite differences (step $h$ is the caller's accuracy
trade-off). Poles of the approximant are real features of the
construction: evaluation near one explodes, correctly.

**Remez.** `remez(f, degree, a, b, max_iter)` computes the minimax
polynomial (degree ≤ 40) by exchange on a dense grid with local peak
refinement, returning coefficients and the largest error found. By the
alternation theorem the error equioscillates at $\ge d+2$ points;
`ApproxError::NotConverged` is returned when levelling fails (high
degree, intervals far from zero) rather than returning a non-minimax
polynomial labelled minimax. A spike narrower than the grid can be
missed; $f$ must be continuous, which sampling cannot verify.

**Fourier.** `FourierApprox::fit` samples $f$ over one period and
truncates at $n$ harmonics; Gibbs overshoot (~9% of a jump) near
discontinuities is a property of truncation, not a bug.

**Agent models.** `AgentBehaviorModel` wraps polynomial/spline/
piecewise-linear/moving-average fits over (time, value) series with
MAE/RMSE scoring and model comparison. Curve fitting only.

## Worked example

$T_3(x) = 4x^3 - 3x$, so $T_3(0.5) = -1$. Interpolating $x^2$ at
$-1, 0, 1$ reproduces it everywhere. Measured Runge error at 20 nodes
(501-point grid): equispaced $\approx 8.58$, Chebyshev
$\approx 0.038$ — a factor of about 228.

```rust
use lau_approximation_theory::*;

let basis = ChebyshevBasis::new(8);
assert!((basis.eval(3, 0.5) - (-1.0)).abs() < 1e-12);

assert!((lagrange(&[-1.0, 0.0, 1.0], &[1.0, 0.0, 1.0], 0.5) - 0.25).abs() < 1e-12);

let spline = CubicSpline::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 0.0],
                              &SplineBoundary::Natural).unwrap();
assert!((spline.eval(1.0) - 1.0).abs() < 1e-12); // interpolates knots

let equi = runge_error_estimate(20);
let cheb = lau_approximation_theory::error_bounds::runge_error_chebyshev(20);
assert!(equi > 8.0 && cheb < 0.05, "equi={equi} cheb={cheb}");
```

## API guide

Modules: `interpolation`, `spline`, `least_squares`, `chebyshev`,
`remez`, `fourier`, `pade`, `error_bounds`, `agent_model`. Root
re-exports cover the common entry points (`lagrange`, `newton`,
`CubicSpline`, `SplineBoundary`, `ChebyshevBasis`, `chebyshev_nodes`,
`chebyshev_roots`, `linear_least_squares`,
`polynomial_least_squares`, `pade_approximant`, `remez`,
`fourier_truncate`, `lebesgue_constant`, `runge_error_estimate`,
`AgentBehaviorModel`, `ApproxError`); the rest are module paths.
`ApproxError` is `BadInput(&'static str)` / `Singular` /
`NotConverged`, implementing `std::error::Error`.

## Honest limitations

- Normal-equation least squares; no QR/SVD-based fitting.
- Grid-sampled Lebesgue constants and Runge errors are measurements,
  not bounds.
- Remez degree cap 40 and grid resolution limits (see Theory).
- Extrapolation is never refused; every construction will happily
  evaluate far outside its data.

## Not this? Look next

- Need signal filtering/FFT rather than function approximation? Use
  [lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing).
- Need matrix factorisations behind a fit? Use
  [lau-matrix-analysis](https://github.com/SuperInstance/lau-matrix-analysis).
- Need probability models of the residuals? Use
  [lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory).

## Goes with

Recipe: sample a response curve → compare `runge_error_estimate` vs
Chebyshev placement before choosing nodes → fit spline or Remez
depending on whether worst-case error matters → validate residuals
with [flux-census](https://github.com/SuperInstance/flux-census)
statistics. Handoff types: `&[f64]` node/value slices, `f64`
evaluations, `ApproxError` on construction failure.

## Help improve / expand

- Barycentric Lagrange evaluation with precomputed weights, $O(n)$ per
  query; done when it agrees with `lagrange` to rounding on a sweep.
- QR-based polynomial least squares as an alternative constructor;
  normal equations keep their current behaviour.
- A Remez result whose error does not equioscillate at $d+2$ points
  (within grid resolution) falsifies the minimax claim — submit $f$,
  degree, interval.

## References

- Trefethen, L. N. (2013). *Approximation Theory and Approximation
  Practice.* SIAM. (Chebyshev, Lebesgue, Remez.)
- de Boor, C. (2001). *A Practical Guide to Splines*, rev. ed. Springer.
- Runge, C. (1901). Über empirische Funktionen und die Interpolation
  zwischen äquidistanten Ordinaten. *Zeitschrift für Mathematik und
  Physik* 46, 224–243.

MIT. Dependencies: `nalgebra`, `serde`.
