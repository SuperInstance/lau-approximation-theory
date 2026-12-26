# Changelog

## 0.2.0

Breaking: constructors, `remez`, Padé, Fourier and spline fitting return `Result<_, ApproxError>`; evaluation functions give NaN when there is no answer.

- `remez` includes the interval ends, is minimax, reports the true error of what it returns, and fails when it does not converge.
- Chebyshev derivative is right at x = 1 and -1.
- Padé with `n > m + 1` no longer panics; a singular system is an error.
- Repeated x values, too few distinct points and other impossible input are refused instead of giving a wrong number or a panic.
- Polynomial least squares uses a QR solve; `add_point` no longer rebuilds from its own evaluations.
