//! # lau-approximation-theory
//!
//! Approximation theory toolkit: polynomial/spline interpolation, least squares,
//! Chebyshev polynomials, Padé approximants, Remez algorithm basics, Fourier
//! truncation, and error analysis — with applications to agent behavior modeling.

/// Why a construction failed. Evaluation functions that return `f64` give NaN
/// ("not known") instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApproxError {
    /// Missing, non-finite, mismatched or out-of-range input.
    BadInput(&'static str),
    /// The data do not determine a unique answer.
    Singular,
    /// The exchange iteration did not reach the minimax polynomial.
    NotConverged,
}

impl std::fmt::Display for ApproxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadInput(why) => write!(f, "bad input: {why}"),
            Self::Singular => f.write_str("the data do not determine a unique answer"),
            Self::NotConverged => f.write_str("did not converge"),
        }
    }
}

impl std::error::Error for ApproxError {}

/// Finite values of equal, non-zero length.
pub(crate) fn check_pairs(xs: &[f64], ys: &[f64]) -> Result<(), ApproxError> {
    if xs.is_empty() || xs.len() != ys.len() {
        Err(ApproxError::BadInput(
            "need equally many xs and ys, at least one",
        ))
    } else if xs.iter().chain(ys).any(|v| !v.is_finite()) {
        Err(ApproxError::BadInput("values must be finite"))
    } else {
        Ok(())
    }
}

/// True when no two values are equal.
pub(crate) fn distinct(xs: &[f64]) -> bool {
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.windows(2).all(|w| w[0] != w[1])
}

pub mod agent_model;
pub mod chebyshev;
pub mod error_bounds;
pub mod fourier;
pub mod interpolation;
pub mod least_squares;
pub mod pade;
pub mod remez;
pub mod spline;

pub use agent_model::AgentBehaviorModel;
pub use chebyshev::{chebyshev_nodes, chebyshev_roots, ChebyshevBasis};
pub use error_bounds::{lebesgue_constant, runge_error_estimate};
pub use fourier::fourier_truncate;
pub use interpolation::{lagrange, newton};
pub use least_squares::{linear_least_squares, polynomial_least_squares};
pub use pade::pade_approximant;
pub use remez::remez;
pub use spline::{CubicSpline, SplineBoundary};
