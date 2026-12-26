//! # lau-approximation-theory
//!
//! Approximation theory toolkit: polynomial/spline interpolation, least squares,
//! Chebyshev polynomials, Padé approximants, Remez algorithm basics, Fourier
//! truncation, and error analysis — with applications to agent behavior modeling.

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
