//! Structured error types for `microstruct-core`.
//!
//! Every fallible routine in the library returns [`Result<T>`] rather than panicking.

use std::fmt;

/// Convenience result alias using [`MicrostructError`].
pub type Result<T> = std::result::Result<T, MicrostructError>;

/// Error type returned by all `microstruct-core` routines.
#[derive(Debug)]
pub enum MicrostructError {
    /// An argument violates domain constraints (e.g., negative price, invalid probability, bad lag).
    InvalidInput {
        /// Function or estimator reporting the invalid input.
        context: &'static str,
        /// Human-readable description of the violation.
        detail: String,
    },
    /// Input series does not contain enough observations for the requested estimator or lag order.
    InsufficientObservations {
        /// Minimum observations required.
        required: usize,
        /// Actual observations supplied.
        actual: usize,
        /// Function or estimator reporting the shortage.
        context: &'static str,
    },
    /// Matrix, vector, or series dimensions are incompatible.
    DimensionMismatch {
        /// Description of expected dimensions.
        expected: String,
        /// Description of actual dimensions.
        actual: String,
        /// Operation reporting the mismatch.
        context: &'static str,
    },
    /// An input contained `NaN` or `±Inf`.
    NonFiniteValue {
        /// Function or estimator encountering the non-finite value.
        context: &'static str,
        /// Optional zero-based element index.
        index: Option<usize>,
    },
    /// Data is numerically valid but degenerate for the requested statistic (e.g., zero variance).
    DegenerateData {
        /// Function or estimator encountering degenerate data.
        context: &'static str,
        /// Reason the data is degenerate.
        detail: String,
    },
    /// Linear system or covariance matrix is singular or rank-deficient.
    SingularMatrix {
        /// Routine where singularity occurred.
        context: &'static str,
    },
    /// Matrix required to be symmetric positive definite failed Cholesky or eigenvalue positivity.
    NotPositiveDefinite {
        /// Routine requiring positive definiteness.
        context: &'static str,
    },
    /// Iterative optimizer or eigensolver failed to meet convergence criteria within iteration budget.
    ConvergenceFailure {
        /// Solver that did not converge.
        context: &'static str,
        /// Number of iterations attempted.
        iterations: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Intermediate numerical calculation lost stability (overflow, cancellation, zero denominator).
    NumericalInstability {
        /// Routine where instability occurred.
        context: &'static str,
        /// Diagnostic detail.
        detail: String,
    },
    /// Malformed CSV or structured text input.
    ParseError {
        /// One-based line number where parsing failed (0 if not line-specific).
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Underlying filesystem or stream I/O error.
    Io(std::io::Error),
    /// Placeholder error for scaffolded routines awaiting Stage 2 implementation.
    NotImplemented(&'static str),
}

impl fmt::Display for MicrostructError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { context, detail } => {
                write!(f, "invalid input in {context}: {detail}")
            }
            Self::InsufficientObservations {
                required,
                actual,
                context,
            } => write!(
                f,
                "insufficient observations in {context}: required at least {required}, got {actual}"
            ),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::NonFiniteValue { context, index } => match index {
                Some(idx) => write!(f, "non-finite value in {context} at index {idx}"),
                None => write!(f, "non-finite value in {context}"),
            },
            Self::DegenerateData { context, detail } => {
                write!(f, "degenerate data in {context}: {detail}")
            }
            Self::SingularMatrix { context } => {
                write!(f, "singular or rank-deficient matrix in {context}")
            }
            Self::NotPositiveDefinite { context } => {
                write!(f, "matrix is not symmetric positive definite in {context}")
            }
            Self::ConvergenceFailure {
                context,
                iterations,
                detail,
            } => write!(
                f,
                "convergence failure in {context} after {iterations} iterations: {detail}"
            ),
            Self::NumericalInstability { context, detail } => {
                write!(f, "numerical instability in {context}: {detail}")
            }
            Self::ParseError { line, detail } => {
                if *line > 0 {
                    write!(f, "parse error at line {line}: {detail}")
                } else {
                    write!(f, "parse error: {detail}")
                }
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented(item) => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for MicrostructError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for MicrostructError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
