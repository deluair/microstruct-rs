//! Pure base-Rust market microstructure econometrics library.
//!
//! `microstruct-core` implements five core families of empirical market microstructure estimators
//! using only the Rust standard library (`std`), strict IEEE-754 `f64` arithmetic, and zero
//! `unwrap()`/`expect()` calls:
//!
//! 1. **PIN MLE ([`pin`]):** Easley, Kiefer, O'Hara & Paperman (1996) / Easley, Hvidkjaer &
//!    O'Hara (2002) maximum likelihood estimation with Lin & Ke (2011) log-sum-exp overflow-safe
//!    factorization, Yan & Zhang (2012) 125-point multi-start grid, analytical gradient, and
//!    Louis-identity observed Hessian delta-method standard errors.
//! 2. **VPIN ([`vpin`]):** Easley, López de Prado & O'Hara (2012) volume-synchronized order-flow
//!    toxicity with Normal and Student-*t* bulk volume classification (BVC).
//! 3. **Spreads & Liquidity ([`liquidity`]):** Roll (1984), Corwin & Schultz (2012), Abdi &
//!    Ranaldo (2017), and Amihud (2002) estimators with parallel panel execution.
//! 4. **Price Discovery ([`discovery`]):** Cointegrated VECM estimation, Hasbrouck (1995) exact
//!    upper/lower/midpoint Information Shares, Gonzalo & Granger (1995) Permanent-Transitory
//!    Component Shares, and Lien & Shrestha (2009) Modified Information Shares.
//! 5. **High-Frequency Volatility ([`volatility`]):** Barndorff-Nielsen, Hansen, Lunde &
//!    Shephard (2008, 2009) Parzen Realized Kernel with optimal plug-in bandwidth, plus
//!    Barndorff-Nielsen & Shephard (2004, 2006) Bipower Variation, Tri-Power Quarticity, and
//!    jump test statistics.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod discovery;
pub mod error;
pub mod io;
pub mod linalg;
pub mod liquidity;
pub mod pin;
pub mod rng;
pub mod special;
pub mod volatility;
pub mod vpin;

pub use error::{MicrostructError, Result};
