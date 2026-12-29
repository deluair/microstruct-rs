//! Deterministic pure-Rust pseudorandom number generator for synthetic DGP, Monte Carlo,
//! bootstrap, and permutation fallback routines.
//!
//! Uses `Xoshiro256++` seeded via `SplitMix64` for full cross-platform reproducibility,
//! with exact Box-Muller Normal, Hörmann PTRS Poisson, Marsaglia-Tsang Gamma, Beta,
//! Dirichlet, and Student-*t* samplers.

use crate::error::{MicrostructError, Result};
use crate::special::ln_gamma;

/// Deterministic `Xoshiro256++` pseudorandom number generator.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    cached_normal: Option<f64>,
}

impl Rng {
    /// Initializes a new generator from a 64-bit seed using `SplitMix64` state expansion.
    pub fn from_seed(seed: u64) -> Self {
        let mut s = seed;
        let mut next_sm64 = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm64(), next_sm64(), next_sm64(), next_sm64()],
            cached_normal: None,
        }
    }

    /// Generates the next uniform `u64` word.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` with 53 bits of significand precision.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a strictly positive uniform `f64` in `(0.0, 1.0)`.
    pub fn next_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates an i.i.d. standard normal `N(0, 1)` variate via polar Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(u2 * scale);
                return u1 * scale;
            }
        }
    }

    /// Generates a Poisson(`lambda`) count for `lambda >= 0.0`.
    ///
    /// Uses Knuth's exact product method for `lambda < 30` and Hörmann's (1993) exact O(1)
    /// PTRS transformed rejection with squeeze for `lambda >= 30`.
    pub fn poisson(&mut self, lambda: f64) -> Result<u64> {
        if !lambda.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "Rng::poisson",
                index: None,
            });
        }
        if lambda < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "Rng::poisson",
                detail: format!("lambda must be >= 0, got {lambda}"),
            });
        }
        if lambda == 0.0 {
            return Ok(0);
        }
        if lambda < 30.0 {
            let limit = (-lambda).exp();
            let mut k = 0u64;
            let mut prod = 1.0;
            loop {
                prod *= self.next_open01();
                if prod <= limit {
                    return Ok(k);
                }
                k += 1;
            }
        }

        // Hörmann (1993) Algorithm PTRS.
        let slam = lambda.sqrt();
        let loglam = lambda.ln();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);

        loop {
            let u = self.next_open01() - 0.5;
            let v = self.next_open01();
            let us = 0.5 - u.abs();
            let k_f = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if k_f < 0.0 {
                continue;
            }
            if us >= 0.07 && v <= vr {
                return Ok(k_f as u64);
            }
            if us < 0.013 && v > us {
                continue;
            }
            let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
            let rhs = -lambda + k_f * loglam - ln_gamma(k_f + 1.0)?;
            if lhs <= rhs {
                return Ok(k_f as u64);
            }
        }
    }

    /// Generates a Gamma(`shape`, `scale`) variate via Marsaglia & Tsang (2000).
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "Rng::gamma",
                index: None,
            });
        }
        if shape <= 0.0 || scale <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "Rng::gamma",
                detail: format!("shape and scale must be > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g1 = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            return Ok(g1 * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Generates a Beta(`alpha`, `beta`) variate via ratio of independent Gamma draws.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.gamma(alpha, 1.0)?;
        let y = self.gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 {
            return Err(MicrostructError::NumericalInstability {
                context: "Rng::beta",
                detail: "gamma draws underflowed to zero sum".to_string(),
            });
        }
        Ok(x / denom)
    }

    /// Generates a Student-*t*(`df`) variate for `df > 0`.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        let z = self.standard_normal();
        let chi2 = self.gamma(0.5 * df, 2.0)?;
        if chi2 <= 0.0 || !chi2.is_finite() {
            return Err(MicrostructError::NumericalInstability {
                context: "Rng::student_t",
                detail: format!("chi-squared draw underflowed to zero for df={df}"),
            });
        }
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a Dirichlet(`alphas`) probability vector summing to `1.0`.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(MicrostructError::InvalidInput {
                context: "Rng::dirichlet",
                detail: "concentration vector must be non-empty".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            return Err(MicrostructError::NumericalInstability {
                context: "Rng::dirichlet",
                detail: "sum of gamma draws underflowed to zero".to_string(),
            });
        }
        for v in &mut draws {
            *v /= sum;
        }
        Ok(draws)
    }

    /// Performs an in-place Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::special::welford_mean_var;

    #[test]
    fn test_poisson_moments_small_and_large() -> Result<()> {
        let mut rng = Rng::from_seed(12345);
        for &lam in &[5.0, 50.0, 500.0] {
            let mut xs = Vec::with_capacity(20_000);
            for _ in 0..20_000 {
                xs.push(rng.poisson(lam)? as f64);
            }
            let (mean, var) = welford_mean_var(&xs, 1)?;
            assert!((mean - lam).abs() / lam < 0.03, "lam={lam}, mean={mean}");
            assert!((var - lam).abs() / lam < 0.05, "lam={lam}, var={var}");
        }
        Ok(())
    }

    #[test]
    fn test_gamma_beta_dirichlet_moments() -> Result<()> {
        let mut rng = Rng::from_seed(999);
        let mut gs = Vec::with_capacity(10_000);
        for _ in 0..10_000 {
            gs.push(rng.gamma(0.5, 2.0)?);
        }
        let (m, v) = welford_mean_var(&gs, 1)?;
        assert!((m - 1.0).abs() < 0.06);
        assert!((v - 2.0).abs() < 0.25);

        let d = rng.dirichlet(&[1.0, 2.0, 3.0])?;
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        Ok(())
    }
}
