//! High-frequency realized volatility: Barndorff-Nielsen, Hansen, Lunde & Shephard (2008, 2009)
//! Parzen Realized Kernel and Barndorff-Nielsen & Shephard (2004, 2006) Bipower Variation.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use crate::error::{MicrostructError, Result};
use crate::linalg::dot_unrolled4_compensated;
use crate::special::{erfc, ln_gamma, sum_unrolled4_compensated};

/// Kernel weight function supported by the realized kernel estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    /// Parzen kernel (BNHLS 2009 default; strictly positive semi-definite so `K(X) >= 0` always).
    Parzen,
    /// Bartlett (Newey-West) triangular kernel `1 - |x|` (positive semi-definite).
    Bartlett,
    /// Cubic kernel `1 - 3x^2 + 2|x|^3`.
    Cubic,
    /// Tukey-Hanning (order 2) kernel `sin^2((pi / 2) * (1 - |x|)^2)`.
    TukeyHanning2,
}

/// Bandwidth selection mode for [`estimate_realized_kernel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthMode {
    /// User-supplied non-negative bandwidth `H`.
    Fixed(f64),
    /// Optimal plug-in bandwidth `H* = c* * xi^(4/5) * n^(3/5)` from BNHLS (2009, Section 3.2-3.4).
    OptimalBnhls {
        /// Number of dense subgrids `q >= 1` used to estimate microstructure noise variance `omega^2`.
        noise_subgrid_q: usize,
        /// Optional sparse subsampling step `S` for preliminary `IV` (`None` = automatic heuristic).
        sparse_iv_step: Option<usize>,
        /// Optional upper cap on bandwidth `H` (`None` = `n / 2`).
        max_bandwidth: Option<usize>,
    },
}

/// Configuration for the realized kernel estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealizedKernelConfig {
    /// Kernel weight function (default: [`KernelType::Parzen`]).
    pub kernel: KernelType,
    /// Fixed or BNHLS (2009) optimal plug-in bandwidth.
    pub bandwidth_mode: BandwidthMode,
    /// Number of endpoint log-prices `m` averaged for BNHLS (2009) jittering (`0` or `1` = no jitter).
    pub jitter_endpoints: usize,
}

impl Default for RealizedKernelConfig {
    fn default() -> Self {
        Self {
            kernel: KernelType::Parzen,
            bandwidth_mode: BandwidthMode::OptimalBnhls {
                noise_subgrid_q: 1,
                sparse_iv_step: None,
                max_bandwidth: None,
            },
            jitter_endpoints: 0,
        }
    }
}

/// Output of the Barndorff-Nielsen et al. (2008, 2009) Realized Kernel estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealizedKernelResult {
    /// Realized kernel variance estimate `K(X)`.
    pub realized_kernel: f64,
    /// Raw realized variance `RV = gamma_0 = sum r_j^2`.
    pub realized_variance: f64,
    /// Bandwidth `H` used in `k(h / (H + 1))`.
    pub bandwidth: f64,
    /// Largest integer lag `h` summed (`<= n - 1`).
    pub max_lag_used: usize,
    /// Plug-in noise variance estimate `omega^2` (populated under `OptimalBnhls`).
    pub noise_variance_est: Option<f64>,
    /// Preliminary sparse subsampled integrated variance `IV` (populated under `OptimalBnhls`).
    pub preliminary_iv_est: Option<f64>,
    /// Estimated noise-to-signal ratio `xi^2 = omega^2 / IV` (populated under `OptimalBnhls`).
    pub xi_squared: Option<f64>,
    /// Number of intraday returns `n`.
    pub n_returns: usize,
    /// Kernel function applied.
    pub kernel: KernelType,
}

/// Configuration for [`estimate_bipower_variation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BipowerConfig {
    /// Apply Huang & Tauchen (2005) finite-sample adjustments `n / (n - 1)` for BV and `n / (n - 2)` for TPQ.
    pub finite_sample_adj: bool,
    /// Also compute noise-robust staggered (skip-1) bipower variation `BV_stag`.
    pub include_staggered: bool,
}

impl Default for BipowerConfig {
    fn default() -> Self {
        Self {
            finite_sample_adj: true,
            include_staggered: true,
        }
    }
}

/// Output of Realized Bipower Variation, Tri-Power Quarticity, and BNS / Huang-Tauchen jump tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BipowerResult {
    /// Realized variance `RV = sum r_j^2`.
    pub realized_variance: f64,
    /// Realized bipower variation `BV = (pi / 2) * c_BV * sum |r_j| |r_{j-1}|`.
    pub bipower_variation: f64,
    /// Optional staggered (skip-1) bipower variation `BV_stag`.
    pub staggered_bipower_variation: Option<f64>,
    /// Realized tri-power quarticity `TPQ`.
    pub tri_power_quarticity: f64,
    /// Estimated jump variation `max(0, RV - BV)`.
    pub jump_variation: f64,
    /// Estimated continuous variation `RV - jump_variation`.
    pub continuous_variation: f64,
    /// Relative jump share `(RV - BV) / RV` (`0.0` if `RV == 0.0`).
    pub relative_jump: f64,
    /// BNS linear difference jump test `Z_lin` (`None` if `TPQ <= 0`).
    pub z_linear: Option<f64>,
    /// Huang & Tauchen (2005) ratio jump test `Z_ratio` (`None` if `RV <= 0` or `BV <= 0`).
    pub z_ratio: Option<f64>,
    /// BNS (2006) log-ratio jump test `Z_log` (`None` if `RV <= 0` or `BV <= 0`).
    pub z_log_ratio: Option<f64>,
    /// One-sided normal p-value `1 - Phi(Z_ratio)` for the presence of jumps.
    pub p_value_ratio: Option<f64>,
    /// Number of intraday returns `n`.
    pub n_returns: usize,
}

/// Evaluates the kernel weight function `k(x)` for `|x| >= 0` (`0.0` for `|x| >= 1.0`).
pub fn kernel_weight(kernel: KernelType, x: f64) -> f64 {
    let ax = x.abs();
    if ax >= 1.0 {
        return 0.0;
    }
    match kernel {
        KernelType::Parzen => {
            if ax <= 0.5 {
                1.0 - 6.0 * ax * ax + 6.0 * ax * ax * ax
            } else {
                let d = 1.0 - ax;
                2.0 * d * d * d
            }
        }
        KernelType::Bartlett => 1.0 - ax,
        KernelType::Cubic => 1.0 - 3.0 * ax * ax + 2.0 * ax * ax * ax,
        KernelType::TukeyHanning2 => {
            let s = (FRAC_PI_2 * (1.0 - ax) * (1.0 - ax)).sin();
            s * s
        }
    }
}

fn validate_returns(returns: &[f64], min_len: usize, context: &'static str) -> Result<()> {
    if returns.len() < min_len {
        return Err(MicrostructError::InsufficientObservations {
            required: min_len,
            actual: returns.len(),
            context,
        });
    }
    for (idx, &r) in returns.iter().enumerate() {
        if !r.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context,
                index: Some(idx),
            });
        }
    }
    Ok(())
}

#[inline]
fn neumaier_lag_cov_unchecked(returns: &[f64], lag: usize) -> f64 {
    if lag >= returns.len() {
        return 0.0;
    }
    let len = returns.len() - lag;
    dot_unrolled4_compensated(&returns[lag..], &returns[..len])
}

/// Computes realized variance `RV = sum_{j=1}^n r_j^2` with compensated summation.
pub fn realized_variance(returns: &[f64]) -> Result<f64> {
    validate_returns(returns, 1, "volatility::realized_variance")?;
    Ok(neumaier_lag_cov_unchecked(returns, 0))
}

/// Computes the lag-`h` realized autocovariance `gamma_h = sum_{j=h+1}^n r_j r_{j-h}`.
pub fn realized_autocovariance(returns: &[f64], lag: usize) -> Result<f64> {
    validate_returns(returns, 1, "volatility::realized_autocovariance")?;
    Ok(neumaier_lag_cov_unchecked(returns, lag))
}

/// Computes 4 consecutive lag autocovariances `sum_{i in [start.max(h)..end]} r[i] * r[i - h]`
/// for `h = h0..h0+4` in a single L1-blocked pass so `returns` is loaded once per 4 lags.
#[inline]
fn accumulate_lags4_range(
    returns: &[f64],
    h0: usize,
    start: usize,
    end: usize,
    sums: &mut [f64; 4],
    comps: &mut [f64; 4],
) {
    const BLOCK: usize = 256;
    // Handle boundary region where only a subset of the 4 lags satisfies i >= h.
    let aligned_start = start.max(h0 + 3);
    let ramp_end = aligned_start.min(end);
    for i in start..ramp_end {
        let ri = returns[i];
        for lane in 0..4 {
            let h = h0 + lane;
            if i >= h {
                let term = ri * returns[i - h];
                let s = sums[lane];
                let t = s + term;
                if s.abs() >= term.abs() {
                    comps[lane] += (s - t) + term;
                } else {
                    comps[lane] += (term - t) + s;
                }
                sums[lane] = t;
            }
        }
    }

    let mut pos = aligned_start;
    while pos < end {
        let b_end = (pos + BLOCK).min(end);
        let mut s0a = 0.0;
        let mut s0b = 0.0;
        let mut s1a = 0.0;
        let mut s1b = 0.0;
        let mut s2a = 0.0;
        let mut s2b = 0.0;
        let mut s3a = 0.0;
        let mut s3b = 0.0;

        let mut i = pos;
        while i + 2 <= b_end {
            let r0 = returns[i];
            let r1 = returns[i + 1];
            s0a += r0 * returns[i - h0];
            s0b += r1 * returns[i + 1 - h0];
            s1a += r0 * returns[i - (h0 + 1)];
            s1b += r1 * returns[i + 1 - (h0 + 1)];
            s2a += r0 * returns[i - (h0 + 2)];
            s2b += r1 * returns[i + 1 - (h0 + 2)];
            s3a += r0 * returns[i - (h0 + 3)];
            s3b += r1 * returns[i + 1 - (h0 + 3)];
            i += 2;
        }
        let mut b = [s0a + s0b, s1a + s1b, s2a + s2b, s3a + s3b];
        if i < b_end {
            let r = returns[i];
            b[0] += r * returns[i - h0];
            b[1] += r * returns[i - (h0 + 1)];
            b[2] += r * returns[i - (h0 + 2)];
            b[3] += r * returns[i - (h0 + 3)];
        }
        for lane in 0..4 {
            let s = sums[lane];
            let v = b[lane];
            let t = s + v;
            if s.abs() >= v.abs() {
                comps[lane] += (s - t) + v;
            } else {
                comps[lane] += (v - t) + s;
            }
            sums[lane] = t;
        }
        pos = b_end;
    }
}

/// Computes realized autocovariances for lags `1..=max_lag` on `returns[start..end]`
/// using 4-lag cache-blocked tiling.
fn compute_lag_covs_range(
    returns: &[f64],
    max_lag: usize,
    start: usize,
    end: usize,
    out: &mut [f64],
) {
    let mut h = 1usize;
    while h + 3 <= max_lag {
        let mut sums = [0.0_f64; 4];
        let mut comps = [0.0_f64; 4];
        accumulate_lags4_range(returns, h, start, end, &mut sums, &mut comps);
        for lane in 0..4 {
            out[h - 1 + lane] = sums[lane] + comps[lane];
        }
        h += 4;
    }
    while h <= max_lag {
        let s = start.max(h);
        if s < end {
            let len = end - s;
            out[h - 1] = dot_unrolled4_compensated(&returns[s..end], &returns[s - h..s - h + len]);
        } else {
            out[h - 1] = 0.0;
        }
        h += 1;
    }
}

fn estimate_rk_core(
    returns: &[f64],
    log_prices: &[f64],
    config: &RealizedKernelConfig,
    num_threads: usize,
) -> Result<RealizedKernelResult> {
    let n = returns.len();
    let rv = neumaier_lag_cov_unchecked(returns, 0);

    let (bandwidth, noise_variance_est, preliminary_iv_est, xi_squared) =
        match config.bandwidth_mode {
            BandwidthMode::Fixed(h) => {
                if !h.is_finite() || h < 0.0 {
                    return Err(MicrostructError::InvalidInput {
                        context: "volatility::estimate_realized_kernel",
                        detail: format!("fixed bandwidth must be finite and >= 0, got {h}"),
                    });
                }
                (h, None, None, None)
            }
            BandwidthMode::OptimalBnhls {
                noise_subgrid_q,
                sparse_iv_step,
                max_bandwidth,
            } => {
                if noise_subgrid_q == 0 {
                    return Err(MicrostructError::InvalidInput {
                        context: "volatility::estimate_realized_kernel",
                        detail: "noise_subgrid_q must be >= 1".to_string(),
                    });
                }
                // 1. Dense noise variance omega^2 over q subgrids.
                let omega_sq = if noise_subgrid_q == 1 {
                    rv / (2.0 * (n as f64))
                } else {
                    let q = noise_subgrid_q.min(n);
                    let mut grid_ests = Vec::with_capacity(q);
                    for j in 0..q {
                        let mut sum = 0.0;
                        let mut comp = 0.0;
                        let mut count = 0usize;
                        let mut idx = j;
                        while idx + q < log_prices.len() {
                            let d = log_prices[idx + q] - log_prices[idx];
                            let sq = d * d;
                            let t = sum + sq;
                            if sum.abs() >= sq.abs() {
                                comp += (sum - t) + sq;
                            } else {
                                comp += (sq - t) + sum;
                            }
                            sum = t;
                            count += 1;
                            idx += q;
                        }
                        if count > 0 {
                            grid_ests.push((sum + comp) / (2.0 * (count as f64)));
                        }
                    }
                    if grid_ests.is_empty() {
                        rv / (2.0 * (n as f64))
                    } else {
                        sum_unrolled4_compensated(&grid_ests) / (grid_ests.len() as f64)
                    }
                };

                // 2. Preliminary sparse subsampled IV across all S offsets.
                let step_s = match sparse_iv_step {
                    Some(0) => {
                        return Err(MicrostructError::InvalidInput {
                            context: "volatility::estimate_realized_kernel",
                            detail: "sparse_iv_step must be >= 1".to_string(),
                        });
                    }
                    Some(s) => s.min(n).max(1),
                    None => (n / 20).clamp(1, 20),
                };
                let mut sparse_rvs = Vec::with_capacity(step_s);
                for offset in 0..step_s {
                    let mut sum = 0.0;
                    let mut comp = 0.0;
                    let mut count = 0usize;
                    let mut idx = offset;
                    while idx + step_s < log_prices.len() {
                        let d = log_prices[idx + step_s] - log_prices[idx];
                        let sq = d * d;
                        let t = sum + sq;
                        if sum.abs() >= sq.abs() {
                            comp += (sum - t) + sq;
                        } else {
                            comp += (sq - t) + sum;
                        }
                        sum = t;
                        count += 1;
                        idx += step_s;
                    }
                    if count > 0 {
                        sparse_rvs.push(sum + comp);
                    }
                }
                let iv_est = if sparse_rvs.is_empty() {
                    rv
                } else {
                    sum_unrolled4_compensated(&sparse_rvs) / (sparse_rvs.len() as f64)
                };

                let (xi_sq, h_raw) = if iv_est <= 0.0 || omega_sq <= 0.0 {
                    (0.0, 0.0)
                } else {
                    let xi_sq = omega_sq / iv_est;
                    // Exact BNHLS (2009) Parzen optimal constant: (80640 / 151)^(1/5) ~= 3.51168077
                    let c_star = (80_640.0_f64 / 151.0_f64).powf(0.2);
                    let h = c_star * xi_sq.powf(0.4) * (n as f64).powf(0.6);
                    (xi_sq, h)
                };

                let cap = max_bandwidth.unwrap_or(n / 2).min(n.saturating_sub(1)) as f64;
                let h_clamped = h_raw.clamp(0.0, cap);
                (h_clamped, Some(omega_sq), Some(iv_est), Some(xi_sq))
            }
        };

    let max_lag_used = if bandwidth <= 0.0 || n <= 1 {
        0
    } else {
        ((bandwidth + 1.0).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1)
    };

    let denom = bandwidth + 1.0;
    let resolved_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    let (weighted_sum, comp) = if max_lag_used == 0 {
        (0.0, 0.0)
    } else if resolved_threads > 1 && max_lag_used >= 4 && n.saturating_mul(max_lag_used) >= 200_000
    {
        // Partition the returns array across workers so each core keeps its slice L2-resident
        // and computes all 1..=max_lag_used autocovariances via 4-lag cache-blocked tiles.
        let n_workers = resolved_threads.min((n / 4_096).max(1)).max(1);
        let chunk_len = n.div_ceil(n_workers);
        let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let start = w * chunk_len;
                if start >= n {
                    break;
                }
                let end = (start + chunk_len).min(n);
                handles.push(scope.spawn(move || {
                    let mut local = vec![0.0; max_lag_used];
                    compute_lag_covs_range(returns, max_lag_used, start, end, &mut local);
                    local
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        if parts.is_empty() {
            return Err(MicrostructError::NumericalInstability {
                context: "volatility::estimate_realized_kernel",
                detail: "worker thread terminated unexpectedly".to_string(),
            });
        }
        let mut w_sum = 0.0;
        let mut w_comp = 0.0;
        for h in 1..=max_lag_used {
            let w = kernel_weight(config.kernel, (h as f64) / denom);
            if w == 0.0 {
                continue;
            }
            let mut g_sum = 0.0;
            let mut g_comp = 0.0;
            for p in &parts {
                let x = p[h - 1];
                let t = g_sum + x;
                if g_sum.abs() >= x.abs() {
                    g_comp += (g_sum - t) + x;
                } else {
                    g_comp += (x - t) + g_sum;
                }
                g_sum = t;
            }
            let term = 2.0 * w * (g_sum + g_comp);
            let t = w_sum + term;
            if w_sum.abs() >= term.abs() {
                w_comp += (w_sum - t) + term;
            } else {
                w_comp += (term - t) + w_sum;
            }
            w_sum = t;
        }
        (w_sum, w_comp)
    } else {
        let mut lag_covs = vec![0.0; max_lag_used];
        compute_lag_covs_range(returns, max_lag_used, 0, n, &mut lag_covs);
        let mut w_sum = 0.0;
        let mut w_comp = 0.0;
        for (idx, &gamma_h) in lag_covs.iter().enumerate() {
            let h = idx + 1;
            let w = kernel_weight(config.kernel, (h as f64) / denom);
            if w == 0.0 {
                continue;
            }
            let term = 2.0 * w * gamma_h;
            let t = w_sum + term;
            if w_sum.abs() >= term.abs() {
                w_comp += (w_sum - t) + term;
            } else {
                w_comp += (term - t) + w_sum;
            }
            w_sum = t;
        }
        (w_sum, w_comp)
    };

    let mut rk = rv + (weighted_sum + comp);
    if matches!(config.kernel, KernelType::Parzen | KernelType::Bartlett)
        && rk < 0.0
        && rk > -1e-13 * rv.max(1e-30)
    {
        rk = 0.0;
    }

    Ok(RealizedKernelResult {
        realized_kernel: rk,
        realized_variance: rv,
        bandwidth,
        max_lag_used,
        noise_variance_est,
        preliminary_iv_est,
        xi_squared,
        n_returns: n,
        kernel: config.kernel,
    })
}

/// Estimates the Barndorff-Nielsen et al. (2008, 2009) Realized Kernel from intraday log-returns.
pub fn estimate_realized_kernel(
    returns: &[f64],
    config: &RealizedKernelConfig,
) -> Result<RealizedKernelResult> {
    estimate_realized_kernel_with_threads(returns, config, 1)
}

/// Estimates the Barndorff-Nielsen et al. (2008, 2009) Realized Kernel from intraday log-returns,
/// parallelizing lag autocovariance reductions across `num_threads` (`0` = available parallelism).
pub fn estimate_realized_kernel_with_threads(
    returns: &[f64],
    config: &RealizedKernelConfig,
    num_threads: usize,
) -> Result<RealizedKernelResult> {
    validate_returns(returns, 1, "volatility::estimate_realized_kernel")?;
    let mut log_prices = Vec::with_capacity(returns.len() + 1);
    log_prices.push(0.0);
    let mut acc = 0.0;
    let mut comp = 0.0;
    for &r in returns {
        let t = acc + r;
        if acc.abs() >= r.abs() {
            comp += (acc - t) + r;
        } else {
            comp += (r - t) + acc;
        }
        acc = t;
        log_prices.push(acc + comp);
    }
    if config.jitter_endpoints >= 2 {
        return estimate_realized_kernel_from_log_prices_with_threads(
            &log_prices,
            config,
            num_threads,
        );
    }
    estimate_rk_core(returns, &log_prices, config, num_threads)
}

/// Estimates the Realized Kernel from intraday log-prices `p_0, ..., p_n`, supporting
/// optional BNHLS (2009) endpoint jittering (`config.jitter_endpoints >= 2`).
pub fn estimate_realized_kernel_from_log_prices(
    log_prices: &[f64],
    config: &RealizedKernelConfig,
) -> Result<RealizedKernelResult> {
    estimate_realized_kernel_from_log_prices_with_threads(log_prices, config, 1)
}

/// Estimates the Realized Kernel from intraday log-prices `p_0, ..., p_n` using `num_threads`
/// (`0` = available parallelism) for large lag-autocovariance sweeps.
pub fn estimate_realized_kernel_from_log_prices_with_threads(
    log_prices: &[f64],
    config: &RealizedKernelConfig,
    num_threads: usize,
) -> Result<RealizedKernelResult> {
    if log_prices.len() < 2 {
        return Err(MicrostructError::InsufficientObservations {
            required: 2,
            actual: log_prices.len(),
            context: "volatility::estimate_realized_kernel_from_log_prices",
        });
    }
    for (idx, &p) in log_prices.iter().enumerate() {
        if !p.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "volatility::estimate_realized_kernel_from_log_prices",
                index: Some(idx),
            });
        }
    }

    let mut jittered_buf: Vec<f64> = Vec::new();
    let effective_prices: &[f64] = if config.jitter_endpoints >= 2 {
        let m = config.jitter_endpoints;
        if log_prices.len() < 2 * m {
            return Err(MicrostructError::InsufficientObservations {
                required: 2 * m,
                actual: log_prices.len(),
                context: "volatility::estimate_realized_kernel_from_log_prices",
            });
        }
        let p_start = sum_unrolled4_compensated(&log_prices[..m]) / (m as f64);
        let p_end = sum_unrolled4_compensated(&log_prices[log_prices.len() - m..]) / (m as f64);
        jittered_buf.reserve(log_prices.len() - 2 * m + 2);
        jittered_buf.push(p_start);
        jittered_buf.extend_from_slice(&log_prices[m..log_prices.len() - m]);
        jittered_buf.push(p_end);
        &jittered_buf
    } else {
        log_prices
    };

    let mut returns = Vec::with_capacity(effective_prices.len() - 1);
    for i in 1..effective_prices.len() {
        returns.push(effective_prices[i] - effective_prices[i - 1]);
    }
    estimate_rk_core(&returns, effective_prices, config, num_threads)
}

/// Estimates the Realized Kernel from precomputed log-prices and log-returns (`returns.len() + 1 == log_prices.len()`)
/// when `jitter_endpoints < 2`, avoiding a redundant return-differencing pass and allocation.
pub fn estimate_realized_kernel_with_precomputed_returns(
    log_prices: &[f64],
    returns: &[f64],
    config: &RealizedKernelConfig,
    num_threads: usize,
) -> Result<RealizedKernelResult> {
    if config.jitter_endpoints >= 2 {
        return estimate_realized_kernel_from_log_prices_with_threads(
            log_prices,
            config,
            num_threads,
        );
    }
    if log_prices.len() < 2 || returns.len() + 1 != log_prices.len() {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("returns.len() == {}", log_prices.len().saturating_sub(1)),
            actual: format!("returns.len() == {}", returns.len()),
            context: "volatility::estimate_realized_kernel_with_precomputed_returns",
        });
    }
    validate_returns(
        returns,
        1,
        "volatility::estimate_realized_kernel_with_precomputed_returns",
    )?;
    estimate_rk_core(returns, log_prices, config, num_threads)
}

/// Estimates Realized Bipower Variation, Tri-Power Quarticity, and BNS / Huang-Tauchen jump tests
/// in a single zero-allocation fused cache-blocked pass over `returns`.
pub fn estimate_bipower_variation(
    returns: &[f64],
    config: &BipowerConfig,
) -> Result<BipowerResult> {
    estimate_bipower_variation_with_threads(returns, config, 1)
}

/// Estimates Realized Bipower Variation, Tri-Power Quarticity, and BNS / Huang-Tauchen jump tests
/// in a single zero-allocation fused pass, parallelizing across `num_threads` (`0` = available
/// parallelism) via `std::thread::scope` on large intraday series (`n >= 32,768`).
pub fn estimate_bipower_variation_with_threads(
    returns: &[f64],
    config: &BipowerConfig,
    num_threads: usize,
) -> Result<BipowerResult> {
    validate_returns(returns, 3, "volatility::estimate_bipower_variation")?;
    let n = returns.len();
    let nf = n as f64;

    let resolved = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    let accumulate_range = |start: usize, end: usize| -> (f64, f64, f64, f64) {
        const BLOCK: usize = 256;
        let mut rv_sum = 0.0;
        let mut rv_comp = 0.0;
        let mut bv_sum = 0.0;
        let mut bv_comp = 0.0;
        let mut stag_sum = 0.0;
        let mut stag_comp = 0.0;
        let mut tpq_sum = 0.0;
        let mut tpq_comp = 0.0;

        let mut prev1_a = returns[start - 1].abs();
        let mut prev2_a = returns[start - 2].abs();
        let mut prev1_p = prev1_a * prev1_a.cbrt();
        let mut prev2_p = prev2_a * prev2_a.cbrt();

        let mut pos = start;
        while pos < end {
            let b_end = (pos + BLOCK).min(end);
            let mut b_rv = 0.0;
            let mut b_bv = 0.0;
            let mut b_stag = 0.0;
            let mut b_tpq = 0.0;
            let slice = &returns[pos..b_end];
            let chunks = slice.chunks_exact(4);
            let rem = chunks.remainder();
            for c in chunks {
                let a0 = c[0].abs();
                let a1 = c[1].abs();
                let a2 = c[2].abs();
                let a3 = c[3].abs();
                let p0 = a0 * a0.cbrt();
                let p1 = a1 * a1.cbrt();
                let p2 = a2 * a2.cbrt();
                let p3 = a3 * a3.cbrt();

                b_rv += (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
                b_bv += (a0 * prev1_a + a1 * a0) + (a2 * a1 + a3 * a2);
                if config.include_staggered {
                    b_stag += (a0 * prev2_a + a1 * prev1_a) + (a2 * a0 + a3 * a1);
                }
                b_tpq +=
                    (p0 * prev1_p * prev2_p + p1 * p0 * prev1_p) + (p2 * p1 * p0 + p3 * p2 * p1);

                prev2_a = a2;
                prev1_a = a3;
                prev2_p = p2;
                prev1_p = p3;
            }
            for &r in rem {
                let a = r.abs();
                let p = a * a.cbrt();
                b_rv += a * a;
                b_bv += a * prev1_a;
                if config.include_staggered {
                    b_stag += a * prev2_a;
                }
                b_tpq += p * prev1_p * prev2_p;
                prev2_a = prev1_a;
                prev1_a = a;
                prev2_p = prev1_p;
                prev1_p = p;
            }

            let t_rv = rv_sum + b_rv;
            if rv_sum.abs() >= b_rv.abs() {
                rv_comp += (rv_sum - t_rv) + b_rv;
            } else {
                rv_comp += (b_rv - t_rv) + rv_sum;
            }
            rv_sum = t_rv;

            let t_bv = bv_sum + b_bv;
            if bv_sum.abs() >= b_bv.abs() {
                bv_comp += (bv_sum - t_bv) + b_bv;
            } else {
                bv_comp += (b_bv - t_bv) + bv_sum;
            }
            bv_sum = t_bv;

            if config.include_staggered {
                let t_st = stag_sum + b_stag;
                if stag_sum.abs() >= b_stag.abs() {
                    stag_comp += (stag_sum - t_st) + b_stag;
                } else {
                    stag_comp += (b_stag - t_st) + stag_sum;
                }
                stag_sum = t_st;
            }

            let t_tpq = tpq_sum + b_tpq;
            if tpq_sum.abs() >= b_tpq.abs() {
                tpq_comp += (tpq_sum - t_tpq) + b_tpq;
            } else {
                tpq_comp += (b_tpq - t_tpq) + tpq_sum;
            }
            tpq_sum = t_tpq;

            pos = b_end;
        }
        (
            rv_sum + rv_comp,
            bv_sum + bv_comp,
            stag_sum + stag_comp,
            tpq_sum + tpq_comp,
        )
    };

    let a0 = returns[0].abs();
    let a1 = returns[1].abs();
    let mut rv_sum = a0 * a0 + a1 * a1;
    let mut rv_comp = 0.0;
    let mut bv_sum = a1 * a0;
    let mut bv_comp = 0.0;
    let mut stag_sum = 0.0;
    let mut stag_comp = 0.0;
    let mut tpq_sum = 0.0;
    let mut tpq_comp = 0.0;

    if resolved == 1 || n < 32_768 {
        let (rv_p, bv_p, st_p, tp_p) = accumulate_range(2, n);
        rv_sum += rv_p;
        bv_sum += bv_p;
        stag_sum += st_p;
        tpq_sum += tp_p;
    } else {
        let total = n - 2;
        let n_workers = resolved.min((total / 8_192).max(1)).max(1);
        let chunk_len = total.div_ceil(n_workers);
        let parts: Vec<(f64, f64, f64, f64)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let start = 2 + w * chunk_len;
                if start >= n {
                    break;
                }
                let end = (start + chunk_len).min(n);
                handles.push(scope.spawn(move || accumulate_range(start, end)));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (rv_p, bv_p, st_p, tp_p) in parts {
            let t_rv = rv_sum + rv_p;
            if rv_sum.abs() >= rv_p.abs() {
                rv_comp += (rv_sum - t_rv) + rv_p;
            } else {
                rv_comp += (rv_p - t_rv) + rv_sum;
            }
            rv_sum = t_rv;

            let t_bv = bv_sum + bv_p;
            if bv_sum.abs() >= bv_p.abs() {
                bv_comp += (bv_sum - t_bv) + bv_p;
            } else {
                bv_comp += (bv_p - t_bv) + bv_sum;
            }
            bv_sum = t_bv;

            if config.include_staggered {
                let t_st = stag_sum + st_p;
                if stag_sum.abs() >= st_p.abs() {
                    stag_comp += (stag_sum - t_st) + st_p;
                } else {
                    stag_comp += (st_p - t_st) + stag_sum;
                }
                stag_sum = t_st;
            }

            let t_tp = tpq_sum + tp_p;
            if tpq_sum.abs() >= tp_p.abs() {
                tpq_comp += (tpq_sum - t_tp) + tp_p;
            } else {
                tpq_comp += (tp_p - t_tp) + tpq_sum;
            }
            tpq_sum = t_tp;
        }
    }

    let rv = rv_sum + rv_comp;
    let bv_raw = bv_sum + bv_comp;
    let c_bv = if config.finite_sample_adj {
        nf / ((n - 1) as f64)
    } else {
        1.0
    };
    let bv = FRAC_PI_2 * c_bv * bv_raw;

    let staggered_bipower_variation = if config.include_staggered {
        let stag_raw = stag_sum + stag_comp;
        let c_stag = if config.finite_sample_adj {
            nf / ((n - 2) as f64)
        } else {
            1.0
        };
        Some(FRAC_PI_2 * c_stag * stag_raw)
    } else {
        None
    };

    let tpq_raw = tpq_sum + tpq_comp;
    let mu_4_3 = 2.0_f64.powf(2.0 / 3.0) * ln_gamma(7.0 / 6.0)?.exp() / PI.sqrt();
    let c_tpq = if config.finite_sample_adj {
        nf / ((n - 2) as f64)
    } else {
        1.0
    };
    let tpq = nf * mu_4_3.powi(-3) * c_tpq * tpq_raw;

    let jump_variation = (rv - bv).max(0.0);
    let continuous_variation = rv - jump_variation;
    let relative_jump = if rv > 0.0 { (rv - bv) / rv } else { 0.0 };

    let theta = PI * PI / 4.0 + PI - 5.0;

    let z_linear = if tpq > 0.0 {
        Some((rv - bv) / ((theta / nf) * tpq).sqrt())
    } else {
        None
    };

    let (z_ratio, z_log_ratio, p_value_ratio) = if rv > 0.0 && bv > 0.0 {
        let ratio_iq = (tpq / (bv * bv)).max(1.0);
        let denom = ((theta / nf) * ratio_iq).sqrt();
        let zr = ((rv - bv) / rv) / denom;
        let zl = (rv.ln() - bv.ln()) / denom;
        // Right-tail survival probability 1 - Phi(zr) = 0.5 * erfc(zr / sqrt(2)).
        let pval = 0.5 * erfc(zr * FRAC_1_SQRT_2)?;
        (Some(zr), Some(zl), Some(pval))
    } else {
        (None, None, None)
    };

    Ok(BipowerResult {
        realized_variance: rv,
        bipower_variation: bv,
        staggered_bipower_variation,
        tri_power_quarticity: tpq,
        jump_variation,
        continuous_variation,
        relative_jump,
        z_linear,
        z_ratio,
        z_log_ratio,
        p_value_ratio,
        n_returns: n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_parzen_rk_non_negative_and_noise_robust() -> Result<()> {
        // True IV = 0.0004 (daily vol = 2%), n = 2000 bars, with additive microstructure noise.
        let n = 2000usize;
        let true_iv = 0.0004_f64;
        let step_sd = (true_iv / (n as f64)).sqrt();
        let noise_sd = 0.0003_f64;

        let mut rng = Rng::from_seed(2026);
        let mut p_eff = 0.0_f64;
        let mut obs_p = Vec::with_capacity(n + 1);
        obs_p.push(noise_sd * rng.standard_normal());
        for _ in 0..n {
            p_eff += step_sd * rng.standard_normal();
            obs_p.push(p_eff + noise_sd * rng.standard_normal());
        }

        let res =
            estimate_realized_kernel_from_log_prices(&obs_p, &RealizedKernelConfig::default())?;
        assert!(res.realized_kernel >= 0.0);
        // Raw RV is inflated by ~2*n*noise_sd^2 = 0.00036; RK removes the noise bias.
        assert!(res.realized_kernel < res.realized_variance);
        assert!((res.realized_kernel - true_iv).abs() < 0.00025);
        assert!(res.bandwidth > 0.0);
        Ok(())
    }

    #[test]
    fn test_bipower_detects_jump() -> Result<()> {
        let n = 500usize;
        let step_sd = (0.0004_f64 / (n as f64)).sqrt();
        let mut rng = Rng::from_seed(101);
        let mut returns = Vec::with_capacity(n);
        for i in 0..n {
            let mut r = step_sd * rng.standard_normal();
            if i == 250 {
                r += 0.025; // Large jump
            }
            returns.push(r);
        }
        let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
        assert!(bp.realized_variance > bp.bipower_variation);
        assert!(bp.jump_variation > 0.0004);
        assert!(bp.z_ratio.unwrap_or(0.0) > 4.0);
        assert!(bp.p_value_ratio.unwrap_or(1.0) < 1e-4);
        Ok(())
    }
}
