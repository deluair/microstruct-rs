//! Low-frequency effective bid-ask spread and illiquidity estimators.
//!
//! Implements:
//! - Roll (1984, *JF*) serial-covariance implicit effective spread,
//! - Corwin & Schultz (2012, *JF*) two-day high-low bid-ask spread estimator,
//! - Abdi & Ranaldo (2017, *RFS*) close-high-low bid-ask spread estimator,
//! - Amihud (2002, *JFM*) absolute-return-to-dollar-volume illiquidity ratio,
//!
//! plus multi-core panel execution via `std::thread::scope`.

use std::collections::HashMap;
use std::f64::consts::{LN_2, SQRT_2};

use crate::error::{MicrostructError, Result};
use crate::io::DailyOhlcvRow;
use crate::linalg::dot_shifted_unrolled4_compensated;
use crate::special::sum_unrolled4_compensated;

/// Autocovariance convention for the Roll (1984) spread estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollCovMode {
    /// Unbiased sample covariance over `n = T - 1` adjacent pairs (divisor `n - 1`, default).
    SamplePair,
    /// Time-series plug-in autocovariance with common mean and divisor `T`.
    BiasedAutocov,
}

/// Return definition used inside [`estimate_roll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollReturnMode {
    /// Log returns `ln(P_t / P_{t-1})` (percentage spread, default).
    LogReturn,
    /// Simple returns `(P_t - P_{t-1}) / P_{t-1}`.
    SimpleReturn,
    /// Raw price differences `P_t - P_{t-1}` (dollar spread).
    PriceChange,
}

/// Configuration for the Roll (1984) effective spread estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RollConfig {
    /// Autocovariance divisor and centering convention.
    pub cov_mode: RollCovMode,
    /// Price change / return convention.
    pub return_mode: RollReturnMode,
}

impl Default for RollConfig {
    fn default() -> Self {
        Self {
            cov_mode: RollCovMode::SamplePair,
            return_mode: RollReturnMode::LogReturn,
        }
    }
}

/// Output of the Roll (1984) effective spread estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollResult {
    /// Truncated Roll effective spread (`2 * sqrt(-cov)` if `cov < 0`, else `0.0`).
    pub spread: f64,
    /// Harris (1990) signed effective spread (`2 * sgn(-cov) * sqrt(|cov|)`).
    pub harris_signed_spread: f64,
    /// First-order return autocovariance `gamma_1`.
    pub autocovariance: f64,
    /// True if `autocovariance >= 0.0` (standard Roll truncation applied).
    pub is_positive_cov: bool,
    /// Number of adjacent return pairs used (`n = T - 1` for `T` returns).
    pub n_return_pairs: usize,
}

/// Overnight gap adjustment convention for Corwin & Schultz (2012).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OvernightAdjustment {
    /// No overnight return adjustment.
    None,
    /// Corwin & Schultz (2012, Section I.B) additive shift on two-day composite `(H_{t-1,t}, L_{t-1,t})` (default).
    AdditiveTwoDay,
    /// Multiplicative shift preserving single-day log-range `ln(H_t / L_t)`.
    Multiplicative,
}

/// Configuration for the Corwin & Schultz (2012) high-low spread estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorwinSchultzConfig {
    /// Overnight gap handling mode.
    pub overnight_adjustment: OvernightAdjustment,
}

impl Default for CorwinSchultzConfig {
    fn default() -> Self {
        Self {
            overnight_adjustment: OvernightAdjustment::AdditiveTwoDay,
        }
    }
}

/// Output of the Corwin & Schultz (2012) high-low spread estimator.
#[derive(Debug, Clone)]
pub struct CorwinSchultzResult {
    /// Sample mean of zero-truncated two-day spreads `max(0, S_t)` (canonical CS 2012 estimator).
    pub mean_spread: f64,
    /// Sample mean of untruncated two-day spreads `S_t`.
    pub mean_untruncated_spread: f64,
    /// Sample mean of implied daily high-low standard deviation `sigma_{HL,t}`.
    pub mean_volatility: f64,
    /// Fraction of two-day pairs whose raw `S_t` was negative.
    pub fraction_negative: f64,
    /// Per-pair zero-truncated spreads `max(0, S_t)` of length `T - 1`.
    pub daily_spreads: Vec<f64>,
    /// Per-pair untruncated spreads `S_t` of length `T - 1`.
    pub daily_untruncated_spreads: Vec<f64>,
    /// Per-pair `alpha_t` values of length `T - 1`.
    pub daily_alpha: Vec<f64>,
    /// Per-pair implied high-low volatility estimates of length `T - 1`.
    pub daily_volatility: Vec<f64>,
    /// Number of consecutive two-day pairs `T - 1`.
    pub n_pairs: usize,
}

/// Output of the Abdi & Ranaldo (2017) close-high-low spread estimator.
#[derive(Debug, Clone)]
pub struct AbdiRanaldoResult {
    /// Two-day corrected spread estimator (Abdi & Ranaldo 2017, Eq. 12): mean of `sqrt(max(0, v_t))`.
    pub spread_two_day: f64,
    /// Asymptotic pooled spread estimator (Abdi & Ranaldo 2017, Eq. 11): `sqrt(max(0, mean(v_t)))`.
    pub spread_pooled: f64,
    /// Mean raw variance proxy `mean(4 * (c_t - eta_t) * (c_t - eta_{t+1}))`.
    pub mean_variance_proxy: f64,
    /// Fraction of pairs with negative variance proxy `v_t < 0`.
    pub fraction_negative: f64,
    /// Per-pair two-day spreads `sqrt(max(0, v_t))` of length `T - 1`.
    pub daily_spreads: Vec<f64>,
    /// Per-pair raw variance proxies `v_t` of length `T - 1`.
    pub daily_variance_proxies: Vec<f64>,
    /// Number of consecutive day pairs `T - 1`.
    pub n_pairs: usize,
}

/// Return convention used in the Amihud (2002) illiquidity ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmihudReturnMode {
    /// Simple return `(C_t - C_{t-1}) / C_{t-1}` (Amihud 2002 Eq. 1 default).
    SimpleReturn,
    /// Log return `ln(C_t / C_{t-1})`.
    LogReturn,
}

/// Configuration for the Amihud (2002) illiquidity estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmihudConfig {
    /// Return calculation convention.
    pub return_mode: AmihudReturnMode,
    /// Multiplicative reporting scale (default `1e6`, i.e., per $1 million of dollar volume).
    pub scale: f64,
}

impl Default for AmihudConfig {
    fn default() -> Self {
        Self {
            return_mode: AmihudReturnMode::SimpleReturn,
            scale: 1e6,
        }
    }
}

/// Output of the Amihud (2002) illiquidity estimator.
#[derive(Debug, Clone)]
pub struct AmihudResult {
    /// Scaled Amihud illiquidity `scale * mean(|r_t| / DVOL_t)` over positive-volume days.
    pub illiq: f64,
    /// Unscaled Amihud illiquidity `mean(|r_t| / DVOL_t)`.
    pub raw_illiq: f64,
    /// Scaled median daily ratio `scale * median(|r_t| / DVOL_t)`.
    pub median_illiq: f64,
    /// Scale multiplier applied to `illiq` and `median_illiq`.
    pub scale: f64,
    /// Number of valid positive-dollar-volume trading days `D`.
    pub n_valid_days: usize,
    /// Number of days skipped due to zero dollar volume.
    pub n_zero_volume_days: usize,
    /// Scaled daily ratios `scale * |r_t| / DVOL_t` for valid positive-volume days.
    pub daily_ratios: Vec<f64>,
}

/// Combined per-asset summary of all four low-frequency liquidity estimators.
#[derive(Debug, Clone)]
pub struct AssetLiquiditySummary {
    /// Asset identifier or ticker.
    pub asset: String,
    /// Number of daily observations supplied for this asset.
    pub n_days: usize,
    /// Roll (1984) result.
    pub roll: RollResult,
    /// Corwin & Schultz (2012) result.
    pub corwin_schultz: CorwinSchultzResult,
    /// Abdi & Ranaldo (2017) result.
    pub abdi_ranaldo: AbdiRanaldoResult,
    /// Amihud (2002) result.
    pub amihud: AmihudResult,
}

/// Configuration bundle for panel-wide liquidity estimation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PanelLiquidityConfig {
    /// Roll (1984) configuration.
    pub roll: RollConfig,
    /// Corwin & Schultz (2012) configuration.
    pub corwin_schultz: CorwinSchultzConfig,
    /// Amihud (2002) configuration.
    pub amihud: AmihudConfig,
    /// Worker thread count (`0` = available parallelism).
    pub num_threads: usize,
}

fn validate_hlc(highs: &[f64], lows: &[f64], closes: &[f64], context: &'static str) -> Result<()> {
    let n = highs.len();
    if lows.len() != n || closes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!("highs={}, lows={}, closes={}", n, lows.len(), closes.len()),
            context,
        });
    }
    if n < 2 {
        return Err(MicrostructError::InsufficientObservations {
            required: 2,
            actual: n,
            context,
        });
    }
    for i in 0..n {
        let (h, l, c) = (highs[i], lows[i], closes[i]);
        if !h.is_finite() || !l.is_finite() || !c.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context,
                index: Some(i),
            });
        }
        if l <= 0.0 || h <= 0.0 || c <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context,
                detail: format!("prices must be > 0 at index {i}: H={h}, L={l}, C={c}"),
            });
        }
        if h < l {
            return Err(MicrostructError::InvalidInput {
                context,
                detail: format!("high < low at index {i}: H={h}, L={l}"),
            });
        }
    }
    Ok(())
}

/// Estimates the Roll (1984) effective bid-ask spread from closing prices `P_0, ..., P_T`.
pub fn estimate_roll(closes: &[f64], config: &RollConfig) -> Result<RollResult> {
    let min_prices = match config.cov_mode {
        RollCovMode::SamplePair => 4, // 3 returns -> 2 pairs -> divisor (n - 1) >= 1
        RollCovMode::BiasedAutocov => 3, // 2 returns -> 1 pair -> divisor T = 2
    };
    if closes.len() < min_prices {
        return Err(MicrostructError::InsufficientObservations {
            required: min_prices,
            actual: closes.len(),
            context: "liquidity::estimate_roll",
        });
    }
    let require_positive = !matches!(config.return_mode, RollReturnMode::PriceChange);
    for (idx, &p) in closes.iter().enumerate() {
        if !p.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "liquidity::estimate_roll",
                index: Some(idx),
            });
        }
        if require_positive && p <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "liquidity::estimate_roll",
                detail: format!("close price must be > 0 at index {idx}, got {p}"),
            });
        }
    }

    let t_ret = closes.len() - 1;
    let mut returns = Vec::with_capacity(t_ret);
    for i in 1..closes.len() {
        let r = match config.return_mode {
            RollReturnMode::LogReturn => (closes[i] / closes[i - 1]).ln(),
            RollReturnMode::SimpleReturn => (closes[i] - closes[i - 1]) / closes[i - 1],
            RollReturnMode::PriceChange => closes[i] - closes[i - 1],
        };
        returns.push(r);
    }

    let n_pairs = t_ret - 1;
    let cov = match config.cov_mode {
        RollCovMode::SamplePair => {
            let mean1 = sum_unrolled4_compensated(&returns[1..]) / (n_pairs as f64);
            let mean0 = sum_unrolled4_compensated(&returns[..n_pairs]) / (n_pairs as f64);
            dot_shifted_unrolled4_compensated(&returns[1..], mean1, &returns[..n_pairs], mean0)
                / ((n_pairs - 1) as f64)
        }
        RollCovMode::BiasedAutocov => {
            let mean = sum_unrolled4_compensated(&returns) / (t_ret as f64);
            dot_shifted_unrolled4_compensated(&returns[1..], mean, &returns[..n_pairs], mean)
                / (t_ret as f64)
        }
    };

    let is_positive_cov = cov >= 0.0;
    let spread = if cov < 0.0 { 2.0 * (-cov).sqrt() } else { 0.0 };
    let harris_signed_spread = if cov < 0.0 {
        2.0 * (-cov).sqrt()
    } else if cov > 0.0 {
        -2.0 * cov.sqrt()
    } else {
        0.0
    };

    Ok(RollResult {
        spread,
        harris_signed_spread,
        autocovariance: cov,
        is_positive_cov,
        n_return_pairs: n_pairs,
    })
}

/// Estimates the Corwin & Schultz (2012) high-low bid-ask spread from daily `(H, L, C)` series.
pub fn estimate_corwin_schultz(
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    config: &CorwinSchultzConfig,
) -> Result<CorwinSchultzResult> {
    validate_hlc(highs, lows, closes, "liquidity::estimate_corwin_schultz")?;

    let t_len = highs.len();
    let n_pairs = t_len - 1;
    let sqrt2_plus_1 = SQRT_2 + 1.0;
    let vol_denom = (8.0 * LN_2).sqrt();

    let mut daily_spreads = Vec::with_capacity(n_pairs);
    let mut daily_untruncated_spreads = Vec::with_capacity(n_pairs);
    let mut daily_alpha = Vec::with_capacity(n_pairs);
    let mut daily_volatility = Vec::with_capacity(n_pairs);
    let mut n_neg = 0usize;

    let mut prev_hl_sq = {
        let hl = (highs[0] / lows[0]).ln();
        hl * hl
    };

    for t in 1..t_len {
        let curr_hl = (highs[t] / lows[t]).ln();
        let curr_hl_sq = curr_hl * curr_hl;
        let beta = prev_hl_sq + curr_hl_sq;
        prev_hl_sq = curr_hl_sq;

        let (h_star, l_star) = match config.overnight_adjustment {
            OvernightAdjustment::None => (highs[t], lows[t]),
            OvernightAdjustment::AdditiveTwoDay => {
                let c_prev = closes[t - 1];
                if lows[t] > c_prev {
                    let gap = lows[t] - c_prev;
                    (highs[t] - gap, c_prev)
                } else if highs[t] < c_prev {
                    let gap = c_prev - highs[t];
                    (c_prev, lows[t] + gap)
                } else {
                    (highs[t], lows[t])
                }
            }
            OvernightAdjustment::Multiplicative => {
                let c_prev = closes[t - 1];
                if lows[t] > c_prev {
                    let ratio = c_prev / lows[t];
                    (highs[t] * ratio, c_prev)
                } else if highs[t] < c_prev {
                    let ratio = c_prev / highs[t];
                    (c_prev, lows[t] * ratio)
                } else {
                    (highs[t], lows[t])
                }
            }
        };

        let h2 = highs[t - 1].max(h_star);
        let l2 = lows[t - 1].min(l_star);
        let hl2 = (h2 / l2).ln();
        let sqrt_beta = beta.sqrt();
        let alpha = sqrt2_plus_1 * (sqrt_beta - hl2);
        let s_raw = 2.0 * (0.5 * alpha).tanh();
        if s_raw < 0.0 {
            n_neg += 1;
        }
        let s_trunc = s_raw.max(0.0);
        let vol = (sqrt2_plus_1 * (SQRT_2 * hl2 - sqrt_beta) / vol_denom).max(0.0);

        daily_alpha.push(alpha);
        daily_untruncated_spreads.push(s_raw);
        daily_spreads.push(s_trunc);
        daily_volatility.push(vol);
    }

    let nf = n_pairs as f64;
    Ok(CorwinSchultzResult {
        mean_spread: sum_unrolled4_compensated(&daily_spreads) / nf,
        mean_untruncated_spread: sum_unrolled4_compensated(&daily_untruncated_spreads) / nf,
        mean_volatility: sum_unrolled4_compensated(&daily_volatility) / nf,
        fraction_negative: (n_neg as f64) / nf,
        daily_spreads,
        daily_untruncated_spreads,
        daily_alpha,
        daily_volatility,
        n_pairs,
    })
}

#[inline]
fn log_midrange(h: f64, l: f64) -> f64 {
    if h < 1.0e100 && l > 1.0e-100 {
        0.5 * (h * l).ln()
    } else {
        0.5 * (h.ln() + l.ln())
    }
}

/// Estimates the Abdi & Ranaldo (2017) close-high-low bid-ask spread from daily `(H, L, C)` series.
pub fn estimate_abdi_ranaldo(
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
) -> Result<AbdiRanaldoResult> {
    validate_hlc(highs, lows, closes, "liquidity::estimate_abdi_ranaldo")?;

    let t_len = highs.len();
    let n_pairs = t_len - 1;
    let mut daily_spreads = Vec::with_capacity(n_pairs);
    let mut daily_variance_proxies = Vec::with_capacity(n_pairs);
    let mut n_neg = 0usize;

    let mut prev_eta = log_midrange(highs[0], lows[0]);
    let mut prev_c = closes[0].ln();

    for t in 1..t_len {
        let curr_eta = log_midrange(highs[t], lows[t]);
        let v_t = 4.0 * (prev_c - prev_eta) * (prev_c - curr_eta);
        if v_t < 0.0 {
            n_neg += 1;
        }
        daily_variance_proxies.push(v_t);
        daily_spreads.push(v_t.max(0.0).sqrt());
        prev_eta = curr_eta;
        if t + 1 < t_len {
            prev_c = closes[t].ln();
        }
    }

    let nf = n_pairs as f64;
    let mean_variance_proxy = sum_unrolled4_compensated(&daily_variance_proxies) / nf;
    let spread_two_day = sum_unrolled4_compensated(&daily_spreads) / nf;
    let spread_pooled = mean_variance_proxy.max(0.0).sqrt();

    Ok(AbdiRanaldoResult {
        spread_two_day,
        spread_pooled,
        mean_variance_proxy,
        fraction_negative: (n_neg as f64) / nf,
        daily_spreads,
        daily_variance_proxies,
        n_pairs,
    })
}

/// Estimates the Amihud (2002) illiquidity ratio from daily closing prices and share volumes
/// (dollar volume `DVOL_t = close_t * volume_t`).
pub fn estimate_amihud(
    closes: &[f64],
    volumes: &[f64],
    config: &AmihudConfig,
) -> Result<AmihudResult> {
    let n = closes.len();
    if volumes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!("closes={}, volumes={}", n, volumes.len()),
            context: "liquidity::estimate_amihud",
        });
    }
    if n < 2 {
        return Err(MicrostructError::InsufficientObservations {
            required: 2,
            actual: n,
            context: "liquidity::estimate_amihud",
        });
    }
    if !config.scale.is_finite() || config.scale <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "liquidity::estimate_amihud",
            detail: format!("scale must be finite and > 0, got {}", config.scale),
        });
    }
    for i in 0..n {
        if !closes[i].is_finite() || !volumes[i].is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "liquidity::estimate_amihud",
                index: Some(i),
            });
        }
        if closes[i] <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "liquidity::estimate_amihud",
                detail: format!("close must be > 0 at index {i}, got {}", closes[i]),
            });
        }
        if volumes[i] < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "liquidity::estimate_amihud",
                detail: format!("volume must be >= 0 at index {i}, got {}", volumes[i]),
            });
        }
    }

    let mut daily_ratios = Vec::with_capacity(n - 1);
    let mut n_zero_volume_days = 0usize;
    let mut raw_sum = 0.0;
    let mut raw_comp = 0.0;

    for t in 1..n {
        let dvol = closes[t] * volumes[t];
        if dvol <= 0.0 {
            n_zero_volume_days += 1;
            continue;
        }
        let r = match config.return_mode {
            AmihudReturnMode::SimpleReturn => (closes[t] - closes[t - 1]) / closes[t - 1],
            AmihudReturnMode::LogReturn => (closes[t] / closes[t - 1]).ln(),
        };
        let raw = r.abs() / dvol;
        let sum_t = raw_sum + raw;
        if raw_sum.abs() >= raw.abs() {
            raw_comp += (raw_sum - sum_t) + raw;
        } else {
            raw_comp += (raw - sum_t) + raw_sum;
        }
        raw_sum = sum_t;
        daily_ratios.push(config.scale * raw);
    }

    if daily_ratios.is_empty() {
        return Err(MicrostructError::DegenerateData {
            context: "liquidity::estimate_amihud",
            detail: "no trading days with positive dollar volume".to_string(),
        });
    }

    let n_valid_days = daily_ratios.len();
    let raw_illiq = (raw_sum + raw_comp) / (n_valid_days as f64);
    let illiq = config.scale * raw_illiq;

    let mut scratch = daily_ratios.clone();
    let mid = n_valid_days / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let (_, hi_ref, _) = scratch.select_nth_unstable_by(mid, cmp);
    let hi = *hi_ref;
    let median_illiq = if n_valid_days % 2 == 1 {
        hi
    } else {
        let lo = scratch[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    };

    Ok(AmihudResult {
        illiq,
        raw_illiq,
        median_illiq,
        scale: config.scale,
        n_valid_days,
        n_zero_volume_days,
        daily_ratios,
    })
}

/// Scalar summary of all four low-frequency liquidity estimators for a single asset
/// without allocating per-day output series vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssetLiquidityScalars {
    /// Number of daily observations processed for this asset.
    pub n_days: usize,
    /// Roll (1984) truncated effective spread.
    pub roll_spread: f64,
    /// Harris (1990) signed effective spread.
    pub roll_harris_signed: f64,
    /// First-order return autocovariance.
    pub roll_autocov: f64,
    /// Corwin & Schultz (2012) mean zero-truncated spread.
    pub corwin_schultz_spread: f64,
    /// Corwin & Schultz (2012) mean untruncated spread.
    pub corwin_schultz_untruncated: f64,
    /// Corwin & Schultz (2012) mean implied high-low volatility.
    pub corwin_schultz_vol: f64,
    /// Corwin & Schultz (2012) fraction of negative two-day spreads.
    pub corwin_schultz_frac_neg: f64,
    /// Abdi & Ranaldo (2017) two-day corrected spread.
    pub abdi_ranaldo_two_day: f64,
    /// Abdi & Ranaldo (2017) asymptotic pooled spread.
    pub abdi_ranaldo_pooled: f64,
    /// Abdi & Ranaldo (2017) mean raw variance proxy.
    pub abdi_ranaldo_mean_var_proxy: f64,
    /// Abdi & Ranaldo (2017) fraction of negative variance proxies.
    pub abdi_ranaldo_frac_neg: f64,
    /// Amihud (2002) scaled illiquidity ratio (`None` if volume disabled or all zero).
    pub amihud_illiq: Option<f64>,
    /// Amihud (2002) unscaled illiquidity ratio.
    pub amihud_raw: Option<f64>,
    /// Amihud (2002) scaled median ratio.
    pub amihud_median: Option<f64>,
    /// Count of valid positive dollar-volume days for Amihud.
    pub amihud_valid_days: usize,
    /// Count of zero dollar-volume days skipped for Amihud.
    pub amihud_zero_volume_days: usize,
}

/// Reusable scratch workspace eliminating per-asset heap allocations in liquidity panel loops.
#[derive(Debug, Default, Clone)]
pub struct LiquidityWorkspace {
    returns: Vec<f64>,
    amihud_scratch: Vec<f64>,
}

impl LiquidityWorkspace {
    /// Creates an empty reusable liquidity workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates workspace buffers for assets up to `capacity` days.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            returns: Vec::with_capacity(capacity),
            amihud_scratch: Vec::with_capacity(capacity),
        }
    }
}

#[inline]
fn neumaier_step(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    if s.abs() >= x.abs() {
        *comp += (s - t) + x;
    } else {
        *comp += (x - t) + s;
    }
    *sum = t;
}

/// Single-pass fused liquidity estimator computing Roll (1984), Corwin-Schultz (2012),
/// Abdi-Ranaldo (2017), and optional Amihud (2002) scalars with a reusable workspace,
/// computing `ln(H)`, `ln(L)`, and `ln(C)` only once per bar.
pub fn estimate_asset_liquidity_scalars_with_ws(
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    volumes: Option<&[f64]>,
    config: &PanelLiquidityConfig,
    ws: &mut LiquidityWorkspace,
) -> Result<AssetLiquidityScalars> {
    const CTX: &str = "liquidity::estimate_asset_liquidity_scalars_with_ws";
    let n = highs.len();
    if lows.len() != n || closes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!("highs={}, lows={}, closes={}", n, lows.len(), closes.len()),
            context: CTX,
        });
    }
    if let Some(vols) = volumes {
        if vols.len() != n {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("equal lengths ({n})"),
                actual: format!("closes={n}, volumes={}", vols.len()),
                context: CTX,
            });
        }
        if !config.amihud.scale.is_finite() || config.amihud.scale <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!(
                    "amihud scale must be finite and > 0, got {}",
                    config.amihud.scale
                ),
            });
        }
    }
    let min_prices = match config.roll.cov_mode {
        RollCovMode::SamplePair => 4,
        RollCovMode::BiasedAutocov => 3,
    };
    if n < min_prices {
        return Err(MicrostructError::InsufficientObservations {
            required: min_prices,
            actual: n,
            context: CTX,
        });
    }

    ws.returns.clear();
    ws.returns.reserve(n - 1);
    if volumes.is_some() {
        ws.amihud_scratch.clear();
        ws.amihud_scratch.reserve(n - 1);
    }

    let sqrt2_plus_1 = SQRT_2 + 1.0;
    let vol_denom = (8.0 * LN_2).sqrt();

    let (h0, l0, c0) = (highs[0], lows[0], closes[0]);
    if !h0.is_finite() || !l0.is_finite() || !c0.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: CTX,
            index: Some(0),
        });
    }
    if h0 <= 0.0 || l0 <= 0.0 || c0 <= 0.0 || h0 < l0 {
        return Err(MicrostructError::InvalidInput {
            context: CTX,
            detail: format!("invalid OHLC at index 0: H={h0}, L={l0}, C={c0}"),
        });
    }
    if let Some(vols) = volumes {
        if !vols[0].is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: CTX,
                index: Some(0),
            });
        }
        if vols[0] < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("volume must be >= 0 at index 0, got {}", vols[0]),
            });
        }
    }

    let mut prev_ln_h = h0.ln();
    let mut prev_ln_l = l0.ln();
    let mut prev_ln_c = c0.ln();
    let mut prev_hl = prev_ln_h - prev_ln_l;
    let mut prev_hl_sq = prev_hl * prev_hl;
    let mut prev_eta = 0.5 * (prev_ln_h + prev_ln_l);
    let mut prev_h = h0;
    let mut prev_l = l0;
    let mut prev_c = c0;

    let mut cs_trunc_sum = 0.0;
    let mut cs_trunc_comp = 0.0;
    let mut cs_raw_sum = 0.0;
    let mut cs_raw_comp = 0.0;
    let mut cs_vol_sum = 0.0;
    let mut cs_vol_comp = 0.0;
    let mut cs_neg = 0usize;

    let mut ar_v_sum = 0.0;
    let mut ar_v_comp = 0.0;
    let mut ar_s_sum = 0.0;
    let mut ar_s_comp = 0.0;
    let mut ar_neg = 0usize;

    let mut am_raw_sum = 0.0;
    let mut am_raw_comp = 0.0;
    let mut am_zero = 0usize;

    for t in 1..n {
        let h = highs[t];
        let l = lows[t];
        let c = closes[t];
        if !h.is_finite() || !l.is_finite() || !c.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: CTX,
                index: Some(t),
            });
        }
        if h <= 0.0 || l <= 0.0 || c <= 0.0 || h < l {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("invalid OHLC at index {t}: H={h}, L={l}, C={c}"),
            });
        }
        let ln_h = h.ln();
        let ln_l = l.ln();
        let ln_c = c.ln();

        // 1. Roll return (reusing ln_c computed once).
        let r_log = ln_c - prev_ln_c;
        let r_roll = match config.roll.return_mode {
            RollReturnMode::LogReturn => r_log,
            RollReturnMode::SimpleReturn => (c - prev_c) / prev_c,
            RollReturnMode::PriceChange => c - prev_c,
        };
        ws.returns.push(r_roll);

        // 2. Corwin-Schultz two-day spread & volatility.
        let curr_hl = ln_h - ln_l;
        let curr_hl_sq = curr_hl * curr_hl;
        let beta = prev_hl_sq + curr_hl_sq;
        let (hl2, adjusted) = match config.corwin_schultz.overnight_adjustment {
            OvernightAdjustment::None => (0.0, false),
            OvernightAdjustment::AdditiveTwoDay => {
                if l > prev_c {
                    let gap = l - prev_c;
                    let h_star = h - gap;
                    let h2 = prev_h.max(h_star);
                    let l2 = prev_l.min(prev_c);
                    ((h2 / l2).ln(), true)
                } else if h < prev_c {
                    let gap = prev_c - h;
                    let l_star = l + gap;
                    let h2 = prev_h.max(prev_c);
                    let l2 = prev_l.min(l_star);
                    ((h2 / l2).ln(), true)
                } else {
                    (0.0, false)
                }
            }
            OvernightAdjustment::Multiplicative => {
                if l > prev_c {
                    let ratio = prev_c / l;
                    let h_star = h * ratio;
                    let h2 = prev_h.max(h_star);
                    let l2 = prev_l.min(prev_c);
                    ((h2 / l2).ln(), true)
                } else if h < prev_c {
                    let ratio = prev_c / h;
                    let l_star = l * ratio;
                    let h2 = prev_h.max(prev_c);
                    let l2 = prev_l.min(l_star);
                    ((h2 / l2).ln(), true)
                } else {
                    (0.0, false)
                }
            }
        };
        let hl2 = if adjusted {
            hl2
        } else if h >= prev_h {
            if l <= prev_l {
                curr_hl
            } else {
                ln_h - prev_ln_l
            }
        } else if l <= prev_l {
            prev_ln_h - ln_l
        } else {
            prev_hl
        };
        let sqrt_beta = beta.sqrt();
        let alpha = sqrt2_plus_1 * (sqrt_beta - hl2);
        let s_raw = 2.0 * (0.5 * alpha).tanh();
        if s_raw < 0.0 {
            cs_neg += 1;
        }
        neumaier_step(&mut cs_raw_sum, &mut cs_raw_comp, s_raw);
        neumaier_step(&mut cs_trunc_sum, &mut cs_trunc_comp, s_raw.max(0.0));
        let vol = (sqrt2_plus_1 * (SQRT_2 * hl2 - sqrt_beta) / vol_denom).max(0.0);
        neumaier_step(&mut cs_vol_sum, &mut cs_vol_comp, vol);

        // 3. Abdi-Ranaldo close-high-low variance proxy (reusing ln_h, ln_l, prev_ln_c).
        let curr_eta = 0.5 * (ln_h + ln_l);
        let v_t = 4.0 * (prev_ln_c - prev_eta) * (prev_ln_c - curr_eta);
        if v_t < 0.0 {
            ar_neg += 1;
        }
        neumaier_step(&mut ar_v_sum, &mut ar_v_comp, v_t);
        neumaier_step(&mut ar_s_sum, &mut ar_s_comp, v_t.max(0.0).sqrt());

        // 4. Amihud illiquidity ratio (optional).
        if let Some(vols) = volumes {
            let v = vols[t];
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: CTX,
                    index: Some(t),
                });
            }
            if v < 0.0 {
                return Err(MicrostructError::InvalidInput {
                    context: CTX,
                    detail: format!("volume must be >= 0 at index {t}, got {v}"),
                });
            }
            let dvol = c * v;
            if dvol <= 0.0 {
                am_zero += 1;
            } else {
                let r_am = match config.amihud.return_mode {
                    AmihudReturnMode::SimpleReturn => (c - prev_c) / prev_c,
                    AmihudReturnMode::LogReturn => r_log,
                };
                let raw = r_am.abs() / dvol;
                neumaier_step(&mut am_raw_sum, &mut am_raw_comp, raw);
                ws.amihud_scratch.push(config.amihud.scale * raw);
            }
        }

        prev_ln_h = ln_h;
        prev_ln_l = ln_l;
        prev_ln_c = ln_c;
        prev_hl = curr_hl;
        prev_hl_sq = curr_hl_sq;
        prev_eta = curr_eta;
        prev_h = h;
        prev_l = l;
        prev_c = c;
    }

    let t_ret = ws.returns.len();
    let n_pairs = t_ret - 1;
    let roll_autocov = match config.roll.cov_mode {
        RollCovMode::SamplePair => {
            let mean1 = sum_unrolled4_compensated(&ws.returns[1..]) / (n_pairs as f64);
            let mean0 = sum_unrolled4_compensated(&ws.returns[..n_pairs]) / (n_pairs as f64);
            dot_shifted_unrolled4_compensated(
                &ws.returns[1..],
                mean1,
                &ws.returns[..n_pairs],
                mean0,
            ) / ((n_pairs - 1) as f64)
        }
        RollCovMode::BiasedAutocov => {
            let mean = sum_unrolled4_compensated(&ws.returns) / (t_ret as f64);
            dot_shifted_unrolled4_compensated(&ws.returns[1..], mean, &ws.returns[..n_pairs], mean)
                / (t_ret as f64)
        }
    };
    let roll_spread = if roll_autocov < 0.0 {
        2.0 * (-roll_autocov).sqrt()
    } else {
        0.0
    };
    let roll_harris_signed = if roll_autocov < 0.0 {
        2.0 * (-roll_autocov).sqrt()
    } else if roll_autocov > 0.0 {
        -2.0 * roll_autocov.sqrt()
    } else {
        0.0
    };

    let nf = (n - 1) as f64;
    let ar_mean_var = (ar_v_sum + ar_v_comp) / nf;

    let (amihud_illiq, amihud_raw, amihud_median, amihud_valid_days) = if volumes.is_some() {
        let valid = ws.amihud_scratch.len();
        if valid > 0 {
            let raw = (am_raw_sum + am_raw_comp) / (valid as f64);
            let scaled = config.amihud.scale * raw;
            let mid = valid / 2;
            let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
            let (_, hi_ref, _) = ws.amihud_scratch.select_nth_unstable_by(mid, cmp);
            let hi = *hi_ref;
            let med = if valid % 2 == 1 {
                hi
            } else {
                let lo = ws.amihud_scratch[..mid]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                0.5 * (lo + hi)
            };
            (Some(scaled), Some(raw), Some(med), valid)
        } else {
            (None, None, None, 0)
        }
    } else {
        (None, None, None, 0)
    };

    Ok(AssetLiquidityScalars {
        n_days: n,
        roll_spread,
        roll_harris_signed,
        roll_autocov,
        corwin_schultz_spread: (cs_trunc_sum + cs_trunc_comp) / nf,
        corwin_schultz_untruncated: (cs_raw_sum + cs_raw_comp) / nf,
        corwin_schultz_vol: (cs_vol_sum + cs_vol_comp) / nf,
        corwin_schultz_frac_neg: (cs_neg as f64) / nf,
        abdi_ranaldo_two_day: (ar_s_sum + ar_s_comp) / nf,
        abdi_ranaldo_pooled: ar_mean_var.max(0.0).sqrt(),
        abdi_ranaldo_mean_var_proxy: ar_mean_var,
        abdi_ranaldo_frac_neg: (ar_neg as f64) / nf,
        amihud_illiq,
        amihud_raw,
        amihud_median,
        amihud_valid_days,
        amihud_zero_volume_days: am_zero,
    })
}

/// Parallelized single-asset fused liquidity estimator for large intraday series (`n >= 32,768`).
///
/// Splits the OHLC(V) bars across `num_threads` contiguous chunks with 1-bar boundary overlap
/// via `std::thread::scope`, reusing `hl2` without redundant divisions/`ln()`/`sqrt()`, and
/// merging Neumaier compensated accumulators deterministically in chunk order.
pub fn estimate_asset_liquidity_scalars_with_threads(
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    volumes: Option<&[f64]>,
    config: &PanelLiquidityConfig,
    num_threads: usize,
) -> Result<AssetLiquidityScalars> {
    const CTX: &str = "liquidity::estimate_asset_liquidity_scalars_with_threads";
    let n = highs.len();
    let resolved = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    if resolved == 1 || n < 32_768 {
        let mut ws = LiquidityWorkspace::with_capacity(n);
        return estimate_asset_liquidity_scalars_with_ws(
            highs, lows, closes, volumes, config, &mut ws,
        );
    }

    if lows.len() != n || closes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!("highs={}, lows={}, closes={}", n, lows.len(), closes.len()),
            context: CTX,
        });
    }
    if let Some(vols) = volumes {
        if vols.len() != n {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("equal lengths ({n})"),
                actual: format!("closes={n}, volumes={}", vols.len()),
                context: CTX,
            });
        }
        if !config.amihud.scale.is_finite() || config.amihud.scale <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!(
                    "amihud scale must be finite and > 0, got {}",
                    config.amihud.scale
                ),
            });
        }
        if !vols[0].is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: CTX,
                index: Some(0),
            });
        }
        if vols[0] < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("volume must be >= 0 at index 0, got {}", vols[0]),
            });
        }
    }
    let (h0, l0, c0) = (highs[0], lows[0], closes[0]);
    if !h0.is_finite() || !l0.is_finite() || !c0.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: CTX,
            index: Some(0),
        });
    }
    if h0 <= 0.0 || l0 <= 0.0 || c0 <= 0.0 || h0 < l0 {
        return Err(MicrostructError::InvalidInput {
            context: CTX,
            detail: format!("invalid OHLC at index 0: H={h0}, L={l0}, C={c0}"),
        });
    }

    struct ChunkAcc {
        returns: Vec<f64>,
        amihud_vals: Vec<f64>,
        cs_trunc_sum: f64,
        cs_trunc_comp: f64,
        cs_raw_sum: f64,
        cs_raw_comp: f64,
        cs_vol_sum: f64,
        cs_vol_comp: f64,
        cs_neg: usize,
        ar_v_sum: f64,
        ar_v_comp: f64,
        ar_s_sum: f64,
        ar_s_comp: f64,
        ar_neg: usize,
        am_raw_sum: f64,
        am_raw_comp: f64,
        am_zero: usize,
    }

    let n_pairs_total = n - 1;
    let n_workers = resolved.min((n_pairs_total / 8_192).max(1)).max(1);
    let chunk_len = n_pairs_total.div_ceil(n_workers);
    let sqrt2_plus_1 = SQRT_2 + 1.0;
    let vol_denom = (8.0 * LN_2).sqrt();

    let chunk_results: Vec<Result<ChunkAcc>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let start = 1 + w * chunk_len;
            if start >= n {
                break;
            }
            let end = (start + chunk_len).min(n);
            handles.push(scope.spawn(move || -> Result<ChunkAcc> {
                let len = end - start;
                let mut returns = Vec::with_capacity(len);
                let mut amihud_vals = if volumes.is_some() {
                    Vec::with_capacity(len)
                } else {
                    Vec::new()
                };

                let ph = highs[start - 1];
                let pl = lows[start - 1];
                let pc = closes[start - 1];
                if !ph.is_finite() || !pl.is_finite() || !pc.is_finite() {
                    return Err(MicrostructError::NonFiniteValue {
                        context: CTX,
                        index: Some(start - 1),
                    });
                }
                if ph <= 0.0 || pl <= 0.0 || pc <= 0.0 || ph < pl {
                    return Err(MicrostructError::InvalidInput {
                        context: CTX,
                        detail: format!(
                            "invalid OHLC at index {}: H={ph}, L={pl}, C={pc}",
                            start - 1
                        ),
                    });
                }
                let mut prev_ln_h = ph.ln();
                let mut prev_ln_l = pl.ln();
                let mut prev_ln_c = pc.ln();
                let mut prev_hl = prev_ln_h - prev_ln_l;
                let mut prev_hl_sq = prev_hl * prev_hl;
                let mut prev_eta = 0.5 * (prev_ln_h + prev_ln_l);
                let mut prev_h = ph;
                let mut prev_l = pl;
                let mut prev_c = pc;

                let mut acc = ChunkAcc {
                    returns: Vec::new(),
                    amihud_vals: Vec::new(),
                    cs_trunc_sum: 0.0,
                    cs_trunc_comp: 0.0,
                    cs_raw_sum: 0.0,
                    cs_raw_comp: 0.0,
                    cs_vol_sum: 0.0,
                    cs_vol_comp: 0.0,
                    cs_neg: 0,
                    ar_v_sum: 0.0,
                    ar_v_comp: 0.0,
                    ar_s_sum: 0.0,
                    ar_s_comp: 0.0,
                    ar_neg: 0,
                    am_raw_sum: 0.0,
                    am_raw_comp: 0.0,
                    am_zero: 0,
                };

                let ov_mode = config.corwin_schultz.overnight_adjustment;
                let roll_mode = config.roll.return_mode;
                let am_mode = config.amihud.return_mode;
                let am_scale = config.amihud.scale;

                for t in start..end {
                    let h = highs[t];
                    let l = lows[t];
                    let c = closes[t];
                    if !h.is_finite() || !l.is_finite() || !c.is_finite() {
                        return Err(MicrostructError::NonFiniteValue {
                            context: CTX,
                            index: Some(t),
                        });
                    }
                    if h <= 0.0 || l <= 0.0 || c <= 0.0 || h < l {
                        return Err(MicrostructError::InvalidInput {
                            context: CTX,
                            detail: format!("invalid OHLC at index {t}: H={h}, L={l}, C={c}"),
                        });
                    }
                    let ln_h = h.ln();
                    let ln_l = l.ln();
                    let ln_c = c.ln();

                    let r_log = ln_c - prev_ln_c;
                    let r_roll = match roll_mode {
                        RollReturnMode::LogReturn => r_log,
                        RollReturnMode::SimpleReturn => (c - prev_c) / prev_c,
                        RollReturnMode::PriceChange => c - prev_c,
                    };
                    returns.push(r_roll);

                    let curr_hl = ln_h - ln_l;
                    let curr_hl_sq = curr_hl * curr_hl;
                    let beta = prev_hl_sq + curr_hl_sq;
                    let (hl2, adjusted) = match ov_mode {
                        OvernightAdjustment::None => (0.0, false),
                        OvernightAdjustment::AdditiveTwoDay => {
                            if l > prev_c {
                                let h2 = prev_h.max(h - (l - prev_c));
                                let l2 = prev_l.min(prev_c);
                                ((h2 / l2).ln(), true)
                            } else if h < prev_c {
                                let h2 = prev_h.max(prev_c);
                                let l2 = prev_l.min(l + (prev_c - h));
                                ((h2 / l2).ln(), true)
                            } else {
                                (0.0, false)
                            }
                        }
                        OvernightAdjustment::Multiplicative => {
                            if l > prev_c {
                                let h2 = prev_h.max(h * (prev_c / l));
                                let l2 = prev_l.min(prev_c);
                                ((h2 / l2).ln(), true)
                            } else if h < prev_c {
                                let h2 = prev_h.max(prev_c);
                                let l2 = prev_l.min(l * (prev_c / h));
                                ((h2 / l2).ln(), true)
                            } else {
                                (0.0, false)
                            }
                        }
                    };
                    let hl2 = if adjusted {
                        hl2
                    } else if h >= prev_h {
                        if l <= prev_l {
                            curr_hl
                        } else {
                            ln_h - prev_ln_l
                        }
                    } else if l <= prev_l {
                        prev_ln_h - ln_l
                    } else {
                        prev_hl
                    };
                    let sqrt_beta = beta.sqrt();
                    let alpha = sqrt2_plus_1 * (sqrt_beta - hl2);
                    let s_raw = 2.0 * (0.5 * alpha).tanh();
                    if s_raw < 0.0 {
                        acc.cs_neg += 1;
                    }
                    neumaier_step(&mut acc.cs_raw_sum, &mut acc.cs_raw_comp, s_raw);
                    neumaier_step(
                        &mut acc.cs_trunc_sum,
                        &mut acc.cs_trunc_comp,
                        s_raw.max(0.0),
                    );
                    let vol = (sqrt2_plus_1 * (SQRT_2 * hl2 - sqrt_beta) / vol_denom).max(0.0);
                    neumaier_step(&mut acc.cs_vol_sum, &mut acc.cs_vol_comp, vol);

                    let curr_eta = 0.5 * (ln_h + ln_l);
                    let v_t = 4.0 * (prev_ln_c - prev_eta) * (prev_ln_c - curr_eta);
                    if v_t < 0.0 {
                        acc.ar_neg += 1;
                    }
                    neumaier_step(&mut acc.ar_v_sum, &mut acc.ar_v_comp, v_t);
                    neumaier_step(&mut acc.ar_s_sum, &mut acc.ar_s_comp, v_t.max(0.0).sqrt());

                    if let Some(vols) = volumes {
                        let v = vols[t];
                        if !v.is_finite() {
                            return Err(MicrostructError::NonFiniteValue {
                                context: CTX,
                                index: Some(t),
                            });
                        }
                        if v < 0.0 {
                            return Err(MicrostructError::InvalidInput {
                                context: CTX,
                                detail: format!("volume must be >= 0 at index {t}, got {v}"),
                            });
                        }
                        let dvol = c * v;
                        if dvol <= 0.0 {
                            acc.am_zero += 1;
                        } else {
                            let r_am = match am_mode {
                                AmihudReturnMode::SimpleReturn => (c - prev_c) / prev_c,
                                AmihudReturnMode::LogReturn => r_log,
                            };
                            let raw = r_am.abs() / dvol;
                            neumaier_step(&mut acc.am_raw_sum, &mut acc.am_raw_comp, raw);
                            amihud_vals.push(am_scale * raw);
                        }
                    }

                    prev_ln_h = ln_h;
                    prev_ln_l = ln_l;
                    prev_ln_c = ln_c;
                    prev_hl = curr_hl;
                    prev_hl_sq = curr_hl_sq;
                    prev_eta = curr_eta;
                    prev_h = h;
                    prev_l = l;
                    prev_c = c;
                }

                acc.returns = returns;
                acc.amihud_vals = amihud_vals;
                Ok(acc)
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MicrostructError::NumericalInstability {
                    context: CTX,
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut all_returns = Vec::with_capacity(n_pairs_total);
    let mut amihud_scratch = if volumes.is_some() {
        Vec::with_capacity(n_pairs_total)
    } else {
        Vec::new()
    };
    let mut cs_trunc_sum = 0.0;
    let mut cs_trunc_comp = 0.0;
    let mut cs_raw_sum = 0.0;
    let mut cs_raw_comp = 0.0;
    let mut cs_vol_sum = 0.0;
    let mut cs_vol_comp = 0.0;
    let mut cs_neg = 0usize;
    let mut ar_v_sum = 0.0;
    let mut ar_v_comp = 0.0;
    let mut ar_s_sum = 0.0;
    let mut ar_s_comp = 0.0;
    let mut ar_neg = 0usize;
    let mut am_raw_sum = 0.0;
    let mut am_raw_comp = 0.0;
    let mut am_zero = 0usize;

    for res in chunk_results {
        let c = res?;
        all_returns.extend_from_slice(&c.returns);
        if volumes.is_some() {
            amihud_scratch.extend_from_slice(&c.amihud_vals);
        }
        neumaier_step(
            &mut cs_trunc_sum,
            &mut cs_trunc_comp,
            c.cs_trunc_sum + c.cs_trunc_comp,
        );
        neumaier_step(
            &mut cs_raw_sum,
            &mut cs_raw_comp,
            c.cs_raw_sum + c.cs_raw_comp,
        );
        neumaier_step(
            &mut cs_vol_sum,
            &mut cs_vol_comp,
            c.cs_vol_sum + c.cs_vol_comp,
        );
        cs_neg += c.cs_neg;
        neumaier_step(&mut ar_v_sum, &mut ar_v_comp, c.ar_v_sum + c.ar_v_comp);
        neumaier_step(&mut ar_s_sum, &mut ar_s_comp, c.ar_s_sum + c.ar_s_comp);
        ar_neg += c.ar_neg;
        neumaier_step(
            &mut am_raw_sum,
            &mut am_raw_comp,
            c.am_raw_sum + c.am_raw_comp,
        );
        am_zero += c.am_zero;
    }

    let t_ret = all_returns.len();
    let n_pairs = t_ret - 1;
    let roll_autocov = match config.roll.cov_mode {
        RollCovMode::SamplePair => {
            let mean1 = sum_unrolled4_compensated(&all_returns[1..]) / (n_pairs as f64);
            let mean0 = sum_unrolled4_compensated(&all_returns[..n_pairs]) / (n_pairs as f64);
            dot_shifted_unrolled4_compensated(
                &all_returns[1..],
                mean1,
                &all_returns[..n_pairs],
                mean0,
            ) / ((n_pairs - 1) as f64)
        }
        RollCovMode::BiasedAutocov => {
            let mean = sum_unrolled4_compensated(&all_returns) / (t_ret as f64);
            dot_shifted_unrolled4_compensated(
                &all_returns[1..],
                mean,
                &all_returns[..n_pairs],
                mean,
            ) / (t_ret as f64)
        }
    };
    let roll_spread = if roll_autocov < 0.0 {
        2.0 * (-roll_autocov).sqrt()
    } else {
        0.0
    };
    let roll_harris_signed = if roll_autocov < 0.0 {
        2.0 * (-roll_autocov).sqrt()
    } else if roll_autocov > 0.0 {
        -2.0 * roll_autocov.sqrt()
    } else {
        0.0
    };

    let nf = n_pairs_total as f64;
    let ar_mean_var = (ar_v_sum + ar_v_comp) / nf;

    let (amihud_illiq, amihud_raw, amihud_median, amihud_valid_days) = if volumes.is_some() {
        let valid = amihud_scratch.len();
        if valid > 0 {
            let raw = (am_raw_sum + am_raw_comp) / (valid as f64);
            let scaled = config.amihud.scale * raw;
            let mid = valid / 2;
            let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
            let (_, hi_ref, _) = amihud_scratch.select_nth_unstable_by(mid, cmp);
            let hi = *hi_ref;
            let med = if valid % 2 == 1 {
                hi
            } else {
                let lo = amihud_scratch[..mid]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                0.5 * (lo + hi)
            };
            (Some(scaled), Some(raw), Some(med), valid)
        } else {
            (None, None, None, 0)
        }
    } else {
        (None, None, None, 0)
    };

    Ok(AssetLiquidityScalars {
        n_days: n,
        roll_spread,
        roll_harris_signed,
        roll_autocov,
        corwin_schultz_spread: (cs_trunc_sum + cs_trunc_comp) / nf,
        corwin_schultz_untruncated: (cs_raw_sum + cs_raw_comp) / nf,
        corwin_schultz_vol: (cs_vol_sum + cs_vol_comp) / nf,
        corwin_schultz_frac_neg: (cs_neg as f64) / nf,
        abdi_ranaldo_two_day: (ar_s_sum + ar_s_comp) / nf,
        abdi_ranaldo_pooled: ar_mean_var.max(0.0).sqrt(),
        abdi_ranaldo_mean_var_proxy: ar_mean_var,
        abdi_ranaldo_frac_neg: (ar_neg as f64) / nf,
        amihud_illiq,
        amihud_raw,
        amihud_median,
        amihud_valid_days,
        amihud_zero_volume_days: am_zero,
    })
}

/// Estimates scalar summaries of Roll, Corwin-Schultz, Abdi-Ranaldo, and optional Amihud
/// directly over contiguous flat SoA panel arrays with zero per-asset daily vector allocations
/// and dynamic `std::thread::scope` work stealing.
pub fn estimate_panel_liquidity_soa(
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    volumes: Option<&[f64]>,
    ranges: &[(usize, usize)],
    config: &PanelLiquidityConfig,
) -> Result<Vec<AssetLiquidityScalars>> {
    if ranges.is_empty() {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "liquidity::estimate_panel_liquidity_soa",
        });
    }
    let n_assets = ranges.len();
    let n_threads = if config.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        config.num_threads
    }
    .min(n_assets)
    .max(1);

    if n_threads == 1 || n_assets < 4 {
        let mut ws = LiquidityWorkspace::new();
        let mut out = Vec::with_capacity(n_assets);
        for &(s, e) in ranges {
            let v_slice = volumes.map(|vs| &vs[s..e]);
            out.push(estimate_asset_liquidity_scalars_with_ws(
                &highs[s..e],
                &lows[s..e],
                &closes[s..e],
                v_slice,
                config,
                &mut ws,
            )?);
        }
        return Ok(out);
    }

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next_idx;
    let parts: Vec<Result<Vec<(usize, AssetLiquidityScalars)>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, AssetLiquidityScalars)>> {
                    let mut ws = LiquidityWorkspace::new();
                    let mut local = Vec::new();
                    loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n_assets {
                            break;
                        }
                        let (s, e) = ranges[i];
                        let v_slice = volumes.map(|vs| &vs[s..e]);
                        local.push((
                            i,
                            estimate_asset_liquidity_scalars_with_ws(
                                &highs[s..e],
                                &lows[s..e],
                                &closes[s..e],
                                v_slice,
                                config,
                                &mut ws,
                            )?,
                        ));
                    }
                    Ok(local)
                }),
            );
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MicrostructError::NumericalInstability {
                    context: "liquidity::estimate_panel_liquidity_soa",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut slots: Vec<Option<AssetLiquidityScalars>> = vec![None; n_assets];
    for part in parts {
        for (i, s) in part? {
            slots[i] = Some(s);
        }
    }
    Ok(slots.into_iter().flatten().collect())
}

/// Estimates all four liquidity measures for a single asset's daily OHLCV series.
pub fn estimate_asset_liquidity(
    asset: &str,
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    volumes: &[f64],
    config: &PanelLiquidityConfig,
) -> Result<AssetLiquiditySummary> {
    let roll = estimate_roll(closes, &config.roll)?;
    let corwin_schultz = estimate_corwin_schultz(highs, lows, closes, &config.corwin_schultz)?;
    let abdi_ranaldo = estimate_abdi_ranaldo(highs, lows, closes)?;
    let amihud = estimate_amihud(closes, volumes, &config.amihud)?;
    Ok(AssetLiquiditySummary {
        asset: asset.to_string(),
        n_days: closes.len(),
        roll,
        corwin_schultz,
        abdi_ranaldo,
        amihud,
    })
}

struct FlatAssetRange {
    asset: String,
    start: usize,
    end: usize,
}

/// Estimates Roll, Corwin-Schultz, Abdi-Ranaldo, and Amihud liquidity measures across a
/// multi-asset daily panel in parallel using contiguous flat SoA buffers and `std::thread::scope`.
pub fn estimate_panel_liquidity(
    rows: &[DailyOhlcvRow],
    config: &PanelLiquidityConfig,
) -> Result<Vec<AssetLiquiditySummary>> {
    if rows.is_empty() {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "liquidity::estimate_panel_liquidity",
        });
    }

    // Pass 1: map rows to asset indices with last-asset fast path (avoids repeated hashing on sorted panels).
    let mut index_map: HashMap<&str, usize> = HashMap::new();
    let mut asset_names: Vec<String> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut row_asset_idx: Vec<usize> = Vec::with_capacity(rows.len());
    let mut last_idx: Option<usize> = None;

    for row in rows {
        let a_idx = if let Some(prev) = last_idx {
            if asset_names[prev] == row.asset {
                prev
            } else if let Some(&idx) = index_map.get(row.asset.as_str()) {
                last_idx = Some(idx);
                idx
            } else {
                let idx = asset_names.len();
                asset_names.push(row.asset.clone());
                counts.push(0);
                index_map.insert(row.asset.as_str(), idx);
                last_idx = Some(idx);
                idx
            }
        } else {
            let idx = 0usize;
            asset_names.push(row.asset.clone());
            counts.push(0);
            index_map.insert(row.asset.as_str(), idx);
            last_idx = Some(idx);
            idx
        };
        counts[a_idx] += 1;
        row_asset_idx.push(a_idx);
    }

    // Pass 2: pack into four contiguous flat SoA arrays via counting-sort offsets.
    let n_assets = asset_names.len();
    let total = rows.len();
    let mut offsets = vec![0usize; n_assets + 1];
    for i in 0..n_assets {
        offsets[i + 1] = offsets[i] + counts[i];
    }
    let mut all_highs = vec![0.0; total];
    let mut all_lows = vec![0.0; total];
    let mut all_closes = vec![0.0; total];
    let mut all_volumes = vec![0.0; total];
    let mut cursors = offsets[..n_assets].to_vec();

    for (row, &a_idx) in rows.iter().zip(row_asset_idx.iter()) {
        let pos = cursors[a_idx];
        all_highs[pos] = row.high;
        all_lows[pos] = row.low;
        all_closes[pos] = row.close;
        all_volumes[pos] = row.volume;
        cursors[a_idx] = pos + 1;
    }

    let mut ranges = Vec::with_capacity(n_assets);
    for (i, asset) in asset_names.into_iter().enumerate() {
        ranges.push(FlatAssetRange {
            asset,
            start: offsets[i],
            end: offsets[i + 1],
        });
    }

    let n_threads = if config.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        config.num_threads
    }
    .min(n_assets)
    .max(1);

    if n_threads == 1 || n_assets < 4 {
        let mut results = Vec::with_capacity(n_assets);
        for r in &ranges {
            results.push(estimate_asset_liquidity(
                &r.asset,
                &all_highs[r.start..r.end],
                &all_lows[r.start..r.end],
                &all_closes[r.start..r.end],
                &all_volumes[r.start..r.end],
                config,
            )?);
        }
        return Ok(results);
    }

    let highs_ref: &[f64] = &all_highs;
    let lows_ref: &[f64] = &all_lows;
    let closes_ref: &[f64] = &all_closes;
    let volumes_ref: &[f64] = &all_volumes;

    let chunk_size = n_assets.div_ceil(n_threads);
    let chunk_results: Vec<Result<Vec<AssetLiquiditySummary>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for chunk in ranges.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<Vec<AssetLiquiditySummary>> {
                let mut local = Vec::with_capacity(chunk.len());
                for r in chunk {
                    local.push(estimate_asset_liquidity(
                        &r.asset,
                        &highs_ref[r.start..r.end],
                        &lows_ref[r.start..r.end],
                        &closes_ref[r.start..r.end],
                        &volumes_ref[r.start..r.end],
                        config,
                    )?);
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MicrostructError::NumericalInstability {
                    context: "liquidity::estimate_panel_liquidity",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut out = Vec::with_capacity(n_assets);
    for chunk_res in chunk_results {
        out.extend(chunk_res?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_roll_exact_bid_ask_bounce() -> Result<()> {
        // Pure alternating bid-ask bounce with s = 0.02 -> p_t = 100 * exp(±0.01)
        // 1002 prices -> 1001 returns -> 1000 adjacent pairs (even, exact zero pair means):
        // SamplePair cov = -(1000 / 999) * s^2 => spread = 2 * s * sqrt(1000 / 999).
        let s = 0.02_f64;
        let mut closes = Vec::with_capacity(1002);
        for t in 0..=1001 {
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            closes.push(100.0 * (0.5 * s * sign).exp());
        }
        let mut rng = Rng::from_seed(77);
        let mut log_p = 0.0_f64;
        let mut prices = Vec::with_capacity(50_000);
        for _ in 0..50_000 {
            log_p += 0.002 * rng.standard_normal();
            let q = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
            prices.push((log_p + 0.5 * s * q).exp() * 100.0);
        }
        let res = estimate_roll(&prices, &RollConfig::default())?;
        assert!((res.spread - s).abs() < 0.001, "got {}", res.spread);
        assert!(!res.is_positive_cov);
        assert!((res.harris_signed_spread - res.spread).abs() < 1e-15);

        let alt = estimate_roll(&closes, &RollConfig::default())?;
        let expected_alt = 2.0 * s * (1000.0_f64 / 999.0).sqrt();
        assert!((alt.spread - expected_alt).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn test_corwin_schultz_and_abdi_ranaldo_and_amihud() -> Result<()> {
        let highs = vec![102.0, 104.0, 103.5, 105.0, 106.0];
        let lows = vec![99.0, 101.0, 100.0, 102.0, 103.0];
        let closes = vec![100.5, 102.5, 101.0, 104.0, 104.5];
        let volumes = vec![1000.0, 1500.0, 0.0, 2000.0, 1200.0];

        let cs = estimate_corwin_schultz(&highs, &lows, &closes, &CorwinSchultzConfig::default())?;
        assert_eq!(cs.n_pairs, 4);
        assert!(cs.mean_spread >= 0.0 && cs.mean_spread.is_finite());

        let ar = estimate_abdi_ranaldo(&highs, &lows, &closes)?;
        assert_eq!(ar.n_pairs, 4);
        assert!(ar.spread_two_day >= 0.0 && ar.spread_pooled >= 0.0);

        let am = estimate_amihud(&closes, &volumes, &AmihudConfig::default())?;
        assert_eq!(am.n_valid_days, 3);
        assert_eq!(am.n_zero_volume_days, 1);
        assert!(am.illiq > 0.0);
        Ok(())
    }
}
