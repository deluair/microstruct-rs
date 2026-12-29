//! Worked PhD Empirical Replication & Monte Carlo Power Study for `microstruct-rs`.
//!
//! Run with:
//!   cargo run --release --example phd_replication
//!
//! Pure base Rust (`std` + `microstruct-core` only; zero external crates, zero `unsafe`,
//! zero `unwrap()`/`expect()` calls). Produces:
//! - Part I: Monte Carlo finite-sample bias, RMSE, 95% CI empirical coverage, 5% size, and
//!   5% power across PIN MLE, BNS/Huang-Tauchen Bipower Variation & jump tests, low-frequency
//!   spreads (Roll, Corwin-Schultz, Abdi-Ranaldo), Parzen Realized Kernel vs. naive RV under
//!   microstructure noise, and 2-venue VECM price discovery (Hasbrouck IS, Gonzalo-Granger CS,
//!   Lien-Shrestha MIS).
//! - Part II: Worked empirical-style market-structure policy pilot (controlled Difference-in-
//!   Differences across 40 equities, 3-venue fee-cap price discovery, and intraday jump/VPIN
//!   regime shift) plus optional real-data replication on Binance Spot BTC 1-minute klines
//!   (`benchmarks/data/parity_hf.csv` and `benchmarks/data/parity_discovery.csv`).
//! - Part III: Publication-ready `booktabs` + `threeparttable` LaTeX tables printed to stdout.

#![forbid(unsafe_code)]

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use microstruct_core::discovery::{
    estimate_price_discovery, LagSelection, PriceDiscoveryConfig, PriceDiscoveryResult,
};
use microstruct_core::error::{MicrostructError, Result};
use microstruct_core::io::{
    read_multi_venue_csv, read_ohlcv_csv, BuySellDay, DailyOhlcvRow, OhlcvBar,
};
use microstruct_core::linalg::Matrix;
use microstruct_core::liquidity::{
    estimate_abdi_ranaldo, estimate_corwin_schultz, estimate_panel_liquidity, estimate_roll,
    CorwinSchultzConfig, PanelLiquidityConfig, RollConfig,
};
use microstruct_core::pin::{estimate_pin_panel, PinConfig, PinParams};
use microstruct_core::rng::Rng;
use microstruct_core::special::{norm_inv_cdf, student_t_cdf, welford_mean_var};
use microstruct_core::volatility::{
    estimate_bipower_variation, estimate_realized_kernel_from_log_prices, realized_variance,
    BipowerConfig, RealizedKernelConfig,
};
use microstruct_core::vpin::{
    estimate_vpin, estimate_vpin_from_signed_volume, BvcDistribution, BvcMode, VpinConfig,
};

// ============================================================================
// Statistical & Formatting Helpers
// ============================================================================

fn check_stat(ok: bool, msg: String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(MicrostructError::InvalidInput {
            context: "phd_replication::sanity_check",
            detail: msg,
        })
    }
}

fn rmse_of(values: &[f64], truth: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mse = values
        .iter()
        .map(|&v| {
            let d = v - truth;
            d * d
        })
        .sum::<f64>()
        / (values.len() as f64);
    mse.sqrt()
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / (values.len() as f64)
}

fn sig_stars(p_value: f64) -> &'static str {
    if p_value < 0.01 {
        "^{***}"
    } else if p_value < 0.05 {
        "^{**}"
    } else if p_value < 0.10 {
        "^{*}"
    } else {
        ""
    }
}

fn latex_escape(s: &str) -> String {
    s.replace('_', "\\_")
}

#[derive(Debug, Clone, Copy)]
struct WelchDidResult {
    mean_treat_diff: f64,
    mean_ctrl_diff: f64,
    att: f64,
    se: f64,
    df: f64,
    t_stat: f64,
    p_value: f64,
}

fn welch_did(treat_diff: &[f64], ctrl_diff: &[f64]) -> Result<WelchDidResult> {
    let n1 = treat_diff.len() as f64;
    let n0 = ctrl_diff.len() as f64;
    let (m1, v1) = welford_mean_var(treat_diff, 1)?;
    let (m0, v0) = welford_mean_var(ctrl_diff, 1)?;
    let s1 = v1 / n1;
    let s0 = v0 / n0;
    let se_sq = s1 + s0;
    let se = se_sq.sqrt();
    let att = m1 - m0;
    let t_stat = if se > 0.0 { att / se } else { 0.0 };
    let df_num = se_sq * se_sq;
    let df_den = (s1 * s1) / (n1 - 1.0) + (s0 * s0) / (n0 - 1.0);
    let df = if df_den > 0.0 {
        df_num / df_den
    } else {
        n1 + n0 - 2.0
    };
    let cdf_abs = student_t_cdf(t_stat.abs(), df)?;
    let p_value = (2.0 * (1.0 - cdf_abs)).clamp(0.0, 1.0);
    Ok(WelchDidResult {
        mean_treat_diff: m1,
        mean_ctrl_diff: m0,
        att,
        se,
        df,
        t_stat,
        p_value,
    })
}

// ============================================================================
// Synthetic DGP Generators (Deterministic via Xoshiro256++ `Rng`)
// ============================================================================

fn simulate_pin_series(params: &PinParams, n_days: usize, seed: u64) -> Result<Vec<BuySellDay>> {
    let mut rng = Rng::from_seed(seed);
    let mut days = Vec::with_capacity(n_days);
    for _ in 0..n_days {
        let u = rng.next_f64();
        let (lam_b, lam_s) = if u < 1.0 - params.alpha {
            (params.eps_b, params.eps_s)
        } else if u < 1.0 - params.alpha + params.alpha * params.delta {
            (params.eps_b, params.eps_s + params.mu)
        } else {
            (params.eps_b + params.mu, params.eps_s)
        };
        days.push(BuySellDay {
            buys: rng.poisson(lam_b)? as f64,
            sells: rng.poisson(lam_s)? as f64,
        });
    }
    Ok(days)
}

#[derive(Debug, Clone, Copy)]
struct DailySimParams {
    init_price: f64,
    spread: f64,
    daily_vol: f64,
    overnight_vol: f64,
    mean_log_vol: f64,
}

fn simulate_daily_ohlcv_asset(
    asset: &str,
    n_days: usize,
    params: DailySimParams,
    seed: u64,
) -> Vec<DailyOhlcvRow> {
    let mut rng = Rng::from_seed(seed);
    let n_sub = 24usize;
    let step_sd = params.daily_vol / (n_sub as f64).sqrt();
    let mut mid = params.init_price.ln();
    let mut rows = Vec::with_capacity(n_days);

    for t in 0..n_days {
        if t > 0 && params.overnight_vol > 0.0 {
            mid += params.overnight_vol * rng.standard_normal();
        }
        let q_open = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
        let open = (mid + 0.5 * params.spread * q_open).exp();
        let mut high = open;
        let mut low = open;
        let mut close = open;
        for _ in 0..n_sub {
            mid += step_sd * rng.standard_normal();
            let q = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
            let p = (mid + 0.5 * params.spread * q).exp();
            if p > high {
                high = p;
            }
            if p < low {
                low = p;
            }
            close = p;
        }
        let volume = (params.mean_log_vol + 0.25 * rng.standard_normal())
            .exp()
            .max(100.0);
        rows.push(DailyOhlcvRow {
            asset: asset.to_string(),
            date: format!("D{:04}", t + 1),
            open,
            high,
            low,
            close,
            volume,
        });
    }
    rows
}

fn simulate_2venue_vecm(
    t_len: usize,
    alpha0: f64,
    alpha1: f64,
    sigma: f64,
    rho: f64,
    seed: u64,
) -> Result<Matrix> {
    let mut rng = Rng::from_seed(seed);
    let mut p0 = 4.6_f64;
    let mut p1 = 4.6_f64;
    let c_off = rho;
    let c_diag = (1.0 - rho * rho).sqrt();
    let mut data = Vec::with_capacity(t_len * 2);

    // Burn-in 50 observations to initialize spread at stationarity.
    for _ in 0..50 {
        let s = p0 - p1;
        let z0 = rng.standard_normal();
        let z1 = rng.standard_normal();
        p0 += alpha0 * s + sigma * z0;
        p1 += alpha1 * s + sigma * (c_off * z0 + c_diag * z1);
    }

    for _ in 0..t_len {
        let s = p0 - p1;
        let z0 = rng.standard_normal();
        let z1 = rng.standard_normal();
        p0 += alpha0 * s + sigma * z0;
        p1 += alpha1 * s + sigma * (c_off * z0 + c_diag * z1);
        data.push(p0);
        data.push(p1);
    }
    Matrix::from_row_major(t_len, 2, data)
}

fn simulate_3venue_vecm(
    t_len: usize,
    alphas: [[f64; 2]; 3],
    sigma: [f64; 3],
    rho_corr: f64,
    seed: u64,
) -> Result<Matrix> {
    let mut rng = Rng::from_seed(seed);
    let mut p = [4.6_f64; 3];
    // Symmetric equicorrelated Cholesky factor for 3x3 correlation matrix with off-diagonal rho_corr.
    let l10 = rho_corr;
    let l11 = (1.0 - rho_corr * rho_corr).sqrt();
    let l20 = rho_corr;
    let l21 = (rho_corr - l10 * l20) / l11;
    let l22 = (1.0 - l20 * l20 - l21 * l21).sqrt();

    let mut data = Vec::with_capacity(t_len * 3);
    for t in 0..(t_len + 100) {
        let z0 = p[0] - p[1];
        let z1 = p[0] - p[2];
        let w0 = rng.standard_normal();
        let w1 = rng.standard_normal();
        let w2 = rng.standard_normal();
        let e0 = sigma[0] * w0;
        let e1 = sigma[1] * (l10 * w0 + l11 * w1);
        let e2 = sigma[2] * (l20 * w0 + l21 * w1 + l22 * w2);
        let es = [e0, e1, e2];
        for i in 0..3 {
            p[i] += alphas[i][0] * z0 + alphas[i][1] * z1 + es[i];
        }
        if t >= 100 {
            data.push(p[0]);
            data.push(p[1]);
            data.push(p[2]);
        }
    }
    Matrix::from_row_major(t_len, 3, data)
}

fn simulate_intraday_ohlcv(
    n_bars: usize,
    daily_iv: f64,
    noise_sd: f64,
    jump_size: f64,
    drift_toxicity_burst: f64,
    seed: u64,
) -> (Vec<f64>, Vec<OhlcvBar>) {
    let mut rng = Rng::from_seed(seed);
    let step_sd = (daily_iv / (n_bars as f64)).sqrt();
    let mut p_eff = 100.0_f64.ln();
    let mut log_prices = Vec::with_capacity(n_bars + 1);
    let mut bars = Vec::with_capacity(n_bars);

    let p0 = p_eff + noise_sd * rng.standard_normal();
    log_prices.push(p0);
    let mut prev_close = p0.exp();

    let burst_start = (n_bars * 45) / 100;
    let burst_end = (n_bars * 65) / 100;
    let jump_bar = n_bars / 2;

    for i in 0..n_bars {
        let mut r = step_sd * rng.standard_normal();
        if i >= burst_start && i < burst_end {
            r += drift_toxicity_burst;
        }
        if i == jump_bar && jump_size != 0.0 {
            r += jump_size;
        }
        p_eff += r;
        let lp = p_eff + noise_sd * rng.standard_normal();
        log_prices.push(lp);

        let close = lp.exp();
        let open = prev_close;
        let span = 0.25 * step_sd * open;
        let high = open.max(close) + span * rng.next_f64();
        let low = (open.min(close) - span * rng.next_f64()).max(1e-6);
        let vol_mult = if i >= burst_start && i < burst_end && drift_toxicity_burst != 0.0 {
            2.2
        } else {
            1.0
        };
        let volume = (1000.0 * vol_mult * (0.2 * rng.standard_normal()).exp()).max(50.0);
        bars.push(OhlcvBar {
            timestamp: format!("T{i:04}"),
            open,
            high,
            low,
            close,
            volume,
            taker_buy_volume: None,
        });
        prev_close = close;
    }
    (log_prices, bars)
}

// ============================================================================
// Part I Data Structures
// ============================================================================

#[derive(Debug, Clone)]
struct PinMcRow {
    t_days: usize,
    n_reps: usize,
    mean_est: f64,
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_se: f64,
    cov_95: f64,
    size_5: f64,
    power_5: f64,
    boundary_rate: f64,
    valid_se_count: usize,
}

#[derive(Debug, Clone)]
struct BvMcRow {
    n_bars: usize,
    bv_bias_x1e4: f64,
    bv_rmse_x1e4: f64,
    cov_lin_95: f64,
    cov_log_95: f64,
    size_ratio_5: f64,
    size_log_5: f64,
    // For each jump size in JUMP_SIZES: (power_ratio_5, power_log_5)
    powers: Vec<(f64, f64)>,
}

#[derive(Debug, Clone)]
struct SpreadMcRow {
    t_days: usize,
    roll_bias_bps: f64,
    roll_rmse_bps: f64,
    roll_trunc_rate: f64,
    cs_bias_bps: f64,
    cs_rmse_bps: f64,
    ar2_bias_bps: f64,
    ar2_rmse_bps: f64,
    arp_bias_bps: f64,
    arp_rmse_bps: f64,
}

#[derive(Debug, Clone)]
struct RkMcRow {
    n_bars: usize,
    rv_bias_x1e4: f64,
    rv_rmse_x1e4: f64,
    rk_bias_x1e4: f64,
    rk_rmse_x1e4: f64,
    mean_h_star: f64,
}

#[derive(Debug, Clone)]
struct VecmMcRow {
    t_len: usize,
    gg_bias: f64,
    gg_rmse: f64,
    is_mid_bias: f64,
    is_mid_rmse: f64,
    mis_bias: f64,
    mis_rmse: f64,
    mean_bound_width: f64,
}

// ============================================================================
// Part I — Monte Carlo Studies
// ============================================================================

fn run_pin_mc() -> Result<(PinParams, f64, Vec<PinMcRow>)> {
    let true_p = PinParams {
        alpha: 0.35,
        delta: 0.45,
        mu: 60.0,
        eps_b: 120.0,
        eps_s: 110.0,
    };
    let true_pin = true_p.pin();
    let false_null_pin = true_pin - 0.020; // 2.0 pp shift for power evaluation
    let sample_sizes = [60usize, 120, 250, 500];
    let n_reps = 200usize;
    let z_975 = norm_inv_cdf(0.975)?;
    let cfg = PinConfig::default();

    let mut rows = Vec::with_capacity(sample_sizes.len());
    for &t_days in &sample_sizes {
        let mut datasets: Vec<(String, Vec<BuySellDay>)> = Vec::with_capacity(n_reps);
        for rep in 0..n_reps {
            let seed = 100_000 + (t_days as u64) * 1_000 + (rep as u64);
            let days = simulate_pin_series(&true_p, t_days, seed)?;
            datasets.push((format!("T{t_days}_R{rep:03}"), days));
        }
        let panel_refs: Vec<(&str, &[BuySellDay])> = datasets
            .iter()
            .map(|(id, days)| (id.as_str(), days.as_slice()))
            .collect();
        let results = estimate_pin_panel(&panel_refs, &cfg)?;

        let mut ests = Vec::with_capacity(n_reps);
        let mut ses = Vec::with_capacity(n_reps);
        let mut covered = 0usize;
        let mut rej_true = 0usize;
        let mut rej_false = 0usize;
        let mut boundary = 0usize;

        for (_, res) in &results {
            ests.push(res.pin);
            if res.at_boundary || res.se_pin.is_none() {
                boundary += 1;
            }
            if let Some(se) = res.se_pin {
                if se.is_finite() && se > 0.0 {
                    ses.push(se);
                    let dist_true = (res.pin - true_pin).abs();
                    if dist_true <= z_975 * se {
                        covered += 1;
                    } else {
                        rej_true += 1;
                    }
                    if (res.pin - false_null_pin).abs() > z_975 * se {
                        rej_false += 1;
                    }
                }
            }
        }

        let (mean_est, var_est) = welford_mean_var(&ests, 1)?;
        let valid_n = ses.len();
        let denom = valid_n.max(1) as f64;
        rows.push(PinMcRow {
            t_days,
            n_reps,
            mean_est,
            bias: mean_est - true_pin,
            rmse: rmse_of(&ests, true_pin),
            emp_sd: var_est.sqrt(),
            mean_se: mean_of(&ses),
            cov_95: (covered as f64) / denom,
            size_5: (rej_true as f64) / denom,
            power_5: (rej_false as f64) / denom,
            boundary_rate: (boundary as f64) / (n_reps as f64),
            valid_se_count: valid_n,
        });
    }
    Ok((true_p, true_pin, rows))
}

fn run_bipower_mc() -> Result<(f64, Vec<f64>, Vec<BvMcRow>)> {
    let true_iv = 0.0004_f64;
    let bar_counts = [78usize, 195, 390, 780];
    let jump_sizes = vec![0.005_f64, 0.008, 0.012]; // 50, 80, 120 bps
    let n_reps = 500usize;
    let z_975 = norm_inv_cdf(0.975)?;
    let z_95 = norm_inv_cdf(0.95)?;
    // BNS (2004, Theorem 3) asymptotic variance constant for BV itself: pi^2/4 + pi - 3.
    let theta_bv = (PI * PI) / 4.0 + PI - 3.0;
    let bp_cfg = BipowerConfig::default();

    let mut rows = Vec::with_capacity(bar_counts.len());
    for &n_bars in &bar_counts {
        let step_sd = (true_iv / (n_bars as f64)).sqrt();
        let mut bvs = Vec::with_capacity(n_reps);
        let mut cov_lin = 0usize;
        let mut cov_log = 0usize;
        let mut valid_ci = 0usize;
        let mut size_ratio = 0usize;
        let mut size_log = 0usize;
        let mut pow_ratio = vec![0usize; jump_sizes.len()];
        let mut pow_log = vec![0usize; jump_sizes.len()];

        for rep in 0..n_reps {
            let mut rng = Rng::from_seed(200_000 + (n_bars as u64) * 1_000 + (rep as u64));
            let mut returns = Vec::with_capacity(n_bars);
            for _ in 0..n_bars {
                returns.push(step_sd * rng.standard_normal());
            }

            let bp0 = estimate_bipower_variation(&returns, &bp_cfg)?;
            bvs.push(bp0.bipower_variation);
            if bp0.bipower_variation > 0.0 && bp0.tri_power_quarticity > 0.0 {
                valid_ci += 1;
                let se_lin = (theta_bv * bp0.tri_power_quarticity / (n_bars as f64)).sqrt();
                if (bp0.bipower_variation - true_iv).abs() <= z_975 * se_lin {
                    cov_lin += 1;
                }
                let se_log = (theta_bv * bp0.tri_power_quarticity
                    / ((n_bars as f64) * bp0.bipower_variation * bp0.bipower_variation))
                    .sqrt();
                let lo = (bp0.bipower_variation.ln() - z_975 * se_log).exp();
                let hi = (bp0.bipower_variation.ln() + z_975 * se_log).exp();
                if true_iv >= lo && true_iv <= hi {
                    cov_log += 1;
                }
            }
            if bp0.z_ratio.is_some_and(|z| z > z_95) {
                size_ratio += 1;
            }
            if bp0.z_log_ratio.is_some_and(|z| z > z_95) {
                size_log += 1;
            }

            let base_mid = returns[n_bars / 2];
            for (j_idx, &kappa) in jump_sizes.iter().enumerate() {
                returns[n_bars / 2] = base_mid + kappa;
                let bpj = estimate_bipower_variation(&returns, &bp_cfg)?;
                if bpj.z_ratio.is_some_and(|z| z > z_95) {
                    pow_ratio[j_idx] += 1;
                }
                if bpj.z_log_ratio.is_some_and(|z| z > z_95) {
                    pow_log[j_idx] += 1;
                }
            }
            returns[n_bars / 2] = base_mid;
        }

        let mean_bv = mean_of(&bvs);
        let denom = n_reps as f64;
        let ci_denom = valid_ci.max(1) as f64;
        let powers = jump_sizes
            .iter()
            .enumerate()
            .map(|(j_idx, _)| {
                (
                    (pow_ratio[j_idx] as f64) / denom,
                    (pow_log[j_idx] as f64) / denom,
                )
            })
            .collect();

        rows.push(BvMcRow {
            n_bars,
            bv_bias_x1e4: (mean_bv - true_iv) * 1e4,
            bv_rmse_x1e4: rmse_of(&bvs, true_iv) * 1e4,
            cov_lin_95: (cov_lin as f64) / ci_denom,
            cov_log_95: (cov_log as f64) / ci_denom,
            size_ratio_5: (size_ratio as f64) / denom,
            size_log_5: (size_log as f64) / denom,
            powers,
        });
    }
    Ok((true_iv, jump_sizes, rows))
}

fn run_spread_mc() -> Result<(f64, Vec<SpreadMcRow>)> {
    let true_s = 0.015_f64; // 150 bps
    let sample_sizes = [60usize, 120, 250, 500];
    let n_reps = 120usize;
    let roll_cfg = RollConfig::default();
    let cs_cfg = CorwinSchultzConfig::default();

    let mut rows = Vec::with_capacity(sample_sizes.len());
    for &t_days in &sample_sizes {
        let mut r_est = Vec::with_capacity(n_reps);
        let mut r_trunc = 0usize;
        let mut cs_est = Vec::with_capacity(n_reps);
        let mut ar2_est = Vec::with_capacity(n_reps);
        let mut arp_est = Vec::with_capacity(n_reps);

        for rep in 0..n_reps {
            let seed = 300_000 + (t_days as u64) * 1_000 + (rep as u64);
            let daily = simulate_daily_ohlcv_asset(
                "MC",
                t_days,
                DailySimParams {
                    init_price: 100.0,
                    spread: true_s,
                    daily_vol: 0.015,
                    overnight_vol: 0.006,
                    mean_log_vol: 13.0,
                },
                seed,
            );
            let highs: Vec<f64> = daily.iter().map(|r| r.high).collect();
            let lows: Vec<f64> = daily.iter().map(|r| r.low).collect();
            let closes: Vec<f64> = daily.iter().map(|r| r.close).collect();

            let roll = estimate_roll(&closes, &roll_cfg)?;
            if roll.is_positive_cov {
                r_trunc += 1;
            }
            r_est.push(roll.spread);
            cs_est.push(estimate_corwin_schultz(&highs, &lows, &closes, &cs_cfg)?.mean_spread);
            let ar = estimate_abdi_ranaldo(&highs, &lows, &closes)?;
            ar2_est.push(ar.spread_two_day);
            arp_est.push(ar.spread_pooled);
        }

        let to_bps = 1e4;
        rows.push(SpreadMcRow {
            t_days,
            roll_bias_bps: (mean_of(&r_est) - true_s) * to_bps,
            roll_rmse_bps: rmse_of(&r_est, true_s) * to_bps,
            roll_trunc_rate: (r_trunc as f64) / (n_reps as f64),
            cs_bias_bps: (mean_of(&cs_est) - true_s) * to_bps,
            cs_rmse_bps: rmse_of(&cs_est, true_s) * to_bps,
            ar2_bias_bps: (mean_of(&ar2_est) - true_s) * to_bps,
            ar2_rmse_bps: rmse_of(&ar2_est, true_s) * to_bps,
            arp_bias_bps: (mean_of(&arp_est) - true_s) * to_bps,
            arp_rmse_bps: rmse_of(&arp_est, true_s) * to_bps,
        });
    }
    Ok((true_s, rows))
}

fn run_rk_mc() -> Result<(f64, f64, Vec<RkMcRow>)> {
    let true_iv = 0.0004_f64;
    let noise_sd = 0.0003_f64;
    let bar_counts = [390usize, 1560, 4680];
    let n_reps = 120usize;
    let rk_cfg = RealizedKernelConfig::default();

    let mut rows = Vec::with_capacity(bar_counts.len());
    for &n_bars in &bar_counts {
        let step_sd = (true_iv / (n_bars as f64)).sqrt();
        let mut rvs = Vec::with_capacity(n_reps);
        let mut rks = Vec::with_capacity(n_reps);
        let mut hs = Vec::with_capacity(n_reps);

        for rep in 0..n_reps {
            let mut rng = Rng::from_seed(400_000 + (n_bars as u64) * 1_000 + (rep as u64));
            let mut p_eff = 0.0_f64;
            let mut lp = Vec::with_capacity(n_bars + 1);
            let mut ret = Vec::with_capacity(n_bars);
            let mut prev = noise_sd * rng.standard_normal();
            lp.push(prev);
            for _ in 0..n_bars {
                p_eff += step_sd * rng.standard_normal();
                let obs = p_eff + noise_sd * rng.standard_normal();
                ret.push(obs - prev);
                lp.push(obs);
                prev = obs;
            }
            rvs.push(realized_variance(&ret)?);
            let rk = estimate_realized_kernel_from_log_prices(&lp, &rk_cfg)?;
            rks.push(rk.realized_kernel);
            hs.push(rk.bandwidth);
        }

        rows.push(RkMcRow {
            n_bars,
            rv_bias_x1e4: (mean_of(&rvs) - true_iv) * 1e4,
            rv_rmse_x1e4: rmse_of(&rvs, true_iv) * 1e4,
            rk_bias_x1e4: (mean_of(&rks) - true_iv) * 1e4,
            rk_rmse_x1e4: rmse_of(&rks, true_iv) * 1e4,
            mean_h_star: mean_of(&hs),
        });
    }
    Ok((true_iv, noise_sd, rows))
}

#[derive(Debug, Clone, Copy)]
struct VecmTruth {
    gg0: f64,
    is_lower0: f64,
    is_upper0: f64,
    is_mid0: f64,
    mis0: f64,
}

fn run_vecm_mc() -> Result<(VecmTruth, Vec<VecmMcRow>)> {
    let alpha0 = -0.10_f64;
    let alpha1 = 0.30_f64;
    let sigma = 0.001_f64;
    let rho = 0.40_f64;

    // Exact closed-form analytical truth for 2-venue VECM(0) with equicorrelated Omega.
    let psi0 = alpha1 / (alpha1 - alpha0); // 0.75
    let psi1 = -alpha0 / (alpha1 - alpha0); // 0.25
    let denom = psi0 * psi0 + psi1 * psi1 + 2.0 * rho * psi0 * psi1; // 0.775
    let is_upper0 = (psi0 + rho * psi1).powi(2) / denom; // 0.7225 / 0.775
    let is_lower0 = psi0 * psi0 * (1.0 - rho * rho) / denom; // 0.4725 / 0.775
    let is_mid0 = 0.5 * (is_lower0 + is_upper0);
    let r_a = 0.5 * ((1.0 + rho).sqrt() + (1.0 - rho).sqrt());
    let r_b = 0.5 * ((1.0 + rho).sqrt() - (1.0 - rho).sqrt());
    let mis0 = (psi0 * r_a + psi1 * r_b).powi(2) / denom;
    let truth = VecmTruth {
        gg0: psi0,
        is_lower0,
        is_upper0,
        is_mid0,
        mis0,
    };

    let sample_sizes = [250usize, 500, 1000, 2500];
    let n_reps = 150usize;
    let pd_cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Fixed(0),
        include_intercept: false,
        ..PriceDiscoveryConfig::default()
    };

    let mut rows = Vec::with_capacity(sample_sizes.len());
    for &t_len in &sample_sizes {
        let mut ggs = Vec::with_capacity(n_reps);
        let mut is_mids = Vec::with_capacity(n_reps);
        let mut miss = Vec::with_capacity(n_reps);
        let mut widths = Vec::with_capacity(n_reps);

        for rep in 0..n_reps {
            let seed = 500_000 + (t_len as u64) * 1_000 + (rep as u64);
            let mat = simulate_2venue_vecm(t_len, alpha0, alpha1, sigma, rho, seed)?;
            let res = estimate_price_discovery(&mat, None, &pd_cfg)?;
            let s0 = &res.shares[0];
            ggs.push(s0.gonzalo_granger);
            is_mids.push(s0.hasbrouck_mid);
            miss.push(s0.modified_is);
            widths.push(s0.hasbrouck_upper - s0.hasbrouck_lower);
        }

        rows.push(VecmMcRow {
            t_len,
            gg_bias: mean_of(&ggs) - truth.gg0,
            gg_rmse: rmse_of(&ggs, truth.gg0),
            is_mid_bias: mean_of(&is_mids) - truth.is_mid0,
            is_mid_rmse: rmse_of(&is_mids, truth.is_mid0),
            mis_bias: mean_of(&miss) - truth.mis0,
            mis_rmse: rmse_of(&miss, truth.mis0),
            mean_bound_width: mean_of(&widths),
        });
    }
    Ok((truth, rows))
}

// ============================================================================
// Part II — Worked Empirical-Style Policy Pilot & Optional Real-Data Study
// ============================================================================

#[derive(Debug, Clone)]
struct PolicyRow {
    label: &'static str,
    units: &'static str,
    did: WelchDidResult,
    true_att: Option<f64>,
}

#[derive(Debug, Clone)]
struct HfRegimeSummary {
    label: &'static str,
    rv_x1e4: f64,
    rk_x1e4: f64,
    rk_bandwidth: f64,
    bv_x1e4: f64,
    bv_stag_x1e4: Option<f64>,
    jump_share_pct: f64,
    z_ratio: Option<f64>,
    p_ratio: Option<f64>,
    vpin_normal_mean: f64,
    vpin_student_mean: f64,
    vpin_exact_mean: Option<f64>,
}

struct PolicyStudyOutput {
    did_rows: Vec<PolicyRow>,
    pin_true_pre: f64,
    pin_true_ctrl_post: f64,
    pin_true_treat_post: f64,
    pd_pre: PriceDiscoveryResult,
    pd_post: PriceDiscoveryResult,
    hf_pre: HfRegimeSummary,
    hf_post: HfRegimeSummary,
}

fn summarize_hf_regime(
    label: &'static str,
    log_prices: &[f64],
    bars: &[OhlcvBar],
    include_exact_taker: bool,
) -> Result<HfRegimeSummary> {
    let mut returns = Vec::with_capacity(log_prices.len() - 1);
    for w in log_prices.windows(2) {
        returns.push(w[1] - w[0]);
    }
    let rk =
        estimate_realized_kernel_from_log_prices(log_prices, &RealizedKernelConfig::default())?;
    let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;

    let total_vol: f64 = bars.iter().map(|b| b.volume).sum();
    let bucket_vol = total_vol / 200.0;
    let window = 50usize;

    let vpin_norm = estimate_vpin(
        bars,
        &VpinConfig {
            bucket_volume: bucket_vol,
            window_buckets: window,
            distribution: BvcDistribution::Normal,
            bvc_mode: BvcMode::TimeBar,
            ..VpinConfig::default()
        },
    )?;
    let vpin_t = estimate_vpin(
        bars,
        &VpinConfig {
            bucket_volume: bucket_vol,
            window_buckets: window,
            distribution: BvcDistribution::StudentT { df: 0.25 },
            bvc_mode: BvcMode::TimeBar,
            ..VpinConfig::default()
        },
    )?;
    let vpin_exact_mean = if include_exact_taker {
        let mut buys = Vec::with_capacity(bars.len());
        let mut sells = Vec::with_capacity(bars.len());
        let mut closes = Vec::with_capacity(bars.len());
        let mut all_present = true;
        for b in bars {
            if let Some(tb) = b.taker_buy_volume {
                let buy = tb.clamp(0.0, b.volume);
                buys.push(buy);
                sells.push((b.volume - buy).max(0.0));
                closes.push(b.close);
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            Some(
                estimate_vpin_from_signed_volume(&buys, &sells, &closes, bucket_vol, window)?
                    .mean_vpin,
            )
        } else {
            None
        }
    } else {
        None
    };

    Ok(HfRegimeSummary {
        label,
        rv_x1e4: rk.realized_variance * 1e4,
        rk_x1e4: rk.realized_kernel * 1e4,
        rk_bandwidth: rk.bandwidth,
        bv_x1e4: bp.bipower_variation * 1e4,
        bv_stag_x1e4: bp.staggered_bipower_variation.map(|v| v * 1e4),
        jump_share_pct: bp.relative_jump * 100.0,
        z_ratio: bp.z_ratio,
        p_ratio: bp.p_value_ratio,
        vpin_normal_mean: vpin_norm.mean_vpin,
        vpin_student_mean: vpin_t.mean_vpin,
        vpin_exact_mean,
    })
}

fn run_policy_study() -> Result<PolicyStudyOutput> {
    let n_per_group = 20usize;
    let t_days = 125usize;
    let base_seed = 2026_1229_u64;

    let pin_pre_p = PinParams {
        alpha: 0.30,
        delta: 0.45,
        mu: 55.0,
        eps_b: 115.0,
        eps_s: 105.0,
    };
    let pin_ctrl_post_p = PinParams {
        alpha: 0.30,
        delta: 0.45,
        mu: 55.0,
        eps_b: 115.0 * 1.03,
        eps_s: 105.0 * 1.03,
    };
    let pin_treat_post_p = PinParams {
        alpha: 0.38,
        delta: 0.45,
        mu: 80.0,
        eps_b: 115.0 * 1.03,
        eps_s: 105.0 * 1.03,
    };
    let pin_true_pre = pin_pre_p.pin();
    let pin_true_ctrl_post = pin_ctrl_post_p.pin();
    let pin_true_treat_post = pin_treat_post_p.pin();
    let true_pin_att_pp =
        ((pin_true_treat_post - pin_true_pre) - (pin_true_ctrl_post - pin_true_pre)) * 100.0;

    let mut pre_ohlcv = Vec::with_capacity(2 * n_per_group * t_days);
    let mut post_ohlcv = Vec::with_capacity(2 * n_per_group * t_days);
    let mut pre_pin_data: Vec<(String, Vec<BuySellDay>)> = Vec::with_capacity(2 * n_per_group);
    let mut post_pin_data: Vec<(String, Vec<BuySellDay>)> = Vec::with_capacity(2 * n_per_group);

    for i in 0..(2 * n_per_group) {
        let is_treated = i < n_per_group;
        let sym = if is_treated {
            format!("TR{:02}", i + 1)
        } else {
            format!("CT{:02}", i - n_per_group + 1)
        };
        let init_price = 45.0 + 3.0 * (i as f64);
        let base_vol_log = 12.6 + 0.03 * ((i % 7) as f64);

        pre_ohlcv.extend(simulate_daily_ohlcv_asset(
            &sym,
            t_days,
            DailySimParams {
                init_price,
                spread: 0.0100, // 100 bps
                daily_vol: 0.0140,
                overnight_vol: 0.0040,
                mean_log_vol: base_vol_log,
            },
            base_seed + (i as u64) * 100 + 1,
        ));
        let post_spread = if is_treated { 0.0140 } else { 0.0105 }; // +35 bps DiD ATT
        let post_vol_log = if is_treated {
            base_vol_log + 0.85_f64.ln() // -15% volume
        } else {
            base_vol_log
        };
        post_ohlcv.extend(simulate_daily_ohlcv_asset(
            &sym,
            t_days,
            DailySimParams {
                init_price,
                spread: post_spread,
                daily_vol: 0.0154, // +10% common macro volatility shift
                overnight_vol: 0.0044,
                mean_log_vol: post_vol_log,
            },
            base_seed + (i as u64) * 100 + 2,
        ));

        pre_pin_data.push((
            sym.clone(),
            simulate_pin_series(&pin_pre_p, t_days, base_seed + 10_000 + (i as u64) * 10 + 1)?,
        ));
        let post_p = if is_treated {
            &pin_treat_post_p
        } else {
            &pin_ctrl_post_p
        };
        post_pin_data.push((
            sym,
            simulate_pin_series(post_p, t_days, base_seed + 10_000 + (i as u64) * 10 + 2)?,
        ));
    }

    let liq_cfg = PanelLiquidityConfig::default();
    let liq_pre = estimate_panel_liquidity(&pre_ohlcv, &liq_cfg)?;
    let liq_post = estimate_panel_liquidity(&post_ohlcv, &liq_cfg)?;

    let pre_refs: Vec<(&str, &[BuySellDay])> = pre_pin_data
        .iter()
        .map(|(s, d)| (s.as_str(), d.as_slice()))
        .collect();
    let post_refs: Vec<(&str, &[BuySellDay])> = post_pin_data
        .iter()
        .map(|(s, d)| (s.as_str(), d.as_slice()))
        .collect();
    let pin_pre = estimate_pin_panel(&pre_refs, &PinConfig::default())?;
    let pin_post = estimate_pin_panel(&post_refs, &PinConfig::default())?;

    let split_diffs = |vals_pre: &[f64], vals_post: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut t_d = Vec::with_capacity(n_per_group);
        let mut c_d = Vec::with_capacity(n_per_group);
        for i in 0..(2 * n_per_group) {
            let d = vals_post[i] - vals_pre[i];
            if i < n_per_group {
                t_d.push(d);
            } else {
                c_d.push(d);
            }
        }
        (t_d, c_d)
    };

    let roll_pre: Vec<f64> = liq_pre.iter().map(|r| r.roll.spread * 1e4).collect();
    let roll_post: Vec<f64> = liq_post.iter().map(|r| r.roll.spread * 1e4).collect();
    let cs_pre: Vec<f64> = liq_pre
        .iter()
        .map(|r| r.corwin_schultz.mean_spread * 1e4)
        .collect();
    let cs_post: Vec<f64> = liq_post
        .iter()
        .map(|r| r.corwin_schultz.mean_spread * 1e4)
        .collect();
    let ar2_pre: Vec<f64> = liq_pre
        .iter()
        .map(|r| r.abdi_ranaldo.spread_two_day * 1e4)
        .collect();
    let ar2_post: Vec<f64> = liq_post
        .iter()
        .map(|r| r.abdi_ranaldo.spread_two_day * 1e4)
        .collect();
    let arp_pre: Vec<f64> = liq_pre
        .iter()
        .map(|r| r.abdi_ranaldo.spread_pooled * 1e4)
        .collect();
    let arp_post: Vec<f64> = liq_post
        .iter()
        .map(|r| r.abdi_ranaldo.spread_pooled * 1e4)
        .collect();
    let am_pre: Vec<f64> = liq_pre.iter().map(|r| r.amihud.illiq).collect();
    let am_post: Vec<f64> = liq_post.iter().map(|r| r.amihud.illiq).collect();
    let pin_v_pre: Vec<f64> = pin_pre.iter().map(|(_, r)| r.pin * 100.0).collect();
    let pin_v_post: Vec<f64> = pin_post.iter().map(|(_, r)| r.pin * 100.0).collect();

    let (rt, rc) = split_diffs(&roll_pre, &roll_post);
    let (cst, csc) = split_diffs(&cs_pre, &cs_post);
    let (ar2t, ar2c) = split_diffs(&ar2_pre, &ar2_post);
    let (arpt, arpc) = split_diffs(&arp_pre, &arp_post);
    let (amt, amc) = split_diffs(&am_pre, &am_post);
    let (pt, pc) = split_diffs(&pin_v_pre, &pin_v_post);

    let did_rows = vec![
        PolicyRow {
            label: "Roll (1984) Spread",
            units: "bps",
            did: welch_did(&rt, &rc)?,
            true_att: Some(35.0),
        },
        PolicyRow {
            label: "Corwin--Schultz (2012) Spread",
            units: "bps",
            did: welch_did(&cst, &csc)?,
            true_att: Some(35.0),
        },
        PolicyRow {
            label: "Abdi--Ranaldo (2017) 2-Day Spread",
            units: "bps",
            did: welch_did(&ar2t, &ar2c)?,
            true_att: Some(35.0),
        },
        PolicyRow {
            label: "Abdi--Ranaldo (2017) Pooled Spread",
            units: "bps",
            did: welch_did(&arpt, &arpc)?,
            true_att: Some(35.0),
        },
        PolicyRow {
            label: "Amihud (2002) ILLIQ (bps/\\$M)",
            units: "bps/\\$M",
            did: welch_did(
                &amt.iter().map(|v| v * 1e4).collect::<Vec<_>>(),
                &amc.iter().map(|v| v * 1e4).collect::<Vec<_>>(),
            )?,
            true_att: None,
        },
        PolicyRow {
            label: "PIN MLE (EKOP/YZ)",
            units: "pp",
            did: welch_did(&pt, &pc)?,
            true_att: Some(true_pin_att_pp),
        },
    ];

    // 3-venue fee-cap reform price discovery (Pre vs Post).
    let venue_names = vec![
        "PrimaryLit".to_string(),
        "InvertedFee".to_string(),
        "MakerTaker".to_string(),
    ];
    let pd_cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Bic { max_lags: 5 },
        ..PriceDiscoveryConfig::default()
    };
    // Pre-pilot: InvertedFee reacts slowly (leads price discovery), PrimaryLit adjusts faster.
    let pre_venues = simulate_3venue_vecm(
        2_500,
        [[-0.25, -0.15], [0.08, 0.0], [0.0, 0.30]],
        [0.0008, 0.0006, 0.0009],
        0.35,
        base_seed + 50_001,
    )?;
    // Post-pilot fee cap: PrimaryLit becomes the dominant price leader.
    let post_venues = simulate_3venue_vecm(
        2_500,
        [[-0.04, -0.04], [0.35, 0.0], [0.0, 0.32]],
        [0.0006, 0.0009, 0.0009],
        0.35,
        base_seed + 50_002,
    )?;
    let pd_pre = estimate_price_discovery(&pre_venues, Some(&venue_names), &pd_cfg)?;
    let pd_post = estimate_price_discovery(&post_venues, Some(&venue_names), &pd_cfg)?;

    // Intraday high-frequency volatility & flow toxicity (Pre calm vs Post macro shock + 90 bps jump).
    let (pre_lp, pre_bars) =
        simulate_intraday_ohlcv(1_560, 0.00025, 0.00018, 0.0, 0.0, base_seed + 70_001);
    let (post_lp, post_bars) =
        simulate_intraday_ohlcv(1_560, 0.00050, 0.00025, 0.0090, 0.00018, base_seed + 70_002);
    let hf_pre = summarize_hf_regime("Pre-Pilot (Calm)", &pre_lp, &pre_bars, false)?;
    let hf_post = summarize_hf_regime(
        "Post-Pilot (Shock + 90 bps Jump)",
        &post_lp,
        &post_bars,
        false,
    )?;

    Ok(PolicyStudyOutput {
        did_rows,
        pin_true_pre,
        pin_true_ctrl_post,
        pin_true_treat_post,
        pd_pre,
        pd_post,
        hf_pre,
        hf_post,
    })
}

struct RealDataOutput {
    n_discovery_rows: usize,
    discovery: PriceDiscoveryResult,
    n_hf_rows: usize,
    hf: HfRegimeSummary,
}

fn run_real_binance_replication() -> Result<Option<RealDataOutput>> {
    let disc_path = Path::new("benchmarks/data/parity_discovery.csv");
    let hf_path = Path::new("benchmarks/data/parity_hf.csv");
    if !disc_path.exists() || !hf_path.exists() {
        return Ok(None);
    }

    let mv = read_multi_venue_csv(disc_path)?;
    let pd = estimate_price_discovery(
        &mv.prices,
        Some(&mv.venue_names),
        &PriceDiscoveryConfig {
            lag_selection: LagSelection::Bic { max_lags: 10 },
            ..PriceDiscoveryConfig::default()
        },
    )?;

    let bars = read_ohlcv_csv(hf_path)?;
    let log_prices: Vec<f64> = bars.iter().map(|b| b.close.ln()).collect();
    let hf = summarize_hf_regime("Binance BTCUSDT 1m (2025-12)", &log_prices, &bars, true)?;

    Ok(Some(RealDataOutput {
        n_discovery_rows: mv.prices.rows(),
        discovery: pd,
        n_hf_rows: bars.len(),
        hf,
    }))
}

// ============================================================================
// Part III — Publication-Ready LaTeX Table Printers
// ============================================================================

fn print_table1_pin_latex(true_p: &PinParams, true_pin: f64, rows: &[PinMcRow]) {
    println!("% Table 1: Monte Carlo Finite-Sample Performance of PIN MLE");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!(
        "\\caption{{Monte Carlo Finite-Sample Performance of PIN MLE ($R = {}$, $\\text{{PIN}}^* = {:.6}$)}}",
        rows[0].n_reps, true_pin
    );
    println!("\\label{{tab:mc_pin}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{rrrrrrrrr}}");
    println!("\\toprule");
    println!(
        "$T$ & Mean $\\widehat{{\\text{{PIN}}}}$ & Bias & RMSE & Emp. SD & Mean SE & 95\\% Cov. & 5\\% Size & 5\\% Power \\\\"
    );
    println!("\\midrule");
    for r in rows {
        println!(
            "{} & {:.5} & {:+.5} & {:.5} & {:.5} & {:.5} & {:.1}\\% & {:.1}\\% & {:.1}\\% \\\\",
            r.t_days,
            r.mean_est,
            r.bias,
            r.rmse,
            r.emp_sd,
            r.mean_se,
            r.cov_95 * 100.0,
            r.size_5 * 100.0,
            r.power_5 * 100.0
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item Notes: Structural DGP $(\\alpha, \\delta, \\mu, \\varepsilon_b, \\varepsilon_s) = ({:.2}, {:.2}, {:.0}, {:.0}, {:.0})$, yielding $\\text{{PIN}}^* = {:.6}$. Estimated with Yan \\& Zhang (2012) 125-start grid, Lin \\& Ke (2011) log-sum-exp likelihood, and Louis (1982) observed-Hessian delta-method SEs. Power is two-sided Wald rejection at $\\alpha = 0.05$ against $H_0: \\text{{PIN}} = \\text{{PIN}}^* - 0.020$. Boundary/singular-Hessian counts (out of {}): {}.",
        true_p.alpha,
        true_p.delta,
        true_p.mu,
        true_p.eps_b,
        true_p.eps_s,
        true_pin,
        rows[0].n_reps,
        rows.iter()
            .map(|r| format!(
                "$T={}$: {} ({:.1}\\%)",
                r.t_days,
                r.n_reps - r.valid_se_count,
                r.boundary_rate * 100.0
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");
}

fn print_table2_bipower_latex(true_iv: f64, jump_sizes: &[f64], rows: &[BvMcRow]) {
    println!("% Table 2: Monte Carlo Size, Power, and 95% CI Coverage of Bipower Variation");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!(
        "\\caption{{Bipower Variation 95\\% CI Coverage and BNS Jump Test Size \\& Power ($R = 500$, $\\text{{IV}}^* = {:.1}\\times 10^{{-4}}$)}}",
        true_iv * 1e4
    );
    println!("\\label{{tab:mc_bipower}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{rrrrrrrrrrr}}");
    println!("\\toprule");
    println!("& \\multicolumn{{2}}{{c}}{{BV ($\\times 10^4$)}} & \\multicolumn{{2}}{{c}}{{95\\% CI Cov.}} & \\multicolumn{{2}}{{c}}{{5\\% Size ($\\kappa=0$)}} & \\multicolumn{{2}}{{c}}{{Power ($\\kappa={} $ bps)}} & \\multicolumn{{2}}{{c}}{{Power ($\\kappa={} $ bps)}} \\\\",
        (jump_sizes[1] * 1e4).round() as usize,
        (jump_sizes[2] * 1e4).round() as usize
    );
    println!("\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}\\cmidrule(lr){{6-7}}\\cmidrule(lr){{8-9}}\\cmidrule(lr){{10-11}}");
    println!("$n$ & Bias & RMSE & Lin. & Log & $Z_{{\\text{{ratio}}}}$ & $Z_{{\\text{{log}}}}$ & $Z_{{\\text{{ratio}}}}$ & $Z_{{\\text{{log}}}}$ & $Z_{{\\text{{ratio}}}}$ & $Z_{{\\text{{log}}}}$ \\\\");
    println!("\\midrule");
    for r in rows {
        println!(
            "{} & {:+.3} & {:.3} & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% \\\\",
            r.n_bars,
            r.bv_bias_x1e4,
            r.bv_rmse_x1e4,
            r.cov_lin_95 * 100.0,
            r.cov_log_95 * 100.0,
            r.size_ratio_5 * 100.0,
            r.size_log_5 * 100.0,
            r.powers[1].0 * 100.0,
            r.powers[1].1 * 100.0,
            r.powers[2].0 * 100.0,
            r.powers[2].1 * 100.0,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item Notes: One-sided tests at nominal 5\\% ($z_{{0.95}} = 1.6449$) with Huang \\& Tauchen (2005) finite-sample adjustments. For reference, power at the smallest jump $\\kappa = {}$ bps ($Z_{{\\text{{ratio}}}}$ / $Z_{{\\text{{log}}}}$): {}.",
        (jump_sizes[0] * 1e4).round() as usize,
        rows.iter()
            .map(|r| format!(
                "$n={}$: {:.1}\\%/{:.1}\\%",
                r.n_bars,
                r.powers[0].0 * 100.0,
                r.powers[0].1 * 100.0
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");
}

fn print_table3_multi_latex(
    true_s: f64,
    spread_rows: &[SpreadMcRow],
    true_iv: f64,
    noise_sd: f64,
    rk_rows: &[RkMcRow],
    vecm_truth: &VecmTruth,
    vecm_rows: &[VecmMcRow],
) {
    println!("% Table 3: Monte Carlo Comparison of Spreads, Realized Kernel, and Price Discovery");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Accuracy: Spreads, Parzen Realized Kernel, and VECM Price Discovery}}");
    println!("\\label{{tab:mc_multi}}");
    println!("\\small");

    println!("\\textbf{{Panel A: Low-Frequency Spread Estimators (bps; $s^* = {:.0}$ bps, $R = 120$)}} \\\\[2pt]", true_s * 1e4);
    println!("\\begin{{tabular}}{{rrrrrrrrrr}}");
    println!("\\toprule");
    println!("& \\multicolumn{{3}}{{c}}{{Roll (1984)}} & \\multicolumn{{2}}{{c}}{{Corwin--Schultz}} & \\multicolumn{{2}}{{c}}{{AR 2-Day}} & \\multicolumn{{2}}{{c}}{{AR Pooled}} \\\\");
    println!(
        "\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-6}}\\cmidrule(lr){{7-8}}\\cmidrule(lr){{9-10}}"
    );
    println!("$T$ & Bias & RMSE & Trunc. & Bias & RMSE & Bias & RMSE & Bias & RMSE \\\\");
    println!("\\midrule");
    for r in spread_rows {
        println!(
            "{} & {:+.1} & {:.1} & {:.1}\\% & {:+.1} & {:.1} & {:+.1} & {:.1} & {:+.1} & {:.1} \\\\",
            r.t_days,
            r.roll_bias_bps,
            r.roll_rmse_bps,
            r.roll_trunc_rate * 100.0,
            r.cs_bias_bps,
            r.cs_rmse_bps,
            r.ar2_bias_bps,
            r.ar2_rmse_bps,
            r.arp_bias_bps,
            r.arp_rmse_bps
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}\\\\[8pt]");

    println!(
        "\\textbf{{Panel B: Parzen Realized Kernel vs.\\ Naive RV ($\\times 10^4$; $\\text{{IV}}^* = {:.1}$, $\\omega = {:.1}$ bps, $R = 120$)}} \\\\[2pt]",
        true_iv * 1e4,
        noise_sd * 1e4
    );
    println!("\\begin{{tabular}}{{rrrrrr}}");
    println!("\\toprule");
    println!("$n$ & RV Bias & RV RMSE & Parzen RK Bias & Parzen RK RMSE & Mean $H^*$ \\\\");
    println!("\\midrule");
    for r in rk_rows {
        println!(
            "{} & {:+.2} & {:.2} & {:+.3} & {:.3} & {:.2} \\\\",
            r.n_bars, r.rv_bias_x1e4, r.rv_rmse_x1e4, r.rk_bias_x1e4, r.rk_rmse_x1e4, r.mean_h_star
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}\\\\[8pt]");

    println!(
        "\\textbf{{Panel C: 2-Venue VECM Price Discovery Shares (Venue 1; $R = 150$, $\\rho = 0.40$)}} \\\\[2pt]"
    );
    println!("\\begin{{tabular}}{{rrrrrrrr}}");
    println!("\\toprule");
    println!("$T$ & GG Bias & GG RMSE & $\\text{{IS}}_{{\\text{{mid}}}}$ Bias & $\\text{{IS}}_{{\\text{{mid}}}}$ RMSE & MIS Bias & MIS RMSE & Mean IS Width \\\\");
    println!("\\midrule");
    for r in vecm_rows {
        println!(
            "{} & {:+.4} & {:.4} & {:+.4} & {:.4} & {:+.4} & {:.4} & {:.4} \\\\",
            r.t_len,
            r.gg_bias,
            r.gg_rmse,
            r.is_mid_bias,
            r.is_mid_rmse,
            r.mis_bias,
            r.mis_rmse,
            r.mean_bound_width
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item Notes: Panel C exact analytical shares for Venue 1 are $\\text{{CS}}^{{\\text{{GG}}}}_1 = {:.4}$, Hasbrouck $[\\text{{IS}}^{{\\text{{lo}}}}_1, \\text{{IS}}^{{\\text{{hi}}}}_1] = [{:.4}, {:.4}]$ (midpoint {:.4}, width {:.4}), and Lien--Shrestha $\\text{{MIS}}_1 = {:.4}$.",
        vecm_truth.gg0,
        vecm_truth.is_lower0,
        vecm_truth.is_upper0,
        vecm_truth.is_mid0,
        vecm_truth.is_upper0 - vecm_truth.is_lower0,
        vecm_truth.mis0
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");
}

fn print_table4_policy_latex(out: &PolicyStudyOutput) {
    println!("% Table 4: Worked Market-Structure Policy Pilot (Controlled DiD Simulation)");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Controlled Market-Structure Policy Pilot: Difference-in-Differences, Price Discovery, and Flow Toxicity}}");
    println!("\\label{{tab:policy_did}}");
    println!("\\small");

    println!("\\textbf{{Panel A: Difference-in-Differences Treatment Effects (20 Treated vs.\\ 20 Control, $T_{{\\text{{pre}}}}=T_{{\\text{{post}}}}=125$)}} \\\\[2pt]");
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Outcome & Units & $\\overline{{\\Delta y}}_{{\\text{{treat}}}}$ & $\\overline{{\\Delta y}}_{{\\text{{ctrl}}}}$ & DiD $\\widehat{{\\text{{ATT}}}}$ & $t$-stat & True ATT \\\\");
    println!("\\midrule");
    for r in &out.did_rows {
        let true_str = match r.true_att {
            Some(v) => format!("{v:+.2}"),
            None => "---".to_string(),
        };
        println!(
            "{} & {} & {:+.2} & {:+.2} & ${:+.2}{}$ & {:.2} & {} \\\\",
            r.label,
            r.units,
            r.did.mean_treat_diff,
            r.did.mean_ctrl_diff,
            r.did.att,
            sig_stars(r.did.p_value),
            r.did.t_stat,
            true_str
        );
        let p_str = if r.did.p_value < 0.001 {
            "$[p<0.001]$".to_string()
        } else {
            format!("$[p={:.3}]$", r.did.p_value)
        };
        println!(
            "& & & & ({:.2}) & {} & $\\text{{df}}={:.1}$ \\\\",
            r.did.se, p_str, r.did.df
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}\\\\[8pt]");

    println!(
        "\\textbf{{Panel B: 3-Venue Price Discovery Pre vs.\\ Post Fee-Cap Reform ($K_{{\\text{{pre}}}}={}$, $K_{{\\text{{post}}}}={}$)}} \\\\[2pt]",
        out.pd_pre.vecm.lags, out.pd_post.vecm.lags
    );
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Venue & Pre $\\text{{IS}}_{{\\text{{mid}}}}$ & Pre GG & Pre MIS & Post $\\text{{IS}}_{{\\text{{mid}}}}$ & Post GG & Post MIS \\\\");
    println!("\\midrule");
    for (sp, sq) in out.pd_pre.shares.iter().zip(out.pd_post.shares.iter()) {
        println!(
            "{} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\\\",
            latex_escape(&sp.venue_name),
            sp.hasbrouck_mid,
            sp.gonzalo_granger,
            sp.modified_is,
            sq.hasbrouck_mid,
            sq.gonzalo_granger,
            sq.modified_is
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}\\\\[8pt]");

    println!("\\textbf{{Panel C: Intraday Volatility \\& Order-Flow Toxicity ($n = 1{{,}}560$ 1-min bars)}} \\\\[2pt]");
    println!("\\begin{{tabular}}{{lrrrrrrr}}");
    println!("\\toprule");
    println!("Regime & RV & Parzen RK ($H^*$) & BV & Jump \\% & $Z_{{\\text{{ratio}}}}$ ($p$) & VPIN (N) & VPIN ($t_{{0.25}}$) \\\\");
    println!("\\midrule");
    for hf in [&out.hf_pre, &out.hf_post] {
        let p_val = hf.p_ratio.unwrap_or(f64::NAN);
        let p_str = if p_val < 0.001 {
            "<0.001".to_string()
        } else {
            format!("{p_val:.3}")
        };
        println!(
            "{} & {:.2} & {:.2} ({:.1}) & {:.2} & {:.1}\\% & {:.2} ({}) & {:.3} & {:.3} \\\\",
            hf.label,
            hf.rv_x1e4,
            hf.rk_x1e4,
            hf.rk_bandwidth,
            hf.bv_x1e4,
            hf.jump_share_pct,
            hf.z_ratio.unwrap_or(f64::NAN),
            p_str,
            hf.vpin_normal_mean,
            hf.vpin_student_mean
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!(
        "\\item Notes: Controlled synthetic pilot (seed \\texttt{{20261229}}), not real equity filings. Both groups share a common macro volatility (+10\\%) and spread (+5 bps) shift; treated equities receive an additional +35 bps spread shock, $-15\\%$ volume, and PIN shift ($\\text{{PIN}}^*$: {:.2}\\% pre $\\to$ {:.2}\\% post control / {:.2}\\% post treated). Welch heteroskedasticity-robust SEs in parentheses, two-sided $p$-values in brackets, and Welch--Satterthwaite degrees of freedom under True ATT; $^{{***}}\\,p<0.01$, $^{{**}}\\,p<0.05$, $^{{*}}\\,p<0.10$. Amihud ILLIQ is rescaled by $10^4$ from default \\texttt{{scale=1e6}} units to bps/\\$M. Panel C variances scaled by $10^4$.",
        out.pin_true_pre * 100.0,
        out.pin_true_ctrl_post * 100.0,
        out.pin_true_treat_post * 100.0
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");
}

fn print_table5_real_binance_latex(real: &RealDataOutput) {
    println!("% Table 5: Real-Data Empirical Replication — Binance Spot BTC 1-Minute Markets");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!(
        "\\caption{{Empirical Replication on Real Binance Spot BTC 1-Minute Markets (2025-12)}}"
    );
    println!("\\label{{tab:real_binance}}");
    println!("\\small");

    println!(
        "\\textbf{{Panel A: 3-Venue VECM Price Discovery ($T = {}$, BIC lag $K = {}$)}} \\\\[2pt]",
        real.n_discovery_rows, real.discovery.vecm.lags
    );
    println!("\\begin{{tabular}}{{lrrrrr}}");
    println!("\\toprule");
    println!("Venue & $\\text{{IS}}^{{\\text{{lower}}}}$ & $\\text{{IS}}^{{\\text{{upper}}}}$ & $\\text{{IS}}_{{\\text{{mid}}}}$ & GG CS & Lien--Shrestha MIS \\\\");
    println!("\\midrule");
    for s in &real.discovery.shares {
        println!(
            "{} & {:.4} & {:.4} & {:.4} & {:.4} & {:.4} \\\\",
            latex_escape(&s.venue_name),
            s.hasbrouck_lower,
            s.hasbrouck_upper,
            s.hasbrouck_mid,
            s.gonzalo_granger,
            s.modified_is
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}\\\\[8pt]");

    let hf = &real.hf;
    println!(
        "\\textbf{{Panel B: BTCUSDT Volatility, Jumps \\& Toxicity ($n = {}$ 1-min bars)}} \\\\[2pt]",
        real.n_hf_rows
    );
    println!("\\begin{{tabular}}{{lr}}");
    println!("\\toprule");
    println!("Metric & Estimate \\\\");
    println!("\\midrule");
    println!(
        "Realized Variance $\\text{{RV}}$ ($\\times 10^4$) & {:.4} \\\\",
        hf.rv_x1e4
    );
    println!(
        "Parzen Realized Kernel $K(X)$ ($\\times 10^4$, $H^* = {:.2}$) & {:.4} \\\\",
        hf.rk_bandwidth, hf.rk_x1e4
    );
    println!(
        "Bipower Variation $\\text{{BV}}$ ($\\times 10^4$) & {:.4} \\\\",
        hf.bv_x1e4
    );
    if let Some(stag) = hf.bv_stag_x1e4 {
        println!("Staggered Bipower Variation $\\text{{BV}}_{{\\text{{stag}}}}$ ($\\times 10^4$) & {:.4} \\\\", stag);
    }
    println!(
        "Relative Jump Share $(\\text{{RV}} - \\text{{BV}})/\\text{{RV}}$ & {:.2}\\% \\\\",
        hf.jump_share_pct
    );
    println!(
        "Huang--Tauchen $Z_{{\\text{{ratio}}}}$ (one-sided $p$) & {:.3} ({:.4}) \\\\",
        hf.z_ratio.unwrap_or(f64::NAN),
        hf.p_ratio.unwrap_or(f64::NAN)
    );
    println!(
        "Mean VPIN (Normal BVC, 200 buckets, $n=50$) & {:.4} \\\\",
        hf.vpin_normal_mean
    );
    println!(
        "Mean VPIN (Student-$t_{{0.25}}$ BVC) & {:.4} \\\\",
        hf.vpin_student_mean
    );
    if let Some(ex) = hf.vpin_exact_mean {
        println!(
            "Mean VPIN (Exact Exchange Taker-Buy Volume) & {:.4} \\\\",
            ex
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]\\footnotesize");
    println!("\\item Notes: Data sourced from verified Binance Public Data 1-minute Spot klines documented in \\texttt{{docs/DATA\\_PROVENANCE.md}} (\\texttt{{parity\\_discovery.csv}} and \\texttt{{parity\\_hf.csv}}).");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}\n");
}

// ============================================================================
// Main Driver & Statistical Sanity Assertions
// ============================================================================

fn main() -> Result<()> {
    let t_start = Instant::now();
    println!("================================================================================");
    println!("microstruct-rs — Deepening Pass 3: PhD Replication & Monte Carlo Power Study");
    println!("================================================================================\n");

    let (pin_true_p, pin_true_val, pin_rows) = run_pin_mc()?;
    let (bv_true_iv, jump_sizes, bv_rows) = run_bipower_mc()?;
    let (spread_true, spread_rows) = run_spread_mc()?;
    let (rk_true_iv, rk_noise_sd, rk_rows) = run_rk_mc()?;
    let (vecm_truth, vecm_rows) = run_vecm_mc()?;
    let policy = run_policy_study()?;
    let real_binance = run_real_binance_replication()?;

    // Emit publication-ready LaTeX tables.
    print_table1_pin_latex(&pin_true_p, pin_true_val, &pin_rows);
    print_table2_bipower_latex(bv_true_iv, &jump_sizes, &bv_rows);
    print_table3_multi_latex(
        spread_true,
        &spread_rows,
        rk_true_iv,
        rk_noise_sd,
        &rk_rows,
        &vecm_truth,
        &vecm_rows,
    );
    print_table4_policy_latex(&policy);
    if let Some(ref real) = real_binance {
        print_table5_real_binance_latex(real);
    } else {
        println!(
            "% Note: benchmarks/data/parity_{{hf,discovery}}.csv not found; Table 5 skipped.\n"
        );
    }

    // Internal statistical sanity checks verifying convergence & power properties.
    let pin_500 = &pin_rows[pin_rows.len() - 1];
    check_stat(
        (0.88..=1.00).contains(&pin_500.cov_95),
        format!(
            "PIN T=500 95% CI coverage {:.3} outside [0.88, 1.00]",
            pin_500.cov_95
        ),
    )?;
    check_stat(
        pin_500.rmse < pin_rows[0].rmse,
        format!(
            "PIN RMSE did not decrease from T=60 ({:.5}) to T=500 ({:.5})",
            pin_rows[0].rmse, pin_500.rmse
        ),
    )?;

    let bv_780 = &bv_rows[bv_rows.len() - 1];
    check_stat(
        bv_780.powers[2].0 >= 0.95 && bv_780.powers[2].1 >= 0.95,
        format!(
            "BNS jump power at n=780, kappa=120 bps below 0.95: ({:.3}, {:.3})",
            bv_780.powers[2].0, bv_780.powers[2].1
        ),
    )?;
    check_stat(
        (0.02..=0.10).contains(&bv_780.size_ratio_5),
        format!(
            "BNS Z_ratio empirical 5% size at n=780 out of range: {:.3}",
            bv_780.size_ratio_5
        ),
    )?;

    let rk_4680 = &rk_rows[rk_rows.len() - 1];
    check_stat(
        rk_4680.rk_rmse_x1e4 < 0.05 * rk_4680.rv_rmse_x1e4,
        format!(
            "Parzen RK RMSE ({:.3}) should be <5% of naive RV RMSE ({:.2}) at n=4680",
            rk_4680.rk_rmse_x1e4, rk_4680.rv_rmse_x1e4
        ),
    )?;

    let vecm_2500 = &vecm_rows[vecm_rows.len() - 1];
    check_stat(
        vecm_2500.gg_rmse < 0.04 && vecm_2500.is_mid_rmse < 0.04 && vecm_2500.mis_rmse < 0.04,
        format!(
            "VECM T=2500 RMSE too large: GG={:.4}, IS_mid={:.4}, MIS={:.4}",
            vecm_2500.gg_rmse, vecm_2500.is_mid_rmse, vecm_2500.mis_rmse
        ),
    )?;
    check_stat(
        vecm_2500.gg_rmse < 0.5 * vecm_rows[0].gg_rmse,
        format!(
            "VECM RMSE did not shrink by >2x from T=250 ({:.4}) to T=2500 ({:.4})",
            vecm_rows[0].gg_rmse, vecm_2500.gg_rmse
        ),
    )?;

    // Check DiD ATT significance for CS, AR, and PIN.
    for idx in [1usize, 2, 3, 5] {
        let row = &policy.did_rows[idx];
        check_stat(
            row.did.att > 0.0 && row.did.p_value < 0.01,
            format!(
                "Policy DiD {} expected positive significant ATT, got att={:.4}, p={:.4}",
                row.label, row.did.att, row.did.p_value
            ),
        )?;
    }

    // Print concise runtime summary with elapsed time.
    let elapsed_s = t_start.elapsed().as_secs_f64();
    println!("================================================================================");
    println!(
        "Sanity checks: ALL PASSED | Elapsed: {:.2} s | Seeded deterministic run",
        elapsed_s
    );
    println!("Summary highlights:");
    println!(
        "  - PIN MLE (T=500): bias={:+.5}, RMSE={:.5}, 95% cov={:.1}%, size={:.1}%, power={:.1}%",
        pin_500.bias,
        pin_500.rmse,
        pin_500.cov_95 * 100.0,
        pin_500.size_5 * 100.0,
        pin_500.power_5 * 100.0
    );
    println!(
        "  - BNS BV (n=780):  95% cov (lin/log)={:.1}%/{:.1}%, size={:.1}%, power(120 bps)={:.1}%/{:.1}%",
        bv_780.cov_lin_95 * 100.0,
        bv_780.cov_log_95 * 100.0,
        bv_780.size_ratio_5 * 100.0,
        bv_780.powers[2].0 * 100.0,
        bv_780.powers[2].1 * 100.0
    );
    println!(
        "  - Parzen RK (4680): RK RMSE={:.3} vs RV RMSE={:.2} (x1e4), mean H*={:.2}",
        rk_4680.rk_rmse_x1e4, rk_4680.rv_rmse_x1e4, rk_4680.mean_h_star
    );
    println!(
        "  - VECM (T=2500):   GG RMSE={:.4}, IS_mid RMSE={:.4}, MIS RMSE={:.4}",
        vecm_2500.gg_rmse, vecm_2500.is_mid_rmse, vecm_2500.mis_rmse
    );
    println!(
        "  - Policy DiD ATT:  CS={:+.2} bps (p={:.2e}), AR2={:+.2} bps (p={:.2e}), PIN={:+.2} pp (p={:.2e})",
        policy.did_rows[1].did.att,
        policy.did_rows[1].did.p_value,
        policy.did_rows[2].did.att,
        policy.did_rows[2].did.p_value,
        policy.did_rows[5].did.att,
        policy.did_rows[5].did.p_value
    );
    println!(
        "  - Real Binance:    {}",
        if real_binance.is_some() {
            "included (Table 5)"
        } else {
            "skipped (CSVs absent)"
        }
    );
    println!("================================================================================");
    Ok(())
}
