//! Comprehensive Stage 6 integration and property test suite for `microstruct-core` (32 tests).
//!
//! Covers:
//! - Exact closed-form analytical solutions (checked to <= 1e-10).
//! - Finite-difference verification of analytical gradients, Jacobians, and Hessians.
//! - Monte Carlo unbiasedness and 95% confidence-interval coverage on synthetic DGPs.
//! - Numerical invariance (price/volume scaling, row/column permutation, 1-thread vs N-thread).
//! - Edge cases and robustness (collinear/rank-deficient matrices, NaN/Inf, tiny N, boundaries).

use std::f64::consts::{LN_2, PI, SQRT_2};
use std::io::Cursor;

use microstruct_core::discovery::{
    estimate_price_discovery, estimate_price_discovery_with_threads, estimate_vecm,
    select_vecm_lags, DofCorrection, LagSelection, PriceDiscoveryConfig,
};
use microstruct_core::error::{MicrostructError, Result};
use microstruct_core::io::{
    format_json_f64, parse_csv_line, read_buy_sell_csv_reader, read_daily_panel_csv_reader,
    read_flexible_csv_reader, read_multi_venue_csv_reader, read_ohlcv_csv_reader, BuySellDay,
    DailyOhlcvRow, OhlcvBar,
};
use microstruct_core::linalg::{bfgs_minimize, dot, BfgsConfig, Matrix};
use microstruct_core::liquidity::{
    estimate_abdi_ranaldo, estimate_amihud, estimate_corwin_schultz, estimate_panel_liquidity,
    estimate_roll, AmihudConfig, AmihudReturnMode, CorwinSchultzConfig, OvernightAdjustment,
    PanelLiquidityConfig, RollConfig, RollCovMode, RollReturnMode,
};
use microstruct_core::pin::{
    estimate_pin, estimate_pin_panel, pin_log_likelihood, pin_log_likelihood_and_grad,
    pin_observed_hessian, yan_zhang_initial_grid, PinConfig, PinInitStrategy, PinModelVariant,
    PinParams,
};
use microstruct_core::rng::Rng;
use microstruct_core::special::{
    chi2_cdf, erf, erfc, f_cdf, ln_gamma, log_sum_exp, log_sum_exp3, neumaier_sum, norm_cdf,
    norm_inv_cdf, norm_pdf, regularized_gamma_p, regularized_gamma_q, regularized_incomplete_beta,
    stirling_minus_ln_gamma_p1, student_t_cdf, sum_unrolled4_compensated, welford_mean_var,
    StudentTCdfCache,
};
use microstruct_core::volatility::{
    estimate_bipower_variation, estimate_realized_kernel, estimate_realized_kernel_from_log_prices,
    estimate_realized_kernel_with_threads, kernel_weight, realized_autocovariance,
    realized_variance, BandwidthMode, BipowerConfig, KernelType, RealizedKernelConfig,
};
use microstruct_core::vpin::{
    estimate_vpin, estimate_vpin_from_signed_volume, estimate_vpin_with_threads, BvcDistribution,
    BvcMode, BvcPriceChangeMode, VpinConfig,
};

fn poisson_pmf_ln(k: f64, lambda: f64) -> Result<f64> {
    Ok(k * lambda.ln() - lambda - ln_gamma(k + 1.0)?)
}

// ============================================================================
// Category A: Exact closed-form analytical solutions (<= 1e-10)
// ============================================================================

#[test]
fn analytical_pin_closed_form_likelihood_and_responsibilities() -> Result<()> {
    let params = PinParams {
        alpha: 0.35,
        delta: 0.40,
        mu: 12.0,
        eps_b: 20.0,
        eps_s: 15.0,
    };
    let days = vec![
        BuySellDay {
            buys: 22.0,
            sells: 14.0,
        },
        BuySellDay {
            buys: 19.0,
            sells: 29.0,
        },
        BuySellDay {
            buys: 33.0,
            sells: 16.0,
        },
    ];

    let eval = pin_log_likelihood_and_grad(&days, &params)?;
    let ll_only = pin_log_likelihood(&days, &params)?;
    assert!((eval.log_likelihood - ll_only).abs() < 1e-14);

    // Independent exact mixture likelihood calculation from Poisson PMFs.
    let mut exact_ll = 0.0;
    let mut exact_kernel_ll = 0.0;
    for (t, d) in days.iter().enumerate() {
        let p0 = (1.0 - params.alpha)
            * (poisson_pmf_ln(d.buys, params.eps_b)? + poisson_pmf_ln(d.sells, params.eps_s)?)
                .exp();
        let p1 = params.alpha
            * params.delta
            * (poisson_pmf_ln(d.buys, params.eps_b)?
                + poisson_pmf_ln(d.sells, params.eps_s + params.mu)?)
            .exp();
        let p2 = params.alpha
            * (1.0 - params.delta)
            * (poisson_pmf_ln(d.buys, params.eps_b + params.mu)?
                + poisson_pmf_ln(d.sells, params.eps_s)?)
            .exp();
        let mix = p0 + p1 + p2;
        exact_ll += mix.ln();
        exact_kernel_ll += mix.ln() + ln_gamma(d.buys + 1.0)? + ln_gamma(d.sells + 1.0)?;

        let r = eval.responsibilities[t];
        assert!((r[0] - p0 / mix).abs() < 1e-14);
        assert!((r[1] - p1 / mix).abs() < 1e-14);
        assert!((r[2] - p2 / mix).abs() < 1e-14);
        assert!((r[0] + r[1] + r[2] - 1.0).abs() < 1e-14);
    }

    assert!((eval.log_likelihood - exact_ll).abs() < 1e-12);
    assert!((eval.kernel_log_likelihood - exact_kernel_ll).abs() < 1e-12);

    // Exact PIN definition.
    let expected_pin = (0.35 * 12.0) / (0.35 * 12.0 + 20.0 + 15.0);
    assert!((params.pin() - expected_pin).abs() < 1e-15);
    Ok(())
}

#[test]
fn analytical_vpin_constant_signal_and_signed_splitting() -> Result<()> {
    // 1. Time-bar Normal BVC with known constant positive/alternating price changes.
    // 6 bars -> 5 close-to-close changes: [+1, -1, +1, -1, +1].
    // sample mean = 0.2, sample var = sum((d - 0.2)^2)/4 = (2*1.44 + 3*0.64)/4 = 1.2 => sigma = sqrt(1.2).
    let closes = [100.0, 101.0, 100.0, 101.0, 100.0, 101.0];
    let bars: Vec<OhlcvBar> = closes
        .iter()
        .enumerate()
        .map(|(i, &c)| OhlcvBar {
            timestamp: format!("t{i}"),
            open: c,
            high: c + 0.1,
            low: c - 0.1,
            close: c,
            volume: 100.0,
            taker_buy_volume: None,
        })
        .collect();

    let cfg = VpinConfig {
        bucket_volume: 100.0,
        window_buckets: 3,
        distribution: BvcDistribution::Normal,
        price_change_mode: BvcPriceChangeMode::CloseToClose,
        bvc_mode: BvcMode::TimeBar,
        sigma_override: None,
    };
    let res = estimate_vpin(&bars, &cfg)?;
    let expected_sigma = 1.2_f64.sqrt();
    assert!((res.sigma_dp - expected_sigma).abs() < 1e-13);
    assert_eq!(res.n_buckets_completed, 5);
    assert!((res.trailing_volume_discarded).abs() < 1e-14);

    let p_pos = norm_cdf(1.0 / expected_sigma)?;
    let p_neg = norm_cdf(-1.0 / expected_sigma)?;
    let oi_pos = 100.0 * (2.0 * p_pos - 1.0).abs();
    let oi_neg = 100.0 * (2.0 * p_neg - 1.0).abs();
    assert!((oi_pos - oi_neg).abs() < 1e-13);
    for obs in &res.series {
        assert!((obs.vpin - oi_pos / 100.0).abs() < 1e-13);
    }

    // 2. Exact signed volume with proportional splitting across bucket boundary (V = 100).
    // Bar 0: buy=90, sell=30 (total 120 -> 75% buy, 25% sell).
    //   Bucket 0 takes 100 => B=75, S=25, OI=50. Residual = 20 (B=15, S=5).
    // Bar 1: buy=20, sell=60 (total 80 -> 25% buy, 75% sell).
    //   Bucket 1 takes residual 20 + bar1 80 => B=15+20=35, S=5+60=65, OI=30.
    // Bar 2: buy=100, sell=0 (total 100 -> 100% buy).
    //   Bucket 2 takes 100 => B=100, S=0, OI=100.
    let signed = estimate_vpin_from_signed_volume(
        &[90.0, 20.0, 100.0],
        &[30.0, 60.0, 0.0],
        &[10.0, 10.5, 11.0],
        100.0,
        2,
    )?;
    assert_eq!(signed.n_buckets_completed, 3);
    assert!((signed.buckets[0].order_imbalance - 50.0).abs() < 1e-13);
    assert!((signed.buckets[1].order_imbalance - 30.0).abs() < 1e-13);
    assert!((signed.buckets[2].order_imbalance - 100.0).abs() < 1e-13);
    // Rolling n=2 VPINs: (50+30)/200 = 0.40, (30+100)/200 = 0.65.
    assert_eq!(signed.series.len(), 2);
    assert!((signed.series[0].vpin - 0.40).abs() < 1e-14);
    assert!((signed.series[1].vpin - 0.65).abs() < 1e-14);
    assert!((signed.series[0].cdf_expanding - 1.0).abs() < 1e-14);
    assert!((signed.series[0].cdf_full_sample - 0.5).abs() < 1e-14);
    assert!((signed.series[1].cdf_full_sample - 1.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn analytical_roll_exact_sample_biased_and_truncation() -> Result<()> {
    // 6 prices -> 5 log-returns [+s, -s, +s, -s, +s] where s = 0.02.
    let s = 0.02_f64;
    let closes = [
        100.0 * (-0.5 * s).exp(),
        100.0 * (0.5 * s).exp(),
        100.0 * (-0.5 * s).exp(),
        100.0 * (0.5 * s).exp(),
        100.0 * (-0.5 * s).exp(),
        100.0 * (0.5 * s).exp(),
    ];

    // SamplePair: n_pairs = 4, r[1..] = [-s, +s, -s, +s] (mean 0), r[..4] = [+s, -s, +s, -s] (mean 0)
    // cov = (-4 * s^2) / 3, spread = 2 * s * sqrt(4/3).
    let res_sp = estimate_roll(
        &closes,
        &RollConfig {
            cov_mode: RollCovMode::SamplePair,
            return_mode: RollReturnMode::LogReturn,
        },
    )?;
    let exp_cov_sp = -4.0 * s * s / 3.0;
    assert!((res_sp.autocovariance - exp_cov_sp).abs() < 1e-14);
    assert!((res_sp.spread - 2.0 * (-exp_cov_sp).sqrt()).abs() < 1e-14);

    // BiasedAutocov: t_ret = 5, mean(r) = s/5.
    // sum_{t=1}^4 (r_t - s/5)(r_{t-1} - s/5) = 4 * (-s - s/5)*(s - s/5) = 4 * (-6/5)*(4/5)*s^2 = -96/25 * s^2
    // cov = (-96 / 125) * s^2.
    let res_ba = estimate_roll(
        &closes,
        &RollConfig {
            cov_mode: RollCovMode::BiasedAutocov,
            return_mode: RollReturnMode::LogReturn,
        },
    )?;
    let exp_cov_ba = -(96.0 / 125.0) * s * s;
    assert!((res_ba.autocovariance - exp_cov_ba).abs() < 1e-14);
    assert!((res_ba.spread - 2.0 * (-exp_cov_ba).sqrt()).abs() < 1e-14);

    // PriceChange mode: P = [100, 102, 100, 102, 100, 102] -> dP = [+2, -2, +2, -2, +2]
    let d_prices = [100.0, 102.0, 100.0, 102.0, 100.0, 102.0];
    let res_dp = estimate_roll(
        &d_prices,
        &RollConfig {
            cov_mode: RollCovMode::SamplePair,
            return_mode: RollReturnMode::PriceChange,
        },
    )?;
    let exp_dp_cov = -4.0 * 4.0 / 3.0;
    assert!((res_dp.autocovariance - exp_dp_cov).abs() < 1e-13);

    // Positive autocovariance (momentum series): spread truncates to 0, Harris signed is negative.
    // closes = [100, 101, 103, 106, 110, 115, 121] -> returns strictly increasing -> cov > 0.
    let trend = [100.0, 101.0, 103.0, 106.0, 110.0, 115.0, 121.0];
    let res_mom = estimate_roll(&trend, &RollConfig::default())?;
    assert!(res_mom.is_positive_cov);
    assert_eq!(res_mom.spread, 0.0);
    assert!(res_mom.harris_signed_spread < 0.0);
    assert!((res_mom.harris_signed_spread + 2.0 * res_mom.autocovariance.sqrt()).abs() < 1e-14);
    Ok(())
}

#[test]
fn analytical_corwin_schultz_exact_identities_and_overnight() -> Result<()> {
    // Pair 1 (zero vol, exact spread): H0=L0*e^r, H1=L1*e^r, L0=L1=100, C0=100*e^(r/2) (no gap).
    // beta = 2 r^2, gamma = r^2 => alpha = (sqrt(2)+1)*(sqrt(2)-1)*r = r, S = 2*tanh(r/2), vol = 0.
    let r = 0.03_f64;
    let h = [100.0 * r.exp(), 100.0 * r.exp()];
    let l = [100.0, 100.0];
    let c = [100.0 * (0.5 * r).exp(), 100.0 * (0.5 * r).exp()];
    let cs = estimate_corwin_schultz(&h, &l, &c, &CorwinSchultzConfig::default())?;
    let expected_s = 2.0 * (0.5 * r).tanh();
    assert!((cs.daily_alpha[0] - r).abs() < 1e-14);
    assert!((cs.mean_spread - expected_s).abs() < 1e-14);
    assert!((cs.mean_volatility).abs() < 1e-14);

    // Pair 2 (positive vol, negative alpha): day 1 shifted up by e^r so H2/L2 = e^(2r), C0=H0=100*e^r.
    // With AdditiveTwoDay and L1 = 100*e^r = C0 -> no gap adjustment, H2 = 100*e^(2r), L2 = 100.
    // beta = 2*r^2, gamma = 4*r^2 => alpha = (sqrt(2)+1)*(sqrt(2)-2)*r < 0.
    // vol = (sqrt(2)+1)*(2*sqrt(2) - sqrt(2))*r / sqrt(8*ln2) = (2+sqrt(2))*r / sqrt(8*ln2).
    let h2 = [100.0 * r.exp(), 100.0 * (2.0 * r).exp()];
    let l2 = [100.0, 100.0 * r.exp()];
    let c2 = [100.0 * r.exp(), 100.0 * (1.5 * r).exp()];
    let cs2 = estimate_corwin_schultz(&h2, &l2, &c2, &CorwinSchultzConfig::default())?;
    let exp_alpha = (SQRT_2 + 1.0) * (SQRT_2 - 2.0) * r;
    let exp_vol = (2.0 + SQRT_2) * r / (8.0 * LN_2).sqrt();
    assert!((cs2.daily_alpha[0] - exp_alpha).abs() < 1e-13);
    assert_eq!(cs2.mean_spread, 0.0);
    assert!((cs2.fraction_negative - 1.0).abs() < 1e-15);
    assert!((cs2.mean_volatility - exp_vol).abs() < 1e-13);

    // Verify AdditiveTwoDay vs Multiplicative vs None on an upward overnight gap: L1 > C0.
    let hg = [102.0, 115.0];
    let lg = [100.0, 110.0];
    let cg = [101.0, 112.0];
    let cs_none = estimate_corwin_schultz(
        &hg,
        &lg,
        &cg,
        &CorwinSchultzConfig {
            overnight_adjustment: OvernightAdjustment::None,
        },
    )?;
    let cs_add = estimate_corwin_schultz(
        &hg,
        &lg,
        &cg,
        &CorwinSchultzConfig {
            overnight_adjustment: OvernightAdjustment::AdditiveTwoDay,
        },
    )?;
    let cs_mul = estimate_corwin_schultz(
        &hg,
        &lg,
        &cg,
        &CorwinSchultzConfig {
            overnight_adjustment: OvernightAdjustment::Multiplicative,
        },
    )?;
    // Additive adjusts H1* = 115 - (110 - 101) = 106, L1* = 101 -> H2=106, L2=100.
    // Multiplicative adjusts H1* = 115 * (101/110), L1* = 101 -> H2=115*(101/110), L2=100.
    let beta_g = (102.0_f64 / 100.0).ln().powi(2) + (115.0_f64 / 110.0).ln().powi(2);
    let gamma_none = (115.0_f64 / 100.0).ln().powi(2);
    let gamma_add = (106.0_f64 / 100.0).ln().powi(2);
    let gamma_mul = (115.0_f64 * (101.0 / 110.0) / 100.0).ln().powi(2);
    assert!(
        (cs_none.daily_alpha[0] - (SQRT_2 + 1.0) * (beta_g.sqrt() - gamma_none.sqrt())).abs()
            < 1e-13
    );
    assert!(
        (cs_add.daily_alpha[0] - (SQRT_2 + 1.0) * (beta_g.sqrt() - gamma_add.sqrt())).abs() < 1e-13
    );
    assert!(
        (cs_mul.daily_alpha[0] - (SQRT_2 + 1.0) * (beta_g.sqrt() - gamma_mul.sqrt())).abs() < 1e-13
    );
    Ok(())
}

#[test]
fn analytical_abdi_ranaldo_and_amihud_closed_form() -> Result<()> {
    // Abdi-Ranaldo: eta_t = 0.5*(ln H_t + ln L_t).
    // Day 0: H=e^0.2, L=1.0 -> eta0 = 0.1; C0 = e^0.2 -> c0 = 0.2.
    // Day 1: H=e^0.2, L=1.0 -> eta1 = 0.1; C1 = 1.0 -> c1 = 0.0.
    // Day 2: H=e^0.4, L=e^0.2 -> eta2 = 0.3; C2 = e^0.3.
    // v0 = 4*(c0 - eta0)*(c0 - eta1) = 4*(0.1)*(0.1) = 0.04 => s0 = 0.2.
    // v1 = 4*(c1 - eta1)*(c1 - eta2) = 4*(-0.1)*(-0.3) = 0.12 => s1 = sqrt(0.12).
    let highs = [0.2_f64.exp(), 0.2_f64.exp(), 0.4_f64.exp()];
    let lows = [1.0, 1.0, 0.2_f64.exp()];
    let closes = [0.2_f64.exp(), 1.0, 0.3_f64.exp()];
    let ar = estimate_abdi_ranaldo(&highs, &lows, &closes)?;
    assert_eq!(ar.n_pairs, 2);
    assert!((ar.daily_variance_proxies[0] - 0.04).abs() < 1e-14);
    assert!((ar.daily_variance_proxies[1] - 0.12).abs() < 1e-14);
    assert!((ar.mean_variance_proxy - 0.08).abs() < 1e-14);
    assert!((ar.spread_pooled - 0.08_f64.sqrt()).abs() < 1e-14);
    assert!((ar.spread_two_day - 0.5 * (0.2 + 0.12_f64.sqrt())).abs() < 1e-14);
    assert_eq!(ar.fraction_negative, 0.0);

    // Amihud: closes = [100, 110, 99, 99, 108.9], volumes = [1000, 1000, 0, 2000, 1000].
    // Valid days:
    // t=1: |10/100| / (110 * 1000) = 0.1 / 110_000
    // t=2: volume=0 -> skipped
    // t=3: |0/99| / (99 * 2000) = 0.0
    // t=4: |9.9/99| / (108.9 * 1000) = 0.1 / 108_900
    let am_c = [100.0, 110.0, 99.0, 99.0, 108.9];
    let am_v = [1000.0, 1000.0, 0.0, 2000.0, 1000.0];
    let am = estimate_amihud(
        &am_c,
        &am_v,
        &AmihudConfig {
            return_mode: AmihudReturnMode::SimpleReturn,
            scale: 1e6,
        },
    )?;
    let r1 = 0.1 / 110_000.0;
    let r3 = 0.0;
    let r4 = 0.1 / 108_900.0;
    let exp_raw = (r1 + r3 + r4) / 3.0;
    assert_eq!(am.n_valid_days, 3);
    assert_eq!(am.n_zero_volume_days, 1);
    assert!((am.raw_illiq - exp_raw).abs() < 1e-16);
    assert!((am.illiq - 1e6 * exp_raw).abs() < 1e-12);
    // Sorted valid scaled ratios: [0, 1e6*r1, 1e6*r4] -> median = 1e6*r1 (since 110000 > 108900).
    assert!((am.median_illiq - 1e6 * r1).abs() < 1e-12);
    Ok(())
}

#[test]
fn analytical_discovery_vecm_exact_hasbrouck_gg_and_mis_identities() -> Result<()> {
    // 3-venue cointegrated system with K = 1 lag: verify all closed-form algebraic identities
    // between (alpha, Gamma_1, Omega) and (alpha_perp, psi, IS_first, IS_last, GG, MIS).
    let t_len = 800usize;
    let mut rng = Rng::from_seed(202501);
    let mut p = [4.6_f64; 3];
    let mut data = Vec::with_capacity(t_len * 3);
    for _ in 0..t_len {
        let e0 = 0.0020 * rng.standard_normal();
        let e1 = 0.5 * e0 + 0.0008 * rng.standard_normal();
        let e2 = 0.2 * e0 + 0.0010 * rng.standard_normal();
        let s12 = p[0] - p[1];
        let s13 = p[0] - p[2];
        p[0] += -0.05 * s12 + e0;
        p[1] += 0.50 * s12 + e1;
        p[2] += 0.60 * s13 + e2;
        data.extend_from_slice(&p);
    }
    let mat = Matrix::from_row_major(t_len, 3, data)?;
    let cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Fixed(1),
        include_intercept: true,
        dof_correction: DofCorrection::FiniteSample,
        ..PriceDiscoveryConfig::default()
    };
    let res = estimate_price_discovery(&mat, None, &cfg)?;

    // 1. alpha^T * alpha_perp = 0 and ||alpha_perp||_2 = 1.
    let at_ap = res.vecm.alpha.transpose().matvec(&res.alpha_perp)?;
    for v in &at_ap {
        assert!(v.abs() < 1e-12, "alpha^T alpha_perp != 0: {v}");
    }
    assert!((dot(&res.alpha_perp, &res.alpha_perp)? - 1.0).abs() < 1e-13);

    // 2. psi = alpha_perp / (alpha_perp^T * (I - Gamma_1) * 1).
    let mut gamma_ones = vec![1.0; 3];
    for gk in &res.vecm.gamma_lags {
        for (i, slot) in gamma_ones.iter_mut().enumerate() {
            let mut rs = 0.0;
            for j in 0..3 {
                rs += gk.get(i, j)?;
            }
            *slot -= rs;
        }
    }
    let denom = dot(&res.alpha_perp, &gamma_ones)?;
    for i in 0..3 {
        assert!((res.psi[i] - res.alpha_perp[i] / denom).abs() < 1e-13);
    }

    // 3. Permanent variance = psi^T * Omega * psi.
    let omega_psi = res.vecm.omega.matvec(&res.psi)?;
    let pv = dot(&res.psi, &omega_psi)?;
    assert!((res.permanent_variance - pv).abs() < 1e-14);

    // 4. Closed-form first/last position Hasbrouck shares & sum-to-1 invariants.
    let omega_inv = res.vecm.omega.invert()?;
    let psi_sum: f64 = res.psi.iter().sum();
    let mut gg_sum = 0.0;
    let mut mis_sum = 0.0;
    let mut mean_is_sum = 0.0;
    for (i, sh) in res.shares.iter().enumerate() {
        let exp_first = omega_psi[i].powi(2) / (res.vecm.omega.get(i, i)? * pv);
        let exp_last = res.psi[i].powi(2) / (omega_inv.get(i, i)? * pv);
        let exp_gg = res.psi[i] / psi_sum;
        assert!((sh.hasbrouck_first_pos - exp_first).abs() < 1e-13);
        assert!((sh.hasbrouck_last_pos - exp_last).abs() < 1e-13);
        assert!((sh.gonzalo_granger - exp_gg).abs() < 1e-13);
        assert!(sh.hasbrouck_lower <= sh.hasbrouck_mid + 1e-14);
        assert!(sh.hasbrouck_mid <= sh.hasbrouck_upper + 1e-14);
        assert!((sh.hasbrouck_mid - 0.5 * (sh.hasbrouck_lower + sh.hasbrouck_upper)).abs() < 1e-14);
        gg_sum += sh.gonzalo_granger;
        mis_sum += sh.modified_is;
        mean_is_sum += sh.hasbrouck_mean;
    }
    assert!((gg_sum - 1.0).abs() < 1e-13);
    assert!((mis_sum - 1.0).abs() < 1e-13);
    assert!((mean_is_sum - 1.0).abs() < 1e-13);
    Ok(())
}

#[test]
fn analytical_realized_kernel_and_bipower_closed_form() -> Result<()> {
    // 5 exact returns: [1.0, -2.0, 3.0, -1.0, 2.0].
    let r = [1.0, -2.0, 3.0, -1.0, 2.0];
    let rv = realized_variance(&r)?;
    // 1 + 4 + 9 + 1 + 4 = 19.
    assert!((rv - 19.0).abs() < 1e-14);

    // gamma_1 = (-2)*1 + 3*(-2) + (-1)*3 + 2*(-1) = -2 - 6 - 3 - 2 = -13.
    // gamma_2 = 3*1 + (-1)*(-2) + 2*3 = 3 + 2 + 6 = 11.
    // gamma_3 = (-1)*1 + 2*(-2) = -5.
    // gamma_4 = 2*1 = 2.
    assert!((realized_autocovariance(&r, 1)? - (-13.0)).abs() < 1e-14);
    assert!((realized_autocovariance(&r, 2)? - 11.0).abs() < 1e-14);
    assert!((realized_autocovariance(&r, 3)? - (-5.0)).abs() < 1e-14);
    assert!((realized_autocovariance(&r, 4)? - 2.0).abs() < 1e-14);
    assert_eq!(realized_autocovariance(&r, 5)?, 0.0);

    // Verify all 4 kernels at H = 2.0 (denom = H + 1 = 3.0) against direct sum.
    let gammas = [19.0, -13.0, 11.0];
    for kernel in [
        KernelType::Parzen,
        KernelType::Bartlett,
        KernelType::Cubic,
        KernelType::TukeyHanning2,
    ] {
        let rk = estimate_realized_kernel(
            &r,
            &RealizedKernelConfig {
                kernel,
                bandwidth_mode: BandwidthMode::Fixed(2.0),
                jitter_endpoints: 0,
            },
        )?;
        let expected = gammas[0]
            + 2.0 * kernel_weight(kernel, 1.0 / 3.0) * gammas[1]
            + 2.0 * kernel_weight(kernel, 2.0 / 3.0) * gammas[2];
        assert!((rk.realized_kernel - expected).abs() < 1e-13);
        assert_eq!(rk.max_lag_used, 2);
    }

    // Exact Bipower Variation & Staggered BV (no finite-sample adjustment):
    // |r| = [1, 2, 3, 1, 2]
    // sum |r_j||r_{j-1}| = 1*2 + 2*3 + 3*1 + 1*2 = 2 + 6 + 3 + 2 = 13 => BV = (pi/2)*13
    // sum |r_j||r_{j-2}| = 1*3 + 2*1 + 3*2 = 3 + 2 + 6 = 11 => BV_stag = (pi/2)*11
    let bp = estimate_bipower_variation(
        &r,
        &BipowerConfig {
            finite_sample_adj: false,
            include_staggered: true,
        },
    )?;
    assert!((bp.bipower_variation - (PI / 2.0) * 13.0).abs() < 1e-13);
    assert!((bp.staggered_bipower_variation.unwrap_or(0.0) - (PI / 2.0) * 11.0).abs() < 1e-13);

    // Finite-sample adjusted BV = (5/4)*(pi/2)*13, TPQ > 0.
    let bp_adj = estimate_bipower_variation(&r, &BipowerConfig::default())?;
    assert!((bp_adj.bipower_variation - (5.0 / 4.0) * (PI / 2.0) * 13.0).abs() < 1e-13);
    assert!(bp_adj.tri_power_quarticity > 0.0);
    Ok(())
}

#[test]
fn analytical_special_functions_and_linalg_identities() -> Result<()> {
    // Special functions
    assert!((erf(0.0)?).abs() < 1e-15);
    assert!((erfc(0.0)? - 1.0).abs() < 1e-15);
    assert!((norm_pdf(0.0)? - 1.0 / (2.0 * PI).sqrt()).abs() < 1e-14);
    assert!((norm_cdf(0.0)? - 0.5).abs() < 1e-15);
    for &p in &[1e-5, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-5] {
        let z = norm_inv_cdf(p)?;
        assert!((norm_cdf(z)? - p).abs() < 1e-13);
    }
    // Cauchy (df=1) and t(df=2) exact CDFs
    assert!((student_t_cdf(1.0, 1.0)? - 0.75).abs() < 1e-14);
    assert!((student_t_cdf(2.0, 2.0)? - 0.5 * (1.0 + 2.0 / 6.0_f64.sqrt())).abs() < 1e-13);
    // Incomplete beta symmetry: I_x(a, b) + I_{1-x}(b, a) = 1
    assert!(
        (regularized_incomplete_beta(0.3, 2.5, 4.0)? + regularized_incomplete_beta(0.7, 4.0, 2.5)?
            - 1.0)
            .abs()
            < 1e-13
    );
    // Incomplete gamma complement: P(a, x) + Q(a, x) = 1
    assert!((regularized_gamma_p(3.5, 2.2)? + regularized_gamma_q(3.5, 2.2)? - 1.0).abs() < 1e-14);
    assert!((chi2_cdf(4.0, 2.0)? - (1.0 - (-2.0_f64).exp())).abs() < 1e-14);
    assert!((f_cdf(1.0, 5.0, 5.0)? - 0.5).abs() < 1e-14);
    assert!((log_sum_exp(&[500.0, 500.0]) - (500.0 + LN_2)).abs() < 1e-12);
    assert!((log_sum_exp3(500.0, 500.0, 500.0) - (500.0 + 3.0_f64.ln())).abs() < 1e-12);
    assert!((neumaier_sum(&[1.0, 1e16, -1e16, 2.0]) - 3.0).abs() < 1e-14);
    let mut blk_cancel = Vec::with_capacity(256 * 3);
    blk_cancel.extend(std::iter::repeat_n(1e16, 256));
    blk_cancel.extend(std::iter::repeat_n(1.0, 256));
    blk_cancel.extend(std::iter::repeat_n(-1e16, 256));
    assert!((sum_unrolled4_compensated(&blk_cancel) - 256.0).abs() < 1e-12);
    let (m, v) = welford_mean_var(&[1e9 + 1.0, 1e9 + 3.0], 1)?;
    assert!((m - (1e9 + 2.0)).abs() < 1e-10);
    assert!((v - 2.0).abs() < 1e-12);

    // Linalg: SPD A * A^{-1} = I, L * L^T = A, Q * R = A, A * V = V * diag(lambda)
    let a = Matrix::from_row_major(3, 3, vec![5.0, 1.0, 0.5, 1.0, 4.0, -0.5, 0.5, -0.5, 3.0])?;
    let chol = a.cholesky_lower()?;
    let recon = chol.matmul(&chol.transpose())?;
    for (x, y) in a.as_slice().iter().zip(recon.as_slice().iter()) {
        assert!((x - y).abs() < 1e-14);
    }
    let inv = a.invert()?;
    let prod = a.matmul(&inv)?;
    let eye = Matrix::identity(3);
    for (x, y) in prod.as_slice().iter().zip(eye.as_slice().iter()) {
        assert!((x - y).abs() < 1e-13);
    }
    let eig = a.jacobi_symmetric_eigen(200, 1e-14)?;
    let av = a.matmul(&eig.eigenvectors)?;
    for r in 0..3 {
        for c in 0..3 {
            let rhs = eig.eigenvectors.get(r, c)? * eig.eigenvalues[c];
            assert!((av.get(r, c)? - rhs).abs() < 1e-12);
        }
    }
    let b_vec = [1.0, 2.0, 3.0];
    let x_vec = a.solve_vec(&b_vec)?;
    let ax = a.matvec(&x_vec)?;
    for (u, v) in ax.iter().zip(b_vec.iter()) {
        assert!((u - v).abs() < 1e-13);
    }
    // Check standalone bfgs_minimize on quadratic f(x) = (x0-2)^2 + 3*(x1+1)^2
    let q_res = bfgs_minimize(&[0.0, 0.0], &BfgsConfig::default(), |x| {
        let f = (x[0] - 2.0).powi(2) + 3.0 * (x[1] + 1.0).powi(2);
        Ok((f, vec![2.0 * (x[0] - 2.0), 6.0 * (x[1] + 1.0)]))
    })?;
    assert!(q_res.converged);
    assert!((q_res.x[0] - 2.0).abs() < 1e-10);
    assert!((q_res.x[1] + 1.0).abs() < 1e-10);
    Ok(())
}

// ============================================================================
// Category B: Finite-difference verification of EVERY analytical derivative
// ============================================================================

fn simulate_pin(params: &PinParams, n_days: usize, seed: u64) -> Result<Vec<BuySellDay>> {
    let mut rng = Rng::from_seed(seed);
    let mut out = Vec::with_capacity(n_days);
    for _ in 0..n_days {
        let u = rng.next_f64();
        let (lb, ls) = if u < 1.0 - params.alpha {
            (params.eps_b, params.eps_s)
        } else if u < 1.0 - params.alpha + params.alpha * params.delta {
            (params.eps_b, params.eps_s + params.mu)
        } else {
            (params.eps_b + params.mu, params.eps_s)
        };
        out.push(BuySellDay {
            buys: rng.poisson(lb)? as f64,
            sells: rng.poisson(ls)? as f64,
        });
    }
    Ok(out)
}

#[test]
fn fd_pin_gradient_and_hessian_multiple_regimes() -> Result<()> {
    let regimes = [
        PinParams {
            alpha: 0.25,
            delta: 0.60,
            mu: 30.0,
            eps_b: 50.0,
            eps_s: 65.0,
        },
        PinParams {
            alpha: 0.70,
            delta: 0.20,
            mu: 120.0,
            eps_b: 180.0,
            eps_s: 140.0,
        },
    ];

    for (idx, p) in regimes.iter().enumerate() {
        let days = simulate_pin(p, 120, 900 + idx as u64)?;
        let eval = pin_log_likelihood_and_grad(&days, p)?;
        let hess = pin_observed_hessian(&days, p)?;
        let base = [p.alpha, p.delta, p.mu, p.eps_b, p.eps_s];
        let to_p = |v: [f64; 5]| PinParams {
            alpha: v[0],
            delta: v[1],
            mu: v[2],
            eps_b: v[3],
            eps_s: v[4],
        };

        for i in 0..5 {
            let h = 1e-5 * base[i].abs().max(1.0);
            let mut plus = base;
            let mut minus = base;
            plus[i] += h;
            minus[i] -= h;
            let ep = pin_log_likelihood_and_grad(&days, &to_p(plus))?;
            let em = pin_log_likelihood_and_grad(&days, &to_p(minus))?;

            let fd_g = (ep.log_likelihood - em.log_likelihood) / (2.0 * h);
            let scale = eval.grad_theta[i].abs().max(1.0);
            assert!(
                (eval.grad_theta[i] - fd_g).abs() < 1e-6 * scale,
                "regime {idx} grad[{i}]: analytic={}, fd={fd_g}",
                eval.grad_theta[i]
            );

            // Second-order FD on diagonal of Hessian (h2 ~ eps^(1/4) avoids h^2 cancellation)
            // & mixed FD on analytical gradient.
            let h2 = 2e-4 * base[i].abs().max(1.0);
            let mut plus2 = base;
            let mut minus2 = base;
            plus2[i] += h2;
            minus2[i] -= h2;
            let ep2 = pin_log_likelihood_and_grad(&days, &to_p(plus2))?;
            let em2 = pin_log_likelihood_and_grad(&days, &to_p(minus2))?;
            let fd_h_diag = (ep2.kernel_log_likelihood - 2.0 * eval.kernel_log_likelihood
                + em2.kernel_log_likelihood)
                / (h2 * h2);
            let h_ii = hess.get(i, i)?;
            assert!(
                (h_ii - fd_h_diag).abs() < 1e-4 * h_ii.abs().max(1.0),
                "regime {idx} diag H[{i},{i}]: analytic={h_ii}, fd2={fd_h_diag}"
            );

            for j in 0..5 {
                let fd_hij = (ep.grad_theta[j] - em.grad_theta[j]) / (2.0 * h);
                let h_ij = hess.get(i, j)?;
                assert!(
                    (h_ij - fd_hij).abs() < 1e-5 * h_ij.abs().max(1.0),
                    "regime {idx} H[{i},{j}]: analytic={h_ij}, fd={fd_hij}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fd_pin_delta_method_jacobian_and_se_asymmetric() -> Result<()> {
    let p_true = PinParams {
        alpha: 0.40,
        delta: 0.35,
        mu: 80.0,
        eps_b: 120.0,
        eps_s: 110.0,
    };
    let days = simulate_pin(&p_true, 250, 4242)?;
    let res = estimate_pin(&days, &PinConfig::default())?;
    assert!(!res.at_boundary);
    let hess = res
        .hessian_theta
        .as_ref()
        .ok_or(MicrostructError::DegenerateData {
            context: "test",
            detail: "missing hessian".to_string(),
        })?;
    let se_pin = res.se_pin.ok_or(MicrostructError::DegenerateData {
        context: "test",
        detail: "missing se_pin".to_string(),
    })?;
    let se_params = res.se_params.ok_or(MicrostructError::DegenerateData {
        context: "test",
        detail: "missing se_params".to_string(),
    })?;

    // At interior MLE, analytical score must be near zero!
    let eval_hat = pin_log_likelihood_and_grad(&days, &res.params)?;
    for (i, &g) in eval_hat.grad_theta.iter().enumerate() {
        assert!(g.abs() < 1e-5, "non-zero score at MLE[{i}]: {g}");
    }

    // Verify se_pin and se_params against finite-difference Jacobian of PIN(theta) and (-H)^{-1}.
    let base = [
        res.params.alpha,
        res.params.delta,
        res.params.mu,
        res.params.eps_b,
        res.params.eps_s,
    ];
    let to_p = |v: [f64; 5]| PinParams {
        alpha: v[0],
        delta: v[1],
        mu: v[2],
        eps_b: v[3],
        eps_s: v[4],
    };
    let mut fd_jac = [0.0; 5];
    for i in 0..5 {
        let h = 1e-6 * base[i].abs().max(1.0);
        let mut plus = base;
        let mut minus = base;
        plus[i] += h;
        minus[i] -= h;
        fd_jac[i] = (to_p(plus).pin() - to_p(minus).pin()) / (2.0 * h);
    }

    let info_data: Vec<f64> = hess.as_slice().iter().map(|&v| -v).collect();
    let info = Matrix::from_row_major(5, 5, info_data)?;
    let cov = info.invert()?;
    for (i, &se_p) in se_params.iter().enumerate() {
        assert!((se_p - cov.get(i, i)?.sqrt()).abs() < 1e-12);
    }
    let cov_g = cov.matvec(&fd_jac)?;
    let fd_se_pin = dot(&fd_jac, &cov_g)?.sqrt();
    assert!((se_pin - fd_se_pin).abs() < 1e-10);
    Ok(())
}

#[test]
fn fd_pin_symmetric_model_jacobian_and_se() -> Result<()> {
    let p_true = PinParams {
        alpha: 0.35,
        delta: 0.50,
        mu: 70.0,
        eps_b: 100.0,
        eps_s: 100.0,
    };
    let days = simulate_pin(&p_true, 250, 7171)?;
    let cfg = PinConfig {
        variant: PinModelVariant::SymmetricUninformed,
        ..PinConfig::default()
    };
    let res = estimate_pin(&days, &cfg)?;
    assert!(!res.at_boundary);
    assert!((res.params.eps_b - res.params.eps_s).abs() < 1e-15);

    let se_pin = res.se_pin.ok_or(MicrostructError::DegenerateData {
        context: "test",
        detail: "missing symmetric se_pin".to_string(),
    })?;
    let hess5 = res
        .hessian_theta
        .as_ref()
        .ok_or(MicrostructError::DegenerateData {
            context: "test",
            detail: "missing symmetric hessian".to_string(),
        })?;

    // Check constrained KKT condition: d/d_alpha=0, d/d_delta=0, d/d_mu=0, d/d_eps_b + d/d_eps_s=0.
    let eval_hat = pin_log_likelihood_and_grad(&days, &res.params)?;
    assert!(eval_hat.grad_theta[0].abs() < 1e-5);
    assert!(eval_hat.grad_theta[1].abs() < 1e-5);
    assert!(eval_hat.grad_theta[2].abs() < 1e-5);
    assert!((eval_hat.grad_theta[3] + eval_hat.grad_theta[4]).abs() < 1e-5);

    // Finite-difference 4-param PIN gradient.
    let theta4 = [
        res.params.alpha,
        res.params.delta,
        res.params.mu,
        res.params.eps_b,
    ];
    let to_p4 = |v: [f64; 4]| PinParams {
        alpha: v[0],
        delta: v[1],
        mu: v[2],
        eps_b: v[3],
        eps_s: v[3],
    };
    let mut fd_g4 = [0.0; 4];
    for i in 0..4 {
        let h = 1e-6 * theta4[i].abs().max(1.0);
        let mut plus = theta4;
        let mut minus = theta4;
        plus[i] += h;
        minus[i] -= h;
        fd_g4[i] = (to_p4(plus).pin() - to_p4(minus).pin()) / (2.0 * h);
    }
    let mut j_mat = Matrix::zeros(5, 4);
    j_mat.set(0, 0, 1.0)?;
    j_mat.set(1, 1, 1.0)?;
    j_mat.set(2, 2, 1.0)?;
    j_mat.set(3, 3, 1.0)?;
    j_mat.set(4, 3, 1.0)?;
    let h4 = j_mat.transpose().matmul(hess5)?.matmul(&j_mat)?;
    let info4 = Matrix::from_row_major(4, 4, h4.as_slice().iter().map(|&x| -x).collect())?;
    let cov4 = info4.invert()?;
    let cov_g = cov4.matvec(&fd_g4)?;
    let fd_se_pin = dot(&fd_g4, &cov_g)?.sqrt();
    assert!((se_pin - fd_se_pin).abs() < 1e-10);
    Ok(())
}

#[test]
fn fd_pin_high_count_regime_gradient_and_hessian() -> Result<()> {
    let p_high = PinParams {
        alpha: 0.30,
        delta: 0.45,
        mu: 3_000.0,
        eps_b: 10_000.0,
        eps_s: 9_500.0,
    };
    let days = simulate_pin(&p_high, 100, 8888)?;
    let eval = pin_log_likelihood_and_grad(&days, &p_high)?;
    let hess = pin_observed_hessian(&days, &p_high)?;
    assert!(eval.log_likelihood.is_finite());

    let base = [
        p_high.alpha,
        p_high.delta,
        p_high.mu,
        p_high.eps_b,
        p_high.eps_s,
    ];
    let to_p = |v: [f64; 5]| PinParams {
        alpha: v[0],
        delta: v[1],
        mu: v[2],
        eps_b: v[3],
        eps_s: v[4],
    };

    for i in 0..5 {
        let h = 1e-5 * base[i].abs().max(1.0);
        let mut plus = base;
        let mut minus = base;
        plus[i] += h;
        minus[i] -= h;
        let ep = pin_log_likelihood_and_grad(&days, &to_p(plus))?;
        let em = pin_log_likelihood_and_grad(&days, &to_p(minus))?;
        let fd_g = (ep.kernel_log_likelihood - em.kernel_log_likelihood) / (2.0 * h);
        let scale = eval.grad_theta[i].abs().max(1.0);
        assert!(
            (eval.grad_theta[i] - fd_g).abs() < 1e-5 * scale,
            "high-count grad[{i}]: analytic={}, fd={fd_g}",
            eval.grad_theta[i]
        );
        for j in 0..5 {
            let fd_h = (ep.grad_theta[j] - em.grad_theta[j]) / (2.0 * h);
            let hij = hess.get(i, j)?;
            assert!(
                (hij - fd_h).abs() < 1e-4 * hij.abs().max(1.0),
                "high-count H[{i},{j}]: analytic={hij}, fd={fd_h}"
            );
        }
    }
    Ok(())
}

// ============================================================================
// Category C: Monte Carlo unbiasedness & confidence-interval coverage
// ============================================================================

#[test]
fn mc_pin_mle_unbiasedness_and_95pct_ci_coverage() -> Result<()> {
    let true_p = PinParams {
        alpha: 0.35,
        delta: 0.45,
        mu: 60.0,
        eps_b: 100.0,
        eps_s: 90.0,
    };
    let true_pin = true_p.pin();
    let n_reps = 40usize;
    let n_days = 350usize;
    let cfg = PinConfig {
        num_threads: 1,
        ..PinConfig::default()
    };

    let mut pins = Vec::with_capacity(n_reps);
    let mut covered = 0usize;
    let mut valid_ci = 0usize;

    for rep in 0..n_reps {
        let days = simulate_pin(&true_p, n_days, 10_000 + rep as u64)?;
        let res = estimate_pin(&days, &cfg)?;
        pins.push(res.pin);
        if let Some(se) = res.se_pin {
            valid_ci += 1;
            if (res.pin - true_pin).abs() <= 1.959_963_984_540_054 * se {
                covered += 1;
            }
        }
    }

    let (mean_pin, var_pin) = welford_mean_var(&pins, 1)?;
    let mc_se = (var_pin / (n_reps as f64)).sqrt();
    assert!(
        (mean_pin - true_pin).abs() < 0.01 && (mean_pin - true_pin).abs() < 4.0 * mc_se,
        "PIN MC bias: mean={mean_pin}, true={true_pin}, mc_se={mc_se}"
    );
    assert!(valid_ci >= 38);
    let cov_rate = (covered as f64) / (valid_ci as f64);
    assert!(
        (0.80..=1.0).contains(&cov_rate),
        "95% CI coverage out of range: {cov_rate:.3} ({covered}/{valid_ci})"
    );
    Ok(())
}

#[test]
fn mc_liquidity_spread_estimators_unbiasedness() -> Result<()> {
    // Simulate daily OHLC from 24 intraday bid-ask bounce steps with true spread s = 0.016.
    let true_s = 0.016_f64;
    let n_days = 500usize;
    let n_reps = 15usize;
    let mut roll_est = Vec::with_capacity(n_reps);
    let mut cs_est = Vec::with_capacity(n_reps);
    let mut ar_est = Vec::with_capacity(n_reps);

    for rep in 0..n_reps {
        let mut rng = Rng::from_seed(50_000 + rep as u64);
        let mut mid = 100.0_f64.ln();
        let mut highs = Vec::with_capacity(n_days);
        let mut lows = Vec::with_capacity(n_days);
        let mut closes = Vec::with_capacity(n_days);
        let step_sd = 0.012 / 24.0_f64.sqrt();
        for _ in 0..n_days {
            let mut hi = f64::NEG_INFINITY;
            let mut lo = f64::INFINITY;
            for _ in 0..24 {
                mid += step_sd * rng.standard_normal();
                let q = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
                let p = (mid + 0.5 * true_s * q).exp();
                hi = hi.max(p);
                lo = lo.min(p);
            }
            let q_c = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
            let c = (mid + 0.5 * true_s * q_c).exp();
            highs.push(hi.max(c));
            lows.push(lo.min(c));
            closes.push(c);
        }
        roll_est.push(estimate_roll(&closes, &RollConfig::default())?.spread);
        cs_est.push(
            estimate_corwin_schultz(&highs, &lows, &closes, &CorwinSchultzConfig::default())?
                .mean_spread,
        );
        ar_est.push(estimate_abdi_ranaldo(&highs, &lows, &closes)?.spread_pooled);
    }

    let (m_roll, _) = welford_mean_var(&roll_est, 1)?;
    let (m_cs, _) = welford_mean_var(&cs_est, 1)?;
    let (m_ar, _) = welford_mean_var(&ar_est, 1)?;
    assert!((m_roll - true_s).abs() < 0.003, "Roll mean={m_roll}");
    assert!((m_cs - true_s).abs() < 0.003, "CS mean={m_cs}");
    assert!((m_ar - true_s).abs() < 0.004, "AR mean={m_ar}");
    Ok(())
}

#[test]
fn mc_parzen_rk_unbiasedness_under_noise() -> Result<()> {
    let n_reps = 30usize;
    let n_bars = 2_000usize;
    let true_iv = 0.0004_f64;
    let step_sd = (true_iv / (n_bars as f64)).sqrt();
    let noise_sd = 0.0003_f64;

    let mut rvs = Vec::with_capacity(n_reps);
    let mut rks = Vec::with_capacity(n_reps);

    for rep in 0..n_reps {
        let mut rng = Rng::from_seed(70_000 + rep as u64);
        let mut p_eff = 0.0;
        let mut lp = Vec::with_capacity(n_bars + 1);
        lp.push(noise_sd * rng.standard_normal());
        for _ in 0..n_bars {
            p_eff += step_sd * rng.standard_normal();
            lp.push(p_eff + noise_sd * rng.standard_normal());
        }
        let res = estimate_realized_kernel_from_log_prices(&lp, &RealizedKernelConfig::default())?;
        assert!(res.realized_kernel >= 0.0);
        rvs.push(res.realized_variance);
        rks.push(res.realized_kernel);
    }

    let (mean_rv, _) = welford_mean_var(&rvs, 1)?;
    let (mean_rk, _) = welford_mean_var(&rks, 1)?;
    let expected_rv = true_iv + 2.0 * (n_bars as f64) * noise_sd * noise_sd;
    assert!((mean_rv - expected_rv).abs() / expected_rv < 0.08);
    assert!(
        (mean_rk - true_iv).abs() / true_iv < 0.12,
        "RK bias: mean_rk={mean_rk}, true_iv={true_iv}"
    );
    Ok(())
}

#[test]
fn mc_bipower_unbiasedness_and_jump_power() -> Result<()> {
    let n_reps = 40usize;
    let n_bars = 500usize;
    let true_iv = 0.0004_f64;
    let step_sd = (true_iv / (n_bars as f64)).sqrt();

    let mut bvs = Vec::with_capacity(n_reps);
    let mut null_rejections = 0usize;
    let mut jump_detections = 0usize;

    for rep in 0..n_reps {
        let mut rng = Rng::from_seed(90_000 + rep as u64);
        let mut r_cont = Vec::with_capacity(n_bars);
        for _ in 0..n_bars {
            r_cont.push(step_sd * rng.standard_normal());
        }
        let bp0 = estimate_bipower_variation(&r_cont, &BipowerConfig::default())?;
        bvs.push(bp0.bipower_variation);
        if bp0.p_value_ratio.unwrap_or(1.0) < 0.05 {
            null_rejections += 1;
        }

        // Inject a jump of 0.02 at midpoint.
        r_cont[n_bars / 2] += 0.02;
        let bp1 = estimate_bipower_variation(&r_cont, &BipowerConfig::default())?;
        if bp1.p_value_ratio.unwrap_or(1.0) < 0.01 {
            jump_detections += 1;
        }
    }

    let (mean_bv, _) = welford_mean_var(&bvs, 1)?;
    assert!((mean_bv - true_iv).abs() / true_iv < 0.05);
    assert!(
        (null_rejections as f64) / (n_reps as f64) <= 0.15,
        "excessive null rejections: {null_rejections}/{n_reps}"
    );
    assert!(
        jump_detections >= 38,
        "low jump power: {jump_detections}/{n_reps}"
    );
    Ok(())
}

#[test]
fn mc_hasbrouck_and_gg_true_share_recovery() -> Result<()> {
    // 2-venue VECM where venue 0 error-correction coefficient is alpha_0 = -0.1,
    // venue 1 is alpha_1 = 0.3, independent equal-variance innovations:
    // alpha_perp proportional to [0.3, 0.1] => GG = [0.75, 0.25].
    let n_reps = 12usize;
    let t_len = 1_200usize;
    let mut gg0s = Vec::with_capacity(n_reps);
    let mut is_mid0s = Vec::with_capacity(n_reps);

    for rep in 0..n_reps {
        let mut rng = Rng::from_seed(110_000 + rep as u64);
        let mut p1 = 4.6_f64;
        let mut p2 = 4.6_f64;
        let mut data = Vec::with_capacity(t_len * 2);
        for _ in 0..t_len {
            let s = p1 - p2;
            p1 += -0.10 * s + 0.001 * rng.standard_normal();
            p2 += 0.30 * s + 0.001 * rng.standard_normal();
            data.push(p1);
            data.push(p2);
        }
        let mat = Matrix::from_row_major(t_len, 2, data)?;
        let res = estimate_price_discovery(
            &mat,
            None,
            &PriceDiscoveryConfig {
                lag_selection: LagSelection::Fixed(0),
                include_intercept: false,
                ..PriceDiscoveryConfig::default()
            },
        )?;
        gg0s.push(res.shares[0].gonzalo_granger);
        is_mid0s.push(res.shares[0].hasbrouck_mid);
    }

    let (mean_gg0, _) = welford_mean_var(&gg0s, 1)?;
    let (mean_is0, _) = welford_mean_var(&is_mid0s, 1)?;
    // Theoretical GG_0 = 0.75; IS_0 = 0.3^2 / (0.3^2 + 0.1^2) = 0.90.
    assert!((mean_gg0 - 0.75).abs() < 0.03, "mean_gg0={mean_gg0}");
    assert!((mean_is0 - 0.90).abs() < 0.03, "mean_is0={mean_is0}");
    Ok(())
}

// ============================================================================
// Category D: Numerical invariance tests (scaling, permutation, threading)
// ============================================================================

#[test]
fn invariance_price_scaling_liquidity_and_volatility() -> Result<()> {
    let mut rng = Rng::from_seed(333);
    let n = 120usize;
    let mut highs = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    let mut closes = Vec::with_capacity(n);
    let mut vols = Vec::with_capacity(n);
    let mut c = 100.0_f64;
    for _ in 0..n {
        c *= (0.01 * rng.standard_normal()).exp();
        let h = c * (1.0 + 0.01 * rng.next_f64() + 0.002);
        let l = c * (1.0 - 0.01 * rng.next_f64() - 0.002);
        highs.push(h);
        lows.push(l);
        closes.push(c);
        vols.push(10_000.0 + 5_000.0 * rng.next_f64());
    }

    let scale = 17.5_f64;
    let sh: Vec<f64> = highs.iter().map(|&x| x * scale).collect();
    let sl: Vec<f64> = lows.iter().map(|&x| x * scale).collect();
    let sc: Vec<f64> = closes.iter().map(|&x| x * scale).collect();
    let sv: Vec<f64> = vols.iter().map(|&x| x / scale).collect(); // preserves DVOL

    let r1 = estimate_roll(&closes, &RollConfig::default())?;
    let r2 = estimate_roll(&sc, &RollConfig::default())?;
    assert!((r1.spread - r2.spread).abs() < 1e-12);

    let r1_dp = estimate_roll(
        &closes,
        &RollConfig {
            return_mode: RollReturnMode::PriceChange,
            ..RollConfig::default()
        },
    )?;
    let r2_dp = estimate_roll(
        &sc,
        &RollConfig {
            return_mode: RollReturnMode::PriceChange,
            ..RollConfig::default()
        },
    )?;
    assert!((r1_dp.spread * scale - r2_dp.spread).abs() < 1e-11);

    let cs1 = estimate_corwin_schultz(&highs, &lows, &closes, &CorwinSchultzConfig::default())?;
    let cs2 = estimate_corwin_schultz(&sh, &sl, &sc, &CorwinSchultzConfig::default())?;
    assert!((cs1.mean_spread - cs2.mean_spread).abs() < 1e-12);
    assert!((cs1.mean_volatility - cs2.mean_volatility).abs() < 1e-12);

    let ar1 = estimate_abdi_ranaldo(&highs, &lows, &closes)?;
    let ar2 = estimate_abdi_ranaldo(&sh, &sl, &sc)?;
    assert!((ar1.spread_two_day - ar2.spread_two_day).abs() < 1e-12);
    assert!((ar1.spread_pooled - ar2.spread_pooled).abs() < 1e-12);

    let am1 = estimate_amihud(&closes, &vols, &AmihudConfig::default())?;
    let am2 = estimate_amihud(&sc, &vols, &AmihudConfig::default())?;
    let am3 = estimate_amihud(&sc, &sv, &AmihudConfig::default())?;
    assert!((am1.illiq / scale - am2.illiq).abs() < 1e-12);
    assert!((am1.illiq - am3.illiq).abs() < 1e-12);

    let lp1: Vec<f64> = closes.iter().map(|&p| p.ln()).collect();
    let lp2: Vec<f64> = sc.iter().map(|&p| p.ln()).collect();
    let rk1 = estimate_realized_kernel_from_log_prices(&lp1, &RealizedKernelConfig::default())?;
    let rk2 = estimate_realized_kernel_from_log_prices(&lp2, &RealizedKernelConfig::default())?;
    assert!((rk1.realized_kernel - rk2.realized_kernel).abs() < 1e-12);

    let ret1: Vec<f64> = lp1.windows(2).map(|w| w[1] - w[0]).collect();
    let ret2: Vec<f64> = lp2.windows(2).map(|w| w[1] - w[0]).collect();
    let bp1 = estimate_bipower_variation(&ret1, &BipowerConfig::default())?;
    let bp2 = estimate_bipower_variation(&ret2, &BipowerConfig::default())?;
    assert!((bp1.bipower_variation - bp2.bipower_variation).abs() < 1e-12);
    Ok(())
}

#[test]
fn invariance_vpin_price_and_volume_scaling() -> Result<()> {
    let mut rng = Rng::from_seed(444);
    let mut price = 50.0;
    let mut bars = Vec::with_capacity(400);
    for i in 0..400 {
        let open = price;
        price = (price + 0.15 * rng.standard_normal()).max(5.0);
        bars.push(OhlcvBar {
            timestamp: format!("{i}"),
            open,
            high: open.max(price) + 0.1,
            low: (open.min(price) - 0.1).max(1.0),
            close: price,
            volume: 100.0 + 30.0 * rng.next_f64(),
            taker_buy_volume: None,
        });
    }

    let p_scale = 10.0;
    let v_scale = 7.3;
    let scaled_bars: Vec<OhlcvBar> = bars
        .iter()
        .map(|b| OhlcvBar {
            timestamp: b.timestamp.clone(),
            open: b.open * p_scale,
            high: b.high * p_scale,
            low: b.low * p_scale,
            close: b.close * p_scale,
            volume: b.volume * v_scale,
            taker_buy_volume: None,
        })
        .collect();

    for dist in [
        BvcDistribution::Normal,
        BvcDistribution::StudentT { df: 0.25 },
    ] {
        let v1 = estimate_vpin(
            &bars,
            &VpinConfig {
                bucket_volume: 500.0,
                window_buckets: 15,
                distribution: dist,
                ..VpinConfig::default()
            },
        )?;
        let v2 = estimate_vpin(
            &scaled_bars,
            &VpinConfig {
                bucket_volume: 500.0 * v_scale,
                window_buckets: 15,
                distribution: dist,
                ..VpinConfig::default()
            },
        )?;
        assert_eq!(v1.n_buckets_completed, v2.n_buckets_completed);
        assert!((v1.mean_vpin - v2.mean_vpin).abs() < 1e-12);
        assert!((v1.max_vpin - v2.max_vpin).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn invariance_pin_row_permutation() -> Result<()> {
    let p = PinParams {
        alpha: 0.35,
        delta: 0.45,
        mu: 50.0,
        eps_b: 90.0,
        eps_s: 80.0,
    };
    let days = simulate_pin(&p, 150, 6565)?;
    let mut perm_days = days.clone();
    let mut rng = Rng::from_seed(999);
    rng.shuffle(&mut perm_days);

    let e1 = pin_log_likelihood_and_grad(&days, &p)?;
    let e2 = pin_log_likelihood_and_grad(&perm_days, &p)?;
    assert!((e1.log_likelihood - e2.log_likelihood).abs() < 1e-11);
    for i in 0..5 {
        assert!((e1.grad_theta[i] - e2.grad_theta[i]).abs() < 1e-11);
    }

    let r1 = estimate_pin(&days, &PinConfig::default())?;
    let r2 = estimate_pin(&perm_days, &PinConfig::default())?;
    assert!((r1.pin - r2.pin).abs() < 1e-11);
    assert!((r1.log_likelihood - r2.log_likelihood).abs() < 1e-10);
    assert!((r1.se_pin.unwrap_or(0.0) - r2.se_pin.unwrap_or(0.0)).abs() < 1e-10);
    Ok(())
}

#[test]
fn invariance_discovery_venue_permutation_and_level_shift() -> Result<()> {
    let t_len = 600usize;
    let mut rng = Rng::from_seed(202602);
    let mut p = [4.6_f64; 3];
    let mut data = Vec::with_capacity(t_len * 3);
    for _ in 0..t_len {
        let e0 = 0.002 * rng.standard_normal();
        let s12 = p[0] - p[1];
        let s13 = p[0] - p[2];
        p[0] += e0;
        p[1] += 0.4 * e0 + 0.4 * s12 + 0.0005 * rng.standard_normal();
        p[2] += 0.2 * e0 + 0.5 * s13 + 0.0005 * rng.standard_normal();
        data.extend_from_slice(&p);
    }
    let mat = Matrix::from_row_major(t_len, 3, data.clone())?;

    // Permute columns: [0, 1, 2] -> [2, 0, 1] and add constant level shift +10.0.
    let perm = [2usize, 0, 1];
    let mut shifted_perm = Vec::with_capacity(t_len * 3);
    for row in 0..t_len {
        for &col in &perm {
            shifted_perm.push(data[row * 3 + col] + 10.0);
        }
    }
    let mat_sp = Matrix::from_row_major(t_len, 3, shifted_perm)?;

    let cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Fixed(1),
        include_intercept: true,
        ..PriceDiscoveryConfig::default()
    };
    let r1 = estimate_price_discovery(&mat, None, &cfg)?;
    let r2 = estimate_price_discovery(&mat_sp, None, &cfg)?;

    for (new_idx, &old_idx) in perm.iter().enumerate() {
        let a = &r1.shares[old_idx];
        let b = &r2.shares[new_idx];
        assert!((a.hasbrouck_lower - b.hasbrouck_lower).abs() < 1e-10);
        assert!((a.hasbrouck_upper - b.hasbrouck_upper).abs() < 1e-10);
        assert!((a.hasbrouck_mid - b.hasbrouck_mid).abs() < 1e-10);
        assert!((a.gonzalo_granger - b.gonzalo_granger).abs() < 1e-10);
        assert!((a.modified_is - b.modified_is).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn invariance_multithread_determinism_all_parallel_apis() -> Result<()> {
    // 1. PIN single-asset & panel 1 vs 4 threads.
    let p1 = PinParams {
        alpha: 0.3,
        delta: 0.4,
        mu: 50.0,
        eps_b: 80.0,
        eps_s: 75.0,
    };
    let d1 = simulate_pin(&p1, 120, 11)?;
    let d2 = simulate_pin(&p1, 120, 22)?;
    let pin_s = estimate_pin(
        &d1,
        &PinConfig {
            num_threads: 1,
            ..PinConfig::default()
        },
    )?;
    let pin_m = estimate_pin(
        &d1,
        &PinConfig {
            num_threads: 4,
            ..PinConfig::default()
        },
    )?;
    assert!((pin_s.pin - pin_m.pin).abs() < 1e-14);
    assert!((pin_s.log_likelihood - pin_m.log_likelihood).abs() < 1e-13);

    let panel_s = estimate_pin_panel(
        &[("A", &d1), ("B", &d2)],
        &PinConfig {
            num_threads: 1,
            ..PinConfig::default()
        },
    )?;
    let panel_m = estimate_pin_panel(
        &[("A", &d1), ("B", &d2)],
        &PinConfig {
            num_threads: 4,
            ..PinConfig::default()
        },
    )?;
    for (a, b) in panel_s.iter().zip(panel_m.iter()) {
        assert_eq!(a.0, b.0);
        assert!((a.1.pin - b.1.pin).abs() < 1e-14);
    }

    // 2. Panel liquidity 1 vs 4 threads & interleaved row shuffling across assets.
    let mut rng = Rng::from_seed(777);
    let mut rows = Vec::with_capacity(8 * 60);
    for a in 0..8 {
        let mut c = 40.0 + (a as f64) * 3.0;
        for d in 0..60 {
            let o = c;
            c *= (0.01 * rng.standard_normal()).exp();
            rows.push(DailyOhlcvRow {
                asset: format!("A{a:02}"),
                date: format!("D{d:03}"),
                open: o,
                high: o.max(c) * 1.005,
                low: o.min(c) * 0.995,
                close: c,
                volume: 5000.0 + 1000.0 * rng.next_f64(),
            });
        }
    }
    let lp_s = estimate_panel_liquidity(
        &rows,
        &PanelLiquidityConfig {
            num_threads: 1,
            ..PanelLiquidityConfig::default()
        },
    )?;
    let lp_m = estimate_panel_liquidity(
        &rows,
        &PanelLiquidityConfig {
            num_threads: 4,
            ..PanelLiquidityConfig::default()
        },
    )?;
    // Interleave rows by date while preserving per-asset chronological order.
    let mut interleaved = Vec::with_capacity(rows.len());
    for d in 0..60 {
        for a in 0..8 {
            interleaved.push(rows[a * 60 + d].clone());
        }
    }
    let lp_shuf = estimate_panel_liquidity(&interleaved, &PanelLiquidityConfig::default())?;
    for i in 0..8 {
        assert!((lp_s[i].roll.spread - lp_m[i].roll.spread).abs() < 1e-15);
        assert!((lp_s[i].amihud.illiq - lp_m[i].amihud.illiq).abs() < 1e-15);
        assert!(
            (lp_s[i].corwin_schultz.mean_spread - lp_shuf[i].corwin_schultz.mean_spread).abs()
                < 1e-15
        );
    }

    // 3. Realized Kernel & VPIN & Discovery 1 vs 4 threads.
    let rets: Vec<f64> = (0..10_000).map(|_| 0.001 * rng.standard_normal()).collect();
    let rk_cfg = RealizedKernelConfig {
        kernel: KernelType::Parzen,
        bandwidth_mode: BandwidthMode::Fixed(30.0),
        jitter_endpoints: 0,
    };
    let rk1 = estimate_realized_kernel_with_threads(&rets, &rk_cfg, 1)?;
    let rk4 = estimate_realized_kernel_with_threads(&rets, &rk_cfg, 4)?;
    assert!((rk1.realized_kernel - rk4.realized_kernel).abs() < 1e-14);

    let bars: Vec<OhlcvBar> = rets
        .iter()
        .take(4_500)
        .enumerate()
        .map(|(i, &r)| {
            let p = 100.0 * (1.0 + r);
            OhlcvBar {
                timestamp: format!("{i}"),
                open: 100.0,
                high: p.max(100.0) + 0.02,
                low: p.min(100.0) - 0.02,
                close: p,
                volume: 50.0,
                taker_buy_volume: None,
            }
        })
        .collect();
    let vcfg = VpinConfig {
        bucket_volume: 500.0,
        window_buckets: 20,
        distribution: BvcDistribution::StudentT { df: 4.0 },
        ..VpinConfig::default()
    };
    let v1 = estimate_vpin_with_threads(&bars, &vcfg, 1)?;
    let v4 = estimate_vpin_with_threads(&bars, &vcfg, 4)?;
    assert!((v1.mean_vpin - v4.mean_vpin).abs() < 1e-14);

    // 4. Discovery MC mode 1 vs 4 threads (uses deterministic seed per worker -> verify bounds/sums).
    let nv = 4usize;
    let tv = 400usize;
    let mut pv = vec![4.6; nv];
    let mut mv = Vec::with_capacity(tv * nv);
    for _ in 0..tv {
        let e0 = 0.002 * rng.standard_normal();
        let p0 = pv[0];
        pv[0] += e0;
        for s in pv.iter_mut().skip(1) {
            *s += 0.3 * e0 + 0.4 * (p0 - *s) + 0.0005 * rng.standard_normal();
        }
        mv.extend_from_slice(&pv);
    }
    let mvm = Matrix::from_row_major(tv, nv, mv)?;
    let dcfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Fixed(1),
        max_exact_permutation_venues: 4,
        ..PriceDiscoveryConfig::default()
    };
    let d1 = estimate_price_discovery_with_threads(&mvm, None, &dcfg, 1)?;
    let d4 = estimate_price_discovery_with_threads(&mvm, None, &dcfg, 4)?;
    for (a, b) in d1.shares.iter().zip(d4.shares.iter()) {
        assert!((a.hasbrouck_lower - b.hasbrouck_lower).abs() < 1e-14);
        assert!((a.hasbrouck_upper - b.hasbrouck_upper).abs() < 1e-14);
    }
    Ok(())
}

// ============================================================================
// Category E: Edge-case & robustness tests (ZERO panics, clean Err(...))
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection_all_estimators() -> Result<()> {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // PIN
        let days_bad = vec![
            BuySellDay {
                buys: 10.0,
                sells: 12.0,
            },
            BuySellDay {
                buys: bad,
                sells: 11.0,
            },
        ];
        assert!(matches!(
            estimate_pin(&days_bad, &PinConfig::default()),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        let p_bad = PinParams {
            alpha: bad,
            delta: 0.5,
            mu: 10.0,
            eps_b: 10.0,
            eps_s: 10.0,
        };
        assert!(matches!(
            p_bad.validate(),
            Err(MicrostructError::NonFiniteValue { .. })
        ));

        // Liquidity
        assert!(matches!(
            estimate_roll(&[10.0, 11.0, bad, 10.5], &RollConfig::default()),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            estimate_corwin_schultz(
                &[11.0, bad],
                &[9.0, 9.0],
                &[10.0, 10.0],
                &CorwinSchultzConfig::default()
            ),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            estimate_abdi_ranaldo(&[11.0, 11.0], &[9.0, bad], &[10.0, 10.0]),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            estimate_amihud(&[10.0, 11.0], &[100.0, bad], &AmihudConfig::default()),
            Err(MicrostructError::NonFiniteValue { .. })
        ));

        // VPIN
        let bars_bad = vec![
            OhlcvBar {
                timestamp: "0".to_string(),
                open: 10.0,
                high: 11.0,
                low: 9.0,
                close: 10.5,
                volume: 100.0,
                taker_buy_volume: None,
            },
            OhlcvBar {
                timestamp: "1".to_string(),
                open: 10.5,
                high: 11.0,
                low: 9.0,
                close: bad,
                volume: 100.0,
                taker_buy_volume: None,
            },
        ];
        assert!(estimate_vpin(&bars_bad, &VpinConfig::default()).is_err());

        // Volatility
        assert!(matches!(
            realized_variance(&[0.01, bad, -0.01]),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            estimate_realized_kernel(&[0.01, bad, -0.01], &RealizedKernelConfig::default()),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            estimate_bipower_variation(&[0.01, bad, -0.01], &BipowerConfig::default()),
            Err(MicrostructError::NonFiniteValue { .. })
        ));

        // Discovery & Linalg
        let m_bad = Matrix::from_row_major(4, 2, vec![1.0, 1.0, 1.1, bad, 1.2, 1.2, 1.3, 1.3])?;
        assert!(matches!(
            estimate_vecm(&m_bad, 0, false, DofCorrection::FiniteSample),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        let sq_bad = Matrix::from_row_major(2, 2, vec![1.0, 0.0, 0.0, bad])?;
        assert!(matches!(
            sq_bad.cholesky_lower(),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            sq_bad.lu_decompose(),
            Err(MicrostructError::NonFiniteValue { .. })
        ));
    }
    // Special functions NaN
    assert!(matches!(
        erf(f64::NAN),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        norm_inv_cdf(f64::NAN),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        student_t_cdf(f64::NAN, 3.0),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        ln_gamma(f64::NAN),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    Ok(())
}

#[test]
fn robustness_insufficient_observations_and_dimension_mismatch() {
    // Insufficient observations
    assert!(matches!(
        estimate_pin(
            &[BuySellDay {
                buys: 5.0,
                sells: 5.0
            }],
            &PinConfig::default()
        ),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_pin_panel(&[], &PinConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_roll(&[100.0, 101.0, 102.0], &RollConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_corwin_schultz(&[10.0], &[9.0], &[9.5], &CorwinSchultzConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_abdi_ranaldo(&[10.0], &[9.0], &[9.5]),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_amihud(&[10.0], &[100.0], &AmihudConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_panel_liquidity(&[], &PanelLiquidityConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_vpin(&[], &VpinConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        realized_variance(&[]),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    assert!(matches!(
        estimate_bipower_variation(&[0.01, -0.01], &BipowerConfig::default()),
        Err(MicrostructError::InsufficientObservations { .. })
    ));

    // Dimension mismatches
    assert!(matches!(
        estimate_corwin_schultz(
            &[10.0, 11.0],
            &[9.0],
            &[9.5, 10.0],
            &CorwinSchultzConfig::default()
        ),
        Err(MicrostructError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        estimate_amihud(&[10.0, 11.0], &[100.0], &AmihudConfig::default()),
        Err(MicrostructError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        estimate_vpin_from_signed_volume(&[10.0, 20.0], &[5.0], &[100.0, 101.0], 10.0, 1),
        Err(MicrostructError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        dot(&[1.0, 2.0], &[1.0]),
        Err(MicrostructError::DimensionMismatch { .. })
    ));
    if let Ok(m) = Matrix::from_row_major(10, 2, vec![1.0; 20]) {
        assert!(matches!(
            estimate_price_discovery(
                &m,
                Some(&["only_one".to_string()]),
                &PriceDiscoveryConfig::default()
            ),
            Err(MicrostructError::DimensionMismatch { .. })
        ));
    }
}

#[test]
fn robustness_collinear_and_rank_deficient_inputs() -> Result<()> {
    // 1. Singular matrix in LU, invert, QR OLS, and non-SPD Cholesky.
    let singular = Matrix::from_row_major(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0])?;
    assert!(matches!(
        singular.lu_decompose(),
        Err(MicrostructError::SingularMatrix { .. })
    ));
    assert!(matches!(
        singular.invert(),
        Err(MicrostructError::SingularMatrix { .. })
    ));
    let rhs = Matrix::from_row_major(3, 1, vec![1.0, 2.0, 3.0])?;
    assert!(matches!(
        singular.qr_ols(&rhs),
        Err(MicrostructError::SingularMatrix { .. })
    ));
    assert!(matches!(
        singular.cholesky_lower(),
        Err(MicrostructError::NotPositiveDefinite { .. })
    ));

    // Negative eigenvalue symmetric matrix -> NotPositiveDefinite
    let indef = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0])?;
    assert!(matches!(
        indef.cholesky_lower(),
        Err(MicrostructError::NotPositiveDefinite { .. })
    ));

    // Asymmetric matrix -> NotPositiveDefinite / InvalidInput
    let asym = Matrix::from_row_major(2, 2, vec![2.0, 5.0, 0.0, 2.0])?;
    assert!(asym.cholesky_lower().is_err());
    assert!(asym.jacobi_symmetric_eigen(50, 1e-12).is_err());

    // 2. Collinear price series in VECM / price discovery -> clean Err (zero panic).
    let mut col_data = Vec::with_capacity(40 * 2);
    for t in 0..40 {
        let p = 4.6 + 0.001 * (t as f64);
        col_data.push(p);
        col_data.push(p); // identical column -> x_0 = p1 - p2 = 0 -> singular X
    }
    let col_mat = Matrix::from_row_major(40, 2, col_data)?;
    assert!(estimate_vecm(&col_mat, 0, false, DofCorrection::FiniteSample).is_err());
    assert!(estimate_price_discovery(
        &col_mat,
        None,
        &PriceDiscoveryConfig {
            lag_selection: LagSelection::Fixed(0),
            ..PriceDiscoveryConfig::default()
        }
    )
    .is_err());
    assert!(select_vecm_lags(&col_mat, LagSelection::Bic { max_lags: 2 }, true).is_err());

    // 3. Zero-variance price changes in VPIN -> DegenerateData.
    let flat_bars: Vec<OhlcvBar> = (0..10)
        .map(|i| OhlcvBar {
            timestamp: format!("{i}"),
            open: 100.0,
            high: 100.0,
            low: 100.0,
            close: 100.0,
            volume: 200.0,
            taker_buy_volume: None,
        })
        .collect();
    assert!(matches!(
        estimate_vpin(
            &flat_bars,
            &VpinConfig {
                bucket_volume: 100.0,
                window_buckets: 3,
                ..VpinConfig::default()
            }
        ),
        Err(MicrostructError::DegenerateData { .. })
    ));
    Ok(())
}

#[test]
fn robustness_pin_boundaries_extreme_params_and_zero_counts() -> Result<()> {
    // 1. All-zero buys and sells -> DegenerateData.
    let zeros = vec![
        BuySellDay {
            buys: 0.0,
            sells: 0.0,
        };
        10
    ];
    assert!(matches!(
        estimate_pin(&zeros, &PinConfig::default()),
        Err(MicrostructError::DegenerateData { .. })
    ));

    // 2. Negative trade counts -> InvalidInput.
    let neg_days = vec![
        BuySellDay {
            buys: -1.0,
            sells: 10.0,
        },
        BuySellDay {
            buys: 10.0,
            sells: 10.0,
        },
    ];
    assert!(matches!(
        estimate_pin(&neg_days, &PinConfig::default()),
        Err(MicrostructError::InvalidInput { .. })
    ));

    // 3. Boundary parameter validation & Hessian rejection at alpha=0/1 or delta=0/1.
    let ok_days = vec![
        BuySellDay {
            buys: 15.0,
            sells: 12.0,
        },
        BuySellDay {
            buys: 12.0,
            sells: 18.0,
        },
    ];
    for (a, d, m) in [
        (0.0, 0.5, 5.0),
        (1.0, 0.5, 5.0),
        (0.5, 0.0, 5.0),
        (0.5, 1.0, 0.0),
    ] {
        let bp = PinParams {
            alpha: a,
            delta: d,
            mu: m,
            eps_b: 10.0,
            eps_s: 10.0,
        };
        bp.validate()?;
        let ev = pin_log_likelihood_and_grad(&ok_days, &bp)?;
        assert!(ev.log_likelihood.is_finite());
        assert!(matches!(
            pin_observed_hessian(&ok_days, &bp),
            Err(MicrostructError::InvalidInput { .. })
        ));
    }

    // 4. Invalid parameters rejected cleanly.
    for bad_p in [
        PinParams {
            alpha: -0.01,
            delta: 0.5,
            mu: 1.0,
            eps_b: 1.0,
            eps_s: 1.0,
        },
        PinParams {
            alpha: 1.01,
            delta: 0.5,
            mu: 1.0,
            eps_b: 1.0,
            eps_s: 1.0,
        },
        PinParams {
            alpha: 0.5,
            delta: 1.5,
            mu: 1.0,
            eps_b: 1.0,
            eps_s: 1.0,
        },
        PinParams {
            alpha: 0.5,
            delta: 0.5,
            mu: -1.0,
            eps_b: 1.0,
            eps_s: 1.0,
        },
        PinParams {
            alpha: 0.5,
            delta: 0.5,
            mu: 1.0,
            eps_b: 0.0,
            eps_s: 1.0,
        },
    ] {
        assert!(matches!(
            bad_p.validate(),
            Err(MicrostructError::InvalidInput { .. })
        ));
    }

    // 5. Empty CustomStarts rejected cleanly.
    assert!(matches!(
        estimate_pin(
            &ok_days,
            &PinConfig {
                init_strategy: PinInitStrategy::CustomStarts(vec![]),
                ..PinConfig::default()
            }
        ),
        Err(MicrostructError::InvalidInput { .. })
    ));

    // 6. Constant / uninformed-only days (no informed trading): estimate_pin must not panic
    //    and returns finite PIN near 0 (likely flagged at_boundary).
    let uninf = vec![
        BuySellDay {
            buys: 100.0,
            sells: 100.0,
        };
        30
    ];
    let res_uninf = estimate_pin(&uninf, &PinConfig::default())?;
    assert!(res_uninf.pin.is_finite());
    assert!(res_uninf.pin < 0.01);

    // 7. Extreme large trade counts (500,000/day) + Yan-Zhang grid works cleanly.
    let huge = vec![
        BuySellDay {
            buys: 500_000.0,
            sells: 480_000.0,
        },
        BuySellDay {
            buys: 480_000.0,
            sells: 530_000.0,
        },
        BuySellDay {
            buys: 525_000.0,
            sells: 485_000.0,
        },
    ];
    let grid = yan_zhang_initial_grid(&huge, PinModelVariant::AsymmetricUninformed)?;
    assert!(!grid.is_empty());
    let res_huge = estimate_pin(&huge, &PinConfig::default())?;
    assert!(res_huge.log_likelihood.is_finite());
    assert!(res_huge.pin >= 0.0 && res_huge.pin <= 1.0);
    Ok(())
}

#[test]
fn robustness_liquidity_and_volatility_extreme_and_boundary_inputs() -> Result<()> {
    // 1. high == low -> CS spread = 0, AR spread >= 0.
    let h = [100.0, 100.0, 100.0, 100.0];
    let l = [100.0, 100.0, 100.0, 100.0];
    let c = [100.0, 100.0, 100.0, 100.0];
    let cs = estimate_corwin_schultz(&h, &l, &c, &CorwinSchultzConfig::default())?;
    assert_eq!(cs.mean_spread, 0.0);
    let ar = estimate_abdi_ranaldo(&h, &l, &c)?;
    assert_eq!(ar.spread_two_day, 0.0);

    // 2. high < low and non-positive prices -> InvalidInput.
    assert!(matches!(
        estimate_corwin_schultz(
            &[99.0, 101.0],
            &[100.0, 100.0],
            &[100.0, 100.0],
            &CorwinSchultzConfig::default()
        ),
        Err(MicrostructError::InvalidInput { .. })
    ));
    assert!(matches!(
        estimate_roll(&[100.0, 0.0, 101.0, 102.0], &RollConfig::default()),
        Err(MicrostructError::InvalidInput { .. })
    ));

    // 3. All zero volumes -> Amihud DegenerateData; negative scale/volume -> InvalidInput.
    assert!(matches!(
        estimate_amihud(
            &[100.0, 101.0, 102.0],
            &[0.0, 0.0, 0.0],
            &AmihudConfig::default()
        ),
        Err(MicrostructError::DegenerateData { .. })
    ));
    assert!(matches!(
        estimate_amihud(
            &[100.0, 101.0],
            &[10.0, 10.0],
            &AmihudConfig {
                scale: 0.0,
                ..AmihudConfig::default()
            }
        ),
        Err(MicrostructError::InvalidInput { .. })
    ));

    // 4. Zero returns in RealizedKernel and BipowerVariation -> clean finite zero output, no panic.
    let zero_rets = vec![0.0; 20];
    let rk0 = estimate_realized_kernel(&zero_rets, &RealizedKernelConfig::default())?;
    assert_eq!(rk0.realized_variance, 0.0);
    assert_eq!(rk0.realized_kernel, 0.0);
    let bp0 = estimate_bipower_variation(&zero_rets, &BipowerConfig::default())?;
    assert_eq!(bp0.bipower_variation, 0.0);
    assert!(bp0.z_linear.is_none());
    assert!(bp0.z_ratio.is_none());

    // 5. Negative bandwidth / zero noise_subgrid_q / excessive jitter -> clean Err.
    assert!(matches!(
        estimate_realized_kernel(
            &[0.01, -0.01, 0.02],
            &RealizedKernelConfig {
                bandwidth_mode: BandwidthMode::Fixed(-1.0),
                ..RealizedKernelConfig::default()
            }
        ),
        Err(MicrostructError::InvalidInput { .. })
    ));
    assert!(matches!(
        estimate_realized_kernel(
            &[0.01, -0.01, 0.02],
            &RealizedKernelConfig {
                bandwidth_mode: BandwidthMode::OptimalBnhls {
                    noise_subgrid_q: 0,
                    sparse_iv_step: None,
                    max_bandwidth: None
                },
                ..RealizedKernelConfig::default()
            }
        ),
        Err(MicrostructError::InvalidInput { .. })
    ));
    assert!(matches!(
        estimate_realized_kernel_from_log_prices(
            &[1.0, 1.1, 1.2],
            &RealizedKernelConfig {
                jitter_endpoints: 3,
                ..RealizedKernelConfig::default()
            }
        ),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
    Ok(())
}

#[test]
fn robustness_vpin_invalid_configs_and_taker_bounds() {
    let bars = vec![
        OhlcvBar {
            timestamp: "0".to_string(),
            open: 100.0,
            high: 101.0,
            low: 99.0,
            close: 100.5,
            volume: 100.0,
            taker_buy_volume: None,
        },
        OhlcvBar {
            timestamp: "1".to_string(),
            open: 100.5,
            high: 102.0,
            low: 100.0,
            close: 101.5,
            volume: 100.0,
            taker_buy_volume: None,
        },
        OhlcvBar {
            timestamp: "2".to_string(),
            open: 101.5,
            high: 102.0,
            low: 100.5,
            close: 101.0,
            volume: 100.0,
            taker_buy_volume: None,
        },
    ];

    assert!(estimate_vpin(
        &bars,
        &VpinConfig {
            bucket_volume: 0.0,
            ..VpinConfig::default()
        }
    )
    .is_err());
    assert!(estimate_vpin(
        &bars,
        &VpinConfig {
            window_buckets: 0,
            ..VpinConfig::default()
        }
    )
    .is_err());
    assert!(estimate_vpin(
        &bars,
        &VpinConfig {
            distribution: BvcDistribution::StudentT { df: -1.0 },
            ..VpinConfig::default()
        }
    )
    .is_err());
    assert!(estimate_vpin(
        &bars,
        &VpinConfig {
            sigma_override: Some(0.0),
            ..VpinConfig::default()
        }
    )
    .is_err());
    // Missing taker_buy_volume in ExactSignedVolume mode.
    assert!(estimate_vpin(
        &bars,
        &VpinConfig {
            bvc_mode: BvcMode::ExactSignedVolume,
            ..VpinConfig::default()
        }
    )
    .is_err());
    // Taker buy > volume.
    let bad_tb = vec![OhlcvBar {
        timestamp: "0".to_string(),
        open: 100.0,
        high: 101.0,
        low: 99.0,
        close: 100.5,
        volume: 50.0,
        taker_buy_volume: Some(60.0),
    }];
    assert!(estimate_vpin(
        &bad_tb,
        &VpinConfig {
            bvc_mode: BvcMode::ExactSignedVolume,
            bucket_volume: 10.0,
            window_buckets: 1,
            ..VpinConfig::default()
        }
    )
    .is_err());
    // Bucket volume larger than total volume -> InsufficientObservations.
    assert!(matches!(
        estimate_vpin(
            &bars,
            &VpinConfig {
                bucket_volume: 10_000.0,
                window_buckets: 1,
                ..VpinConfig::default()
            }
        ),
        Err(MicrostructError::InsufficientObservations { .. })
    ));
}

#[test]
fn robustness_io_csv_parsing_and_error_handling() -> Result<()> {
    // Valid RFC-4180 quoted line with escaped quotes and commas.
    let parsed = parse_csv_line("\"2026, Q1\", \"val\"\"1\", 12.5", 1)?;
    assert_eq!(parsed, vec!["2026, Q1", "val\"1", "12.5"]);

    // Unterminated quote -> ParseError.
    assert!(matches!(
        parse_csv_line("\"unterminated,1.0", 7),
        Err(MicrostructError::ParseError { line: 7, .. })
    ));

    // Empty inputs & missing headers -> ParseError.
    assert!(matches!(
        read_ohlcv_csv_reader(Cursor::new("")),
        Err(MicrostructError::ParseError { .. })
    ));
    assert!(matches!(
        read_ohlcv_csv_reader(Cursor::new("timestamp,open,high\n1,2,3\n")),
        Err(MicrostructError::ParseError { .. })
    ));
    assert!(matches!(
        read_daily_panel_csv_reader(Cursor::new("date,open,high,low,close,volume\n")),
        Err(MicrostructError::ParseError { .. })
    ));
    assert!(matches!(
        read_buy_sell_csv_reader(Cursor::new("date,buys\n2026-01-01,10\n")),
        Err(MicrostructError::ParseError { .. })
    ));
    assert!(matches!(
        read_multi_venue_csv_reader(Cursor::new("timestamp,NYSE\n1,4.6\n")),
        Err(MicrostructError::ParseError { .. })
    ));
    assert!(matches!(
        read_flexible_csv_reader(Cursor::new("foo,bar\n1,2\n")),
        Err(MicrostructError::ParseError { .. })
    ));

    // Quoted OHLCV with UTF-8 BOM parses cleanly.
    let quoted_ohlcv = "\u{feff}\"timestamp\",\"open\",\"high\",\"low\",\"close\",\"volume\"\n\
                        \"2026-01-01\",100.0,102.0,99.0,101.0,500.0\n";
    let bars = read_ohlcv_csv_reader(Cursor::new(quoted_ohlcv))?;
    assert_eq!(bars.len(), 1);
    assert_eq!(bars[0].timestamp, "2026-01-01");
    assert!((bars[0].close - 101.0).abs() < 1e-15);
    Ok(())
}

#[test]
fn robustness_special_domain_errors() {
    assert!(ln_gamma(0.0).is_err());
    assert!(ln_gamma(-2.0).is_err());
    assert!(norm_inv_cdf(0.0).is_err());
    assert!(norm_inv_cdf(1.0).is_err());
    assert!(regularized_incomplete_beta(-0.1, 1.0, 1.0).is_err());
    assert!(regularized_incomplete_beta(0.5, 0.0, 1.0).is_err());
    assert!(student_t_cdf(0.0, 0.0).is_err());
    assert!(regularized_gamma_p(0.0, 1.0).is_err());
    assert!(regularized_gamma_q(1.0, -0.5).is_err());
    assert!(chi2_cdf(1.0, 0.0).is_err());
    assert!(f_cdf(1.0, 0.0, 2.0).is_err());
    assert!(welford_mean_var(&[1.0], 1).is_err());
}

#[test]
fn analytical_kernel_weights_and_bnhls_jittering() -> Result<()> {
    // Verify symmetry k(-x) == k(x) and exact closed-form values for all 4 kernels.
    for &x in &[0.0, 0.25, 0.5, 0.75, 1.0, 1.5] {
        for k in [
            KernelType::Parzen,
            KernelType::Bartlett,
            KernelType::Cubic,
            KernelType::TukeyHanning2,
        ] {
            assert!((kernel_weight(k, x) - kernel_weight(k, -x)).abs() < 1e-15);
        }
    }
    assert!(
        (kernel_weight(KernelType::Parzen, 0.25) - (1.0 - 6.0 / 16.0 + 6.0 / 64.0)).abs() < 1e-15
    );
    assert!((kernel_weight(KernelType::Parzen, 0.75) - (2.0 * 0.25_f64.powi(3))).abs() < 1e-15);
    assert!((kernel_weight(KernelType::Bartlett, 0.25) - 0.75).abs() < 1e-15);
    assert!((kernel_weight(KernelType::Cubic, 0.5) - (1.0 - 0.75 + 0.25)).abs() < 1e-15);
    assert!(
        (kernel_weight(KernelType::TukeyHanning2, 0.5) - (PI / 8.0).sin().powi(2)).abs() < 1e-15
    );

    // Jittered log-prices with m=3 must equal unjittered RK on [mean(p[0..3]), p[3..n-3], mean(p[n-3..])].
    let lp = [
        0.0, 0.01, -0.005, 0.02, 0.015, 0.03, 0.025, 0.04, 0.035, 0.05,
    ];
    let rk_jit = estimate_realized_kernel_from_log_prices(
        &lp,
        &RealizedKernelConfig {
            kernel: KernelType::Parzen,
            bandwidth_mode: BandwidthMode::Fixed(2.0),
            jitter_endpoints: 3,
        },
    )?;
    let p_start = (lp[0] + lp[1] + lp[2]) / 3.0;
    let p_end = (lp[7] + lp[8] + lp[9]) / 3.0;
    let manual_lp = [p_start, lp[3], lp[4], lp[5], lp[6], p_end];
    let rk_man = estimate_realized_kernel_from_log_prices(
        &manual_lp,
        &RealizedKernelConfig {
            kernel: KernelType::Parzen,
            bandwidth_mode: BandwidthMode::Fixed(2.0),
            jitter_endpoints: 0,
        },
    )?;
    assert!((rk_jit.realized_kernel - rk_man.realized_kernel).abs() < 1e-14);
    assert!((rk_jit.realized_variance - rk_man.realized_variance).abs() < 1e-14);
    Ok(())
}

#[test]
fn analytical_vpin_volume_bucket_and_open_to_close_modes() -> Result<()> {
    // 4 bars of volume 100 each with known open->close changes [+1, -1, +1, -1].
    // In OpenToClose mode, sigma_dp = sd([1, -1, 1, -1]) = sqrt(4 / 3).
    let bars = vec![
        OhlcvBar {
            timestamp: "0".to_string(),
            open: 100.0,
            high: 101.0,
            low: 100.0,
            close: 101.0,
            volume: 100.0,
            taker_buy_volume: None,
        },
        OhlcvBar {
            timestamp: "1".to_string(),
            open: 101.0,
            high: 101.0,
            low: 100.0,
            close: 100.0,
            volume: 100.0,
            taker_buy_volume: None,
        },
        OhlcvBar {
            timestamp: "2".to_string(),
            open: 100.0,
            high: 101.0,
            low: 100.0,
            close: 101.0,
            volume: 100.0,
            taker_buy_volume: None,
        },
        OhlcvBar {
            timestamp: "3".to_string(),
            open: 101.0,
            high: 101.0,
            low: 100.0,
            close: 100.0,
            volume: 100.0,
            taker_buy_volume: None,
        },
    ];
    let otc = estimate_vpin(
        &bars,
        &VpinConfig {
            bucket_volume: 100.0,
            window_buckets: 2,
            bvc_mode: BvcMode::TimeBar,
            price_change_mode: BvcPriceChangeMode::OpenToClose,
            ..VpinConfig::default()
        },
    )?;
    let exp_sd = (4.0_f64 / 3.0).sqrt();
    assert!((otc.sigma_dp - exp_sd).abs() < 1e-13);
    let exp_vpin = (2.0 * norm_cdf(1.0 / exp_sd)? - 1.0).abs();
    assert!((otc.mean_vpin - exp_vpin).abs() < 1e-13);

    // VolumeBucket mode on the same 4 bars forms 4 raw buckets (closes [101, 100, 101, 100]),
    // giving 3 bucket-to-bucket changes [-1, +1, -1].
    let vb = estimate_vpin(
        &bars,
        &VpinConfig {
            bucket_volume: 100.0,
            window_buckets: 2,
            bvc_mode: BvcMode::VolumeBucket,
            ..VpinConfig::default()
        },
    )?;
    assert_eq!(vb.n_buckets_completed, 3);
    assert_eq!(vb.series.len(), 2);
    assert!(vb.mean_vpin > 0.0 && vb.mean_vpin <= 1.0);
    Ok(())
}

#[test]
fn invariance_vecm_dof_correction_preserves_shares() -> Result<()> {
    let t_len = 500usize;
    let mut rng = Rng::from_seed(12345);
    let mut p = [4.6_f64; 3];
    let mut data = Vec::with_capacity(t_len * 3);
    for _ in 0..t_len {
        let e0 = 0.002 * rng.standard_normal();
        let s12 = p[0] - p[1];
        let s13 = p[0] - p[2];
        p[0] += e0;
        p[1] += 0.4 * e0 + 0.5 * s12 + 0.0005 * rng.standard_normal();
        p[2] += 0.1 * e0 + 0.6 * s13 + 0.0005 * rng.standard_normal();
        data.extend_from_slice(&p);
    }
    let mat = Matrix::from_row_major(t_len, 3, data)?;
    let r_fs = estimate_price_discovery(
        &mat,
        None,
        &PriceDiscoveryConfig {
            lag_selection: LagSelection::Fixed(2),
            dof_correction: DofCorrection::FiniteSample,
            ..PriceDiscoveryConfig::default()
        },
    )?;
    let r_mle = estimate_price_discovery(
        &mat,
        None,
        &PriceDiscoveryConfig {
            lag_selection: LagSelection::Fixed(2),
            dof_correction: DofCorrection::Mle,
            ..PriceDiscoveryConfig::default()
        },
    )?;

    let ratio = (r_fs.vecm.t_eff as f64) / ((r_fs.vecm.t_eff - r_fs.vecm.n_regressors) as f64);
    assert!((r_fs.permanent_variance - ratio * r_mle.permanent_variance).abs() < 1e-15);

    for (a, b) in r_fs.shares.iter().zip(r_mle.shares.iter()) {
        assert!((a.hasbrouck_lower - b.hasbrouck_lower).abs() < 1e-13);
        assert!((a.hasbrouck_upper - b.hasbrouck_upper).abs() < 1e-13);
        assert!((a.hasbrouck_mid - b.hasbrouck_mid).abs() < 1e-13);
        assert!((a.gonzalo_granger - b.gonzalo_granger).abs() < 1e-13);
        assert!((a.modified_is - b.modified_is).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn robustness_io_flexible_non_finite_and_missing_cells() -> Result<()> {
    // Non-finite cell in CSV -> NonFiniteValue error.
    let nan_csv = "timestamp,open,high,low,close,volume\n1,100,101,99,NaN,100\n";
    assert!(matches!(
        read_ohlcv_csv_reader(Cursor::new(nan_csv)),
        Err(MicrostructError::NonFiniteValue { .. })
    ));

    // Flexible reader with close-only schema parses cleanly and rejects NaN.
    let close_only =
        "date,close\n2026-01-01,100.0\n2026-01-02,101.0\n2026-01-03,100.5\n2026-01-04,102.0\n";
    let ds = read_flexible_csv_reader(Cursor::new(close_only))?;
    assert_eq!(ds.single_close.len(), 4);
    assert!(ds.single_ohlcv.is_empty());

    let bad_flex = "date,close\n2026-01-01,inf\n";
    assert!(matches!(
        read_flexible_csv_reader(Cursor::new(bad_flex)),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    Ok(())
}

// ============================================================================
// Category F: Stage 7 Adversarial Audit Regression Tests
// ============================================================================

#[test]
fn audit_student_t_cdf_small_t_no_cancellation() -> Result<()> {
    // Cauchy (df = 1): exact F_1(t) = 0.5 + atan(t) / pi (1 ULP at 0.5 is 1.11e-16).
    let cache1 = StudentTCdfCache::new(1.0)?;
    for &t in &[1e-12_f64, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4] {
        let exact = 0.5 + t.atan() / PI;
        let got = student_t_cdf(t, 1.0)?;
        let got_cache = cache1.cdf(t)?;
        assert!(
            (got - exact).abs() <= 2e-15,
            "df=1 t={t}: got={got:.17e}, exact={exact:.17e}"
        );
        assert!((got - got_cache).abs() < 1e-16);
        assert!((got + student_t_cdf(-t, 1.0)? - 1.0).abs() < 1e-15);
    }

    // df = 2: exact F_2(t) = 0.5 * (1 + t / sqrt(2 + t^2)).
    for &t in &[1e-12_f64, 1e-9, 1e-8, 1e-6] {
        let exact = 0.5 + 0.5 * t / (2.0 + t * t).sqrt();
        let got = student_t_cdf(t, 2.0)?;
        assert!(
            (got - exact).abs() <= 2e-15,
            "df=2 t={t}: got={got:.17e}, exact={exact:.17e}"
        );
    }

    // Fractional df = 0.25 (ELO 2012): leading density f_0.25(0) = Gamma(0.625)/(sqrt(0.25*pi)*Gamma(0.125)).
    let f0 = (ln_gamma(0.625)? - ln_gamma(0.125)? - 0.5 * (0.25 * PI).ln()).exp();
    let cache_elo = StudentTCdfCache::new(0.25)?;
    for &t in &[1e-12_f64, 1e-9, 1e-8, 1e-7] {
        let exact = 0.5 + f0 * t; // O(t^3) remainder is < 1e-21 for t <= 1e-7
        let got = cache_elo.cdf(t)?;
        assert!(
            (got - exact).abs() <= 2e-15,
            "df=0.25 t={t}: got={got:.17e}, exact={exact:.17e}"
        );
    }

    // Extreme tails and large-x F CDF overflow guard.
    assert!((student_t_cdf(1e12, 5.0)? - 1.0).abs() < 1e-15);
    assert!(student_t_cdf(-1e12, 5.0)?.abs() < 1e-15);
    assert!((f_cdf(1e305, 5.0, 10.0)? - 1.0).abs() < 1e-15);
    Ok(())
}

#[test]
fn audit_stirling_minus_ln_gamma_p1_and_pin_extreme_counts_precision() -> Result<()> {
    assert_eq!(stirling_minus_ln_gamma_p1(0.0)?, 0.0);
    assert!((stirling_minus_ln_gamma_p1(1.0)? - (-1.0)).abs() < 1e-15);
    // Continuity across the k = 50 switch threshold.
    let s49 = stirling_minus_ln_gamma_p1(49.999_999)?;
    let s50 = stirling_minus_ln_gamma_p1(50.0)?;
    assert!((s49 - s50).abs() < 1e-7);

    // Exact Stirling asymptotic reference for huge k where naive (k ln k - k) - ln Gamma(k+1) cancels.
    for &k in &[100.0_f64, 4_000.0, 1e5, 1e8, 1e12] {
        let exact = -(0.5 * (2.0 * PI * k).ln() + 1.0 / (12.0 * k) - 1.0 / (360.0 * k.powi(3)));
        let got = stirling_minus_ln_gamma_p1(k)?;
        assert!(
            (got - exact).abs() < 1e-13,
            "k={k}: got={got}, exact={exact}"
        );
    }

    // High-count PIN (100,000 trades/day): estimate_pin and pin_log_likelihood_and_grad must match
    // on log_likelihood to < 1e-10 (eliminating O(T * k ln k) cancellation).
    let p_huge = PinParams {
        alpha: 0.35,
        delta: 0.45,
        mu: 15_000.0,
        eps_b: 100_000.0,
        eps_s: 95_000.0,
    };
    let days = simulate_pin(&p_huge, 120, 99_123)?;
    let res = estimate_pin(&days, &PinConfig::default())?;
    let eval = pin_log_likelihood_and_grad(&days, &res.params)?;
    assert!(
        (res.log_likelihood - eval.log_likelihood).abs() < 1e-10,
        "PIN log_likelihood mismatch on 100k counts: {} vs {}",
        res.log_likelihood,
        eval.log_likelihood
    );
    Ok(())
}

#[test]
fn audit_linalg_scale_invariance_qr_cholesky_jacobi_null_and_nan() -> Result<()> {
    // 1. Scale-invariant Householder QR OLS and decomposition at 1e-150 and 1e150 scales.
    for &scale in &[1e-150_f64, 1e-15, 1.0, 1e150] {
        let x = Matrix::from_row_major(
            4,
            2,
            vec![
                1.0 * scale,
                1.0 * scale,
                1.0 * scale,
                2.0 * scale,
                1.0 * scale,
                3.0 * scale,
                1.0 * scale,
                4.0 * scale,
            ],
        )?;
        let y = Matrix::from_row_major(
            4,
            1,
            vec![5.0 * scale, 8.0 * scale, 11.0 * scale, 14.0 * scale],
        )?;
        let b = x.qr_ols(&y)?;
        assert!((b.get(0, 0)? - 2.0).abs() < 1e-12, "scale={scale}");
        assert!((b.get(1, 0)? - 3.0).abs() < 1e-12, "scale={scale}");

        let qr = x.qr_decompose()?;
        let qtq = qr.q.transpose().matmul(&qr.q)?;
        assert!((qtq.get(0, 0)? - 1.0).abs() < 1e-13);
        assert!((qtq.get(1, 1)? - 1.0).abs() < 1e-13);
        assert!(qtq.get(0, 1)?.abs() < 1e-13);
    }

    // 2. Scale-invariant symmetry rejection on small-scale (1e-9) asymmetric and skew matrices.
    let small_asym = Matrix::from_row_major(2, 2, vec![2e-9, 1e-9, 0.0, 2e-9])?;
    assert!(matches!(
        small_asym.cholesky_lower(),
        Err(MicrostructError::NotPositiveDefinite { .. })
    ));
    assert!(matches!(
        small_asym.jacobi_symmetric_eigen(50, 1e-14),
        Err(MicrostructError::InvalidInput { .. })
    ));
    let skew_small = Matrix::from_row_major(2, 2, vec![0.0, 1e-12, -1e-12, 0.0])?;
    assert!(matches!(
        skew_small.jacobi_symmetric_eigen(50, 1e-14),
        Err(MicrostructError::InvalidInput { .. })
    ));

    // 3. LuDecomposition::solve rejects NaN/Inf RHS cleanly.
    let id2 = Matrix::identity(2);
    let lu = id2.lu_decompose()?;
    assert!(matches!(
        lu.solve(&[1.0, f64::NAN]),
        Err(MicrostructError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        lu.solve(&[f64::INFINITY, 0.0]),
        Err(MicrostructError::NonFiniteValue { .. })
    ));

    // 4. left_null_vector rejects zero and rank-deficient 3 x 2 matrices, and preserves accuracy
    //    on ill-conditioned 3 x 2 matrices (kappa ~ 1e7, where A*A^T loses ~14 digits).
    let zero_3x2 = Matrix::zeros(3, 2);
    assert!(matches!(
        zero_3x2.left_null_vector(),
        Err(MicrostructError::DegenerateData { .. })
    ));
    let rank1_3x2 = Matrix::from_row_major(3, 2, vec![1.0, 2.0, 2.0, 4.0, -1.0, -2.0])?;
    assert!(matches!(
        rank1_3x2.left_null_vector(),
        Err(MicrostructError::DegenerateData { .. })
    ));
    let ill_3x2 = Matrix::from_row_major(3, 2, vec![1.0, 1.0 + 1e-7, 1.0, 1.0, 0.0, 1e-7])?;
    let v = ill_3x2.left_null_vector()?;
    let vt_a = ill_3x2.transpose().matvec(&v)?;
    assert!(vt_a[0].abs() < 1e-13 && vt_a[1].abs() < 1e-13);
    assert!((dot(&v, &v)? - 1.0).abs() < 1e-14);
    Ok(())
}

#[test]
fn audit_json_f64_full_roundtrip_precision() -> Result<()> {
    let vals = [
        PI,
        SQRT_2,
        LN_2,
        1.0 / 3.0,
        -1.234_567_890_123_456_7e-9,
        9.876_543_210_987_654e9,
    ];
    for &x in &vals {
        let s = format_json_f64(x);
        let parsed = s.parse::<f64>().map_err(|e| MicrostructError::ParseError {
            line: 0,
            detail: e.to_string(),
        })?;
        assert!(
            (parsed - x).abs() <= 2.0 * f64::EPSILON * x.abs(),
            "JSON roundtrip lost precision for {x}: formatted '{s}' -> {parsed}"
        );
    }
    Ok(())
}

#[test]
fn audit_student_t_large_df_and_jacobi_extreme_scale_and_invert_spd_and_rk_jitter() -> Result<()> {
    // 1. Student-t CDF at large df (no ln_gamma cancellation, no slow CF stall).
    for &df in &[500.0_f64, 1e5, 1e8, 1e12] {
        for &t in &[-3.0_f64, -1.5, 0.5, 2.0, 4.0] {
            let val = student_t_cdf(t, df)?;
            let phi = norm_pdf(t)?;
            let big_phi = norm_cdf(t)?;
            let t2 = t * t;
            let asymp = big_phi - phi * (t * (t2 + 1.0) / (4.0 * df));
            let tol = if df >= 1e5 { 1e-10 } else { 1e-6 };
            assert!(
                (val - asymp).abs() < tol,
                "df={df:e} t={t}: got={val:.17e}, asymp={asymp:.17e}"
            );
            assert!((val + student_t_cdf(-t, df)? - 1.0).abs() < 1e-14);
        }
    }

    // 2. Jacobi symmetric eigendecomposition at 1e200 and 1e-200 scales (no frob_sq overflow/underflow).
    for &scale in &[1e-200_f64, 1e200] {
        let m = Matrix::from_row_major(
            2,
            2,
            vec![2.0 * scale, 1.0 * scale, 1.0 * scale, 2.0 * scale],
        )?;
        let eig = m.jacobi_symmetric_eigen(100, 1e-14)?;
        assert!(
            (eig.eigenvalues[0] - 3.0 * scale).abs() <= 1e-12 * scale,
            "scale={scale:e}: lam0={:e}",
            eig.eigenvalues[0]
        );
        assert!(
            (eig.eigenvalues[1] - 1.0 * scale).abs() <= 1e-12 * scale,
            "scale={scale:e}: lam1={:e}",
            eig.eigenvalues[1]
        );
        // Eigenvectors must be (±1/sqrt(2), ±1/sqrt(2)), NOT identity!
        assert!(
            (eig.eigenvectors.get(0, 0)?.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-13
        );
        assert!(
            (eig.eigenvectors.get(1, 0)?.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-13
        );
    }

    // 3. Matrix::invert_spd handles multi-scale SPD matrices (diag ratio 1e16) cleanly and symmetrically.
    let multi_scale = Matrix::from_row_major(2, 2, vec![1e8, 0.0, 0.0, 1e-8])?;
    let inv_spd = multi_scale.invert_spd()?;
    assert!((inv_spd.get(0, 0)? - 1e-8).abs() < 1e-22);
    assert!((inv_spd.get(1, 1)? - 1e8).abs() < 1e-6);
    assert_eq!(inv_spd.get(0, 1)?, inv_spd.get(1, 0)?);

    // 4. Realized kernel endpoint jittering must work identically via returns AND via log-prices.
    let lp = [
        4.60, 4.61, 4.595, 4.62, 4.615, 4.63, 4.625, 4.64, 4.635, 4.65,
    ];
    let rets: Vec<f64> = lp.windows(2).map(|w| w[1] - w[0]).collect();
    let cfg_jit = RealizedKernelConfig {
        kernel: KernelType::Parzen,
        bandwidth_mode: BandwidthMode::Fixed(2.0),
        jitter_endpoints: 3,
    };
    let rk_from_lp = estimate_realized_kernel_from_log_prices(&lp, &cfg_jit)?;
    let rk_from_ret = estimate_realized_kernel(&rets, &cfg_jit)?;
    assert_eq!(rk_from_lp.n_returns, rk_from_ret.n_returns);
    assert!(
        (rk_from_lp.realized_kernel - rk_from_ret.realized_kernel).abs() < 1e-14,
        "RK jitter mismatch: from_lp={} vs from_ret={}",
        rk_from_lp.realized_kernel,
        rk_from_ret.realized_kernel
    );
    assert!((rk_from_lp.realized_variance - rk_from_ret.realized_variance).abs() < 1e-14);
    Ok(())
}
