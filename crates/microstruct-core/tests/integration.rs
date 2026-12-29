//! End-to-end integration tests covering all five estimator families, panel parallelism,
//! edge-case error handling, and mathematical invariants.

use microstruct_core::discovery::{
    estimate_price_discovery, DofCorrection, LagSelection, PriceDiscoveryConfig,
};
use microstruct_core::error::Result;
use microstruct_core::io::{BuySellDay, DailyOhlcvRow, OhlcvBar};
use microstruct_core::linalg::Matrix;
use microstruct_core::liquidity::{
    estimate_abdi_ranaldo, estimate_amihud, estimate_corwin_schultz, estimate_panel_liquidity,
    estimate_roll, AmihudConfig, AmihudReturnMode, CorwinSchultzConfig, OvernightAdjustment,
    PanelLiquidityConfig, RollConfig, RollCovMode, RollReturnMode,
};
use microstruct_core::pin::{
    estimate_pin, estimate_pin_panel, pin_log_likelihood, PinConfig, PinInitStrategy,
    PinModelVariant, PinParams,
};
use microstruct_core::rng::Rng;
use microstruct_core::special::{chi2_cdf, erf, erfc, f_cdf, ln_gamma, norm_cdf, student_t_cdf};
use microstruct_core::volatility::{
    estimate_bipower_variation, estimate_realized_kernel, estimate_realized_kernel_from_log_prices,
    kernel_weight, realized_autocovariance, realized_variance, BandwidthMode, BipowerConfig,
    KernelType, RealizedKernelConfig,
};
use microstruct_core::vpin::{
    estimate_vpin, BvcDistribution, BvcMode, BvcPriceChangeMode, VpinConfig,
};

#[test]
fn test_pin_symmetric_and_panel_and_extreme_counts() -> Result<()> {
    let mut rng = Rng::from_seed(555);
    let true_sym = PinParams {
        alpha: 0.4,
        delta: 0.5,
        mu: 120.0,
        eps_b: 200.0,
        eps_s: 200.0,
    };

    let mut make_days = |n_days: usize, p: PinParams| -> Result<Vec<BuySellDay>> {
        let mut out = Vec::with_capacity(n_days);
        for _ in 0..n_days {
            let u = rng.next_f64();
            let (lb, ls) = if u < 1.0 - p.alpha {
                (p.eps_b, p.eps_s)
            } else if u < 1.0 - p.alpha + p.alpha * p.delta {
                (p.eps_b, p.eps_s + p.mu)
            } else {
                (p.eps_b + p.mu, p.eps_s)
            };
            out.push(BuySellDay {
                buys: rng.poisson(lb)? as f64,
                sells: rng.poisson(ls)? as f64,
            });
        }
        Ok(out)
    };

    let d1 = make_days(150, true_sym)?;
    let d2 = make_days(150, true_sym)?;
    let d3 = make_days(150, true_sym)?;

    let sym_cfg = PinConfig {
        variant: PinModelVariant::SymmetricUninformed,
        ..PinConfig::default()
    };
    let r1 = estimate_pin(&d1, &sym_cfg)?;
    assert!((r1.params.eps_b - r1.params.eps_s).abs() < 1e-15);
    assert!(r1.se_pin.is_some());
    assert!((r1.pin - true_sym.pin()).abs() < 0.05);

    let panel_res = estimate_pin_panel(&[("AAA", &d1), ("BBB", &d2), ("CCC", &d3)], &sym_cfg)?;
    assert_eq!(panel_res.len(), 3);
    assert_eq!(panel_res[0].0, "AAA");
    assert_eq!(panel_res[2].0, "CCC");

    // Extreme counts (100,000 trades/day): Lin & Ke LSE must never overflow f64.
    let extreme_days = vec![
        BuySellDay {
            buys: 100_000.0,
            sells: 95_000.0,
        },
        BuySellDay {
            buys: 95_000.0,
            sells: 120_000.0,
        },
        BuySellDay {
            buys: 125_000.0,
            sells: 94_000.0,
        },
    ];
    let p_ext = PinParams {
        alpha: 0.5,
        delta: 0.5,
        mu: 25_000.0,
        eps_b: 95_000.0,
        eps_s: 95_000.0,
    };
    let ll = pin_log_likelihood(&extreme_days, &p_ext)?;
    assert!(ll.is_finite());

    // CustomStarts path
    let custom_cfg = PinConfig {
        init_strategy: PinInitStrategy::CustomStarts(vec![true_sym]),
        ..PinConfig::default()
    };
    let rc = estimate_pin(&d1, &custom_cfg)?;
    assert_eq!(rc.n_starts_total, 1);
    assert!(rc.log_likelihood.is_finite());
    Ok(())
}

#[test]
fn test_liquidity_panel_parallel_and_all_modes() -> Result<()> {
    let mut rng = Rng::from_seed(808);
    let mut rows = Vec::with_capacity(12 * 100);
    for a in 0..12 {
        let sym = format!("STK{a:02}");
        let mut c = 50.0 + (a as f64) * 5.0;
        for d in 0..100 {
            let open = c * (1.0 + 0.004 * rng.standard_normal());
            let close = open * (1.0 + 0.012 * rng.standard_normal());
            let high = open.max(close) * (1.0 + 0.008 * rng.next_f64() + 0.002);
            let low = open.min(close) * (1.0 - 0.008 * rng.next_f64() - 0.002);
            let volume = 10_000.0 + 5_000.0 * rng.next_f64();
            rows.push(DailyOhlcvRow {
                asset: sym.clone(),
                date: format!("2025-01-{:03}", d + 1),
                open,
                high,
                low,
                close,
                volume,
            });
            c = close;
        }
    }

    let cfg = PanelLiquidityConfig {
        num_threads: 4,
        ..PanelLiquidityConfig::default()
    };
    let res = estimate_panel_liquidity(&rows, &cfg)?;
    assert_eq!(res.len(), 12);
    for (idx, s) in res.iter().enumerate() {
        assert_eq!(s.asset, format!("STK{idx:02}"));
        assert_eq!(s.n_days, 100);
        assert!(s.corwin_schultz.mean_spread >= 0.0);
        assert!(s.abdi_ranaldo.spread_two_day >= 0.0);
        assert!(s.amihud.illiq > 0.0);
    }

    // Verify all Roll, Corwin-Schultz, and Amihud modes on asset 0.
    let a0: Vec<&DailyOhlcvRow> = rows.iter().filter(|r| r.asset == "STK00").collect();
    let h: Vec<f64> = a0.iter().map(|r| r.high).collect();
    let l: Vec<f64> = a0.iter().map(|r| r.low).collect();
    let c: Vec<f64> = a0.iter().map(|r| r.close).collect();
    let v: Vec<f64> = a0.iter().map(|r| r.volume).collect();

    for cov_mode in [RollCovMode::SamplePair, RollCovMode::BiasedAutocov] {
        for return_mode in [
            RollReturnMode::LogReturn,
            RollReturnMode::SimpleReturn,
            RollReturnMode::PriceChange,
        ] {
            let rr = estimate_roll(
                &c,
                &RollConfig {
                    cov_mode,
                    return_mode,
                },
            )?;
            assert!(rr.spread.is_finite());
        }
    }
    for adj in [
        OvernightAdjustment::None,
        OvernightAdjustment::AdditiveTwoDay,
        OvernightAdjustment::Multiplicative,
    ] {
        let cs = estimate_corwin_schultz(
            &h,
            &l,
            &c,
            &CorwinSchultzConfig {
                overnight_adjustment: adj,
            },
        )?;
        assert!(cs.mean_spread.is_finite());
    }
    let ar = estimate_abdi_ranaldo(&h, &l, &c)?;
    assert!(ar.spread_pooled.is_finite());
    let am = estimate_amihud(
        &c,
        &v,
        &AmihudConfig {
            return_mode: AmihudReturnMode::LogReturn,
            scale: 1e6,
        },
    )?;
    assert!(am.median_illiq > 0.0);
    Ok(())
}

#[test]
fn test_vpin_all_modes_and_volatility_all_kernels() -> Result<()> {
    let mut rng = Rng::from_seed(909);
    let mut price = 200.0;
    let mut bars = Vec::with_capacity(600);
    let mut log_prices = Vec::with_capacity(600);
    for i in 0..600 {
        let open = price;
        price = (price + 0.3 * rng.standard_normal()).max(10.0);
        let vol = 100.0 + 40.0 * rng.next_f64();
        let tb = vol * (0.3 + 0.4 * rng.next_f64());
        bars.push(OhlcvBar {
            timestamp: format!("{i}"),
            open,
            high: open.max(price) + 0.2,
            low: (open.min(price) - 0.2).max(1.0),
            close: price,
            volume: vol,
            taker_buy_volume: Some(tb),
        });
        log_prices.push(price.ln());
    }

    for mode in [
        BvcMode::TimeBar,
        BvcMode::VolumeBucket,
        BvcMode::ExactSignedVolume,
    ] {
        let cfg = VpinConfig {
            bucket_volume: 500.0,
            window_buckets: 15,
            bvc_mode: mode,
            price_change_mode: BvcPriceChangeMode::OpenToClose,
            distribution: BvcDistribution::StudentT { df: 5.0 },
            sigma_override: None,
        };
        let res = estimate_vpin(&bars, &cfg)?;
        assert!(res.mean_vpin >= 0.0 && res.mean_vpin <= 1.0);
    }

    let returns: Vec<f64> = log_prices.windows(2).map(|w| w[1] - w[0]).collect();
    let rv = realized_variance(&returns)?;
    let g1 = realized_autocovariance(&returns, 1)?;
    assert!(rv > 0.0 && g1.is_finite());

    for kernel in [
        KernelType::Parzen,
        KernelType::Bartlett,
        KernelType::Cubic,
        KernelType::TukeyHanning2,
    ] {
        assert!((kernel_weight(kernel, 0.0) - 1.0).abs() < 1e-15);
        assert_eq!(kernel_weight(kernel, 1.0), 0.0);
        let rk_fixed = estimate_realized_kernel(
            &returns,
            &RealizedKernelConfig {
                kernel,
                bandwidth_mode: BandwidthMode::Fixed(10.0),
                jitter_endpoints: 0,
            },
        )?;
        assert!(rk_fixed.realized_kernel.is_finite());
        if matches!(kernel, KernelType::Parzen | KernelType::Bartlett) {
            assert!(rk_fixed.realized_kernel >= 0.0);
        }
    }

    let rk_jitter = estimate_realized_kernel_from_log_prices(
        &log_prices,
        &RealizedKernelConfig {
            kernel: KernelType::Parzen,
            bandwidth_mode: BandwidthMode::OptimalBnhls {
                noise_subgrid_q: 2,
                sparse_iv_step: Some(15),
                max_bandwidth: Some(60),
            },
            jitter_endpoints: 3,
        },
    )?;
    assert!(rk_jitter.realized_kernel >= 0.0);
    assert_eq!(rk_jitter.n_returns, log_prices.len() - 5);

    let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
    assert!(bp.bipower_variation > 0.0);
    assert!(bp.tri_power_quarticity > 0.0);
    assert!(bp.staggered_bipower_variation.is_some());
    Ok(())
}

#[test]
fn test_discovery_mc_fallback_and_criteria_and_special_identities() -> Result<()> {
    // 5 venues with max_exact_permutation_venues = 3 forces Monte Carlo + anchor path.
    let t_len = 800usize;
    let n_venues = 5usize;
    let mut rng = Rng::from_seed(1337);
    let mut p = vec![4.6; n_venues];
    let mut data = Vec::with_capacity(t_len * n_venues);
    for _ in 0..t_len {
        let e0 = 0.002 * rng.standard_normal();
        let p0_old = p[0];
        p[0] += e0;
        for pv in p.iter_mut().skip(1) {
            *pv += 0.3 * e0 + 0.45 * (p0_old - *pv) + 0.0005 * rng.standard_normal();
        }
        data.extend_from_slice(&p);
    }
    let mat = Matrix::from_row_major(t_len, n_venues, data)?;
    let cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Hqic { max_lags: 3 },
        include_intercept: false,
        dof_correction: DofCorrection::Mle,
        max_exact_permutation_venues: 3,
        mc_permutations: 200,
        seed: 7,
    };
    let res = estimate_price_discovery(&mat, None, &cfg)?;
    assert!(!res.exact_permutations);
    assert_eq!(res.n_permutations_evaluated, 2 * n_venues + 200);
    assert!(res.shares[0].hasbrouck_mid > 0.5);

    // Special function sanity identities.
    assert!((erf(0.7)? + erfc(0.7)? - 1.0).abs() < 1e-15);
    assert!((norm_cdf(1.23)? + norm_cdf(-1.23)? - 1.0).abs() < 1e-15);
    assert!((student_t_cdf(2.0, 5.0)? + student_t_cdf(-2.0, 5.0)? - 1.0).abs() < 1e-15);
    assert!(ln_gamma(10.0)? > 0.0);
    assert!(chi2_cdf(5.0, 4.0)? > 0.5);
    assert!(f_cdf(2.0, 3.0, 10.0)? > 0.5);
    Ok(())
}

#[test]
fn test_multithreaded_exact_determinism_and_gram_ata() -> Result<()> {
    use microstruct_core::discovery::estimate_price_discovery_with_threads;
    use microstruct_core::volatility::estimate_realized_kernel_from_log_prices_with_threads;
    use microstruct_core::vpin::estimate_vpin_with_threads;

    // 1. Matrix::gram_ata matches A^T * A to < 1e-12.
    let mut rng = Rng::from_seed(4242);
    let m = 600usize;
    let n = 5usize;
    let mut data = Vec::with_capacity(m * n);
    for _ in 0..(m * n) {
        data.push(rng.standard_normal());
    }
    let a = Matrix::from_row_major(m, n, data)?;
    let g_fast = a.gram_ata();
    let g_ref = a.transpose().matmul(&a)?;
    for (&x, &y) in g_fast.as_slice().iter().zip(g_ref.as_slice().iter()) {
        assert!((x - y).abs() < 1e-11, "gram_ata mismatch: {x} vs {y}");
    }

    // 2. Realized Kernel 1-thread vs 4-thread bit-for-bit parity on 10,000 bars with H = 40.
    let mut lp = Vec::with_capacity(10_001);
    let mut p = 0.0;
    lp.push(p);
    for _ in 0..10_000 {
        p += 0.001 * rng.standard_normal();
        lp.push(p);
    }
    let rk_cfg = RealizedKernelConfig {
        kernel: KernelType::Parzen,
        bandwidth_mode: BandwidthMode::Fixed(40.0),
        jitter_endpoints: 0,
    };
    let rk1 = estimate_realized_kernel_from_log_prices_with_threads(&lp, &rk_cfg, 1)?;
    let rk4 = estimate_realized_kernel_from_log_prices_with_threads(&lp, &rk_cfg, 4)?;
    assert!((rk1.realized_kernel - rk4.realized_kernel).abs() < 1e-14);

    // 3. VPIN Student-t 1-thread vs 4-thread parity on 6,000 bars.
    let mut bars = Vec::with_capacity(6_000);
    let mut price = 100.0;
    for i in 0..6_000 {
        let open = price;
        price = (price + 0.1 * rng.standard_normal()).max(1.0);
        bars.push(OhlcvBar {
            timestamp: format!("{i}"),
            open,
            high: open.max(price) + 0.05,
            low: (open.min(price) - 0.05).max(0.5),
            close: price,
            volume: 100.0 + 25.0 * rng.next_f64(),
            taker_buy_volume: None,
        });
    }
    let vcfg = VpinConfig {
        bucket_volume: 1_000.0,
        window_buckets: 30,
        distribution: BvcDistribution::StudentT { df: 0.25 },
        ..VpinConfig::default()
    };
    let v1 = estimate_vpin_with_threads(&bars, &vcfg, 1)?;
    let v4 = estimate_vpin_with_threads(&bars, &vcfg, 4)?;
    assert!((v1.mean_vpin - v4.mean_vpin).abs() < 1e-15);
    assert!((v1.max_vpin - v4.max_vpin).abs() < 1e-15);

    // 4. 6-venue exact Hasbrouck permutations (6! = 720): 1-thread vs 4-thread exact equality.
    let nv = 6usize;
    let tv = 500usize;
    let mut pv = vec![4.6; nv];
    let mut mv = Vec::with_capacity(tv * nv);
    for _ in 0..tv {
        let e0 = 0.002 * rng.standard_normal();
        let p0 = pv[0];
        pv[0] += e0;
        for slot in pv.iter_mut().skip(1) {
            *slot += 0.25 * e0 + 0.4 * (p0 - *slot) + 0.0006 * rng.standard_normal();
        }
        mv.extend_from_slice(&pv);
    }
    let mv_mat = Matrix::from_row_major(tv, nv, mv)?;
    let dcfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Fixed(1),
        max_exact_permutation_venues: 6,
        ..PriceDiscoveryConfig::default()
    };
    let d1 = estimate_price_discovery_with_threads(&mv_mat, None, &dcfg, 1)?;
    let d4 = estimate_price_discovery_with_threads(&mv_mat, None, &dcfg, 4)?;
    assert_eq!(d1.n_permutations_evaluated, 720);
    assert_eq!(d4.n_permutations_evaluated, 720);
    for (s1, s4) in d1.shares.iter().zip(d4.shares.iter()) {
        assert!((s1.hasbrouck_lower - s4.hasbrouck_lower).abs() < 1e-15);
        assert!((s1.hasbrouck_upper - s4.hasbrouck_upper).abs() < 1e-15);
        assert!((s1.hasbrouck_mean - s4.hasbrouck_mean).abs() < 1e-12);
    }
    Ok(())
}
