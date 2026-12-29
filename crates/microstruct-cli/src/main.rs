//! Zero-dependency production command-line interface for `microstruct-rs`.

#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use microstruct_core::discovery::{
    estimate_price_discovery_compact_with_threads, estimate_price_discovery_with_threads,
    DofCorrection, LagSelection, PriceDiscoveryConfig, PriceDiscoveryResult,
};
use microstruct_core::error::{MicrostructError, Result};
use microstruct_core::io::{
    format_json_f64, format_json_f64_array, read_buy_sell_csv, read_daily_panel_csv,
    read_flexible_csv, read_flexible_csv_soa, read_multi_venue_csv, read_ohlcv_csv,
    write_json_file, BuySellDay, FlexibleDataset, FlexibleSoaDataset, JsonObject, OhlcvBar,
    OhlcvSoa,
};
use microstruct_core::linalg::Matrix;
use microstruct_core::liquidity::{
    estimate_abdi_ranaldo, estimate_amihud, estimate_asset_liquidity,
    estimate_asset_liquidity_scalars_with_threads, estimate_corwin_schultz,
    estimate_panel_liquidity, estimate_panel_liquidity_soa, estimate_roll, AmihudConfig,
    AssetLiquidityScalars, AssetLiquiditySummary, CorwinSchultzConfig, OvernightAdjustment,
    PanelLiquidityConfig, RollConfig, RollCovMode,
};
use microstruct_core::pin::{
    estimate_pin, estimate_pin_panel, PinConfig, PinModelVariant, PinParams, PinResult,
};
use microstruct_core::rng::Rng;
use microstruct_core::special::{sum_unrolled4_compensated, welford_mean_var};
use microstruct_core::volatility::{
    estimate_bipower_variation, estimate_bipower_variation_with_threads,
    estimate_realized_kernel_from_log_prices_with_threads,
    estimate_realized_kernel_with_precomputed_returns, realized_autocovariance, BandwidthMode,
    BipowerConfig, BipowerResult, KernelType, RealizedKernelConfig, RealizedKernelResult,
};
use microstruct_core::vpin::{
    estimate_vpin_from_soa_with_threads, estimate_vpin_with_threads, BvcDistribution, BvcMode,
    BvcPriceChangeMode, VpinConfig, VpinResult,
};

const USAGE: &str = "\
microstruct 0.1.0 — Pure base-Rust market microstructure econometrics

USAGE:
    microstruct <COMMAND> [OPTIONS]

COMMANDS:
    estimate    Run applicable microstructure estimators on any supported CSV
                Options: --input <CSV> [--output <JSON>] [--threads N]
                         [--estimator auto|pin|vpin|liquidity|discovery|volatility]
                         [--lags K] [--bucket-volume V] [--window N] [--bandwidth H]
    parity      Run full-precision parity suite on a parity CSV and write JSON
                Options: --input <CSV> [--output <JSON>] [--threads N]
                         [--lags K] [--bucket-volume V] [--window N] [--bandwidth H]
    bench       Run cold + warm end-to-end timing benchmark on CSV data
                Options: --input <CSV> [--runs 3] [--threads N] [--output <JSON>]
                         [--estimator auto|pin|vpin|liquidity|discovery|volatility]
    demo        Run self-contained synthetic demonstration across all 5 estimator families
                Options: [--threads N] [--json]
    pin         Estimate EKOP (1996) / Yan-Zhang (2012) PIN via multi-start MLE
                Options: --input <CSV> [--output <JSON>] [--symmetric] [--threads N] [--no-se]
    vpin        Estimate ELO (2012) VPIN order-flow toxicity with BVC
                Options: --input <CSV> [--output <JSON>] [--bucket-volume V] [--window N]
                         [--df NU] [--mode time-bar|volume-bucket|exact] [--open-to-close]
                         [--threads N]
    liquidity   Estimate Roll (1984), Corwin-Schultz (2012), Abdi-Ranaldo (2017) & Amihud (2002)
                Options: --input <CSV> [--output <JSON>] [--panel]
                         [--overnight none|additive|multiplicative] [--threads N]
    discovery   Estimate Hasbrouck (1995) Information Shares & Gonzalo-Granger (1995) VECM shares
                Options: --input <CSV> [--output <JSON>]
                         [--lags K | --bic KMAX | --aic KMAX | --hqic KMAX]
                         [--no-intercept] [--mle-dof] [--threads N]
    volatility  Estimate BNHLS (2008/2009) Parzen Realized Kernel & Bipower Variation
                Options: --input <CSV> [--output <JSON>] [--kernel parzen|bartlett|cubic|th2]
                         [--bandwidth H] [--jitter M] [--threads N]
    version     Print version information
    help        Print this usage message";

fn get_opt<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| MicrostructError::InvalidInput {
                    context: "cli",
                    detail: format!("flag '{flag}' requires a value"),
                })?;
            return Ok(Some(val.as_str()));
        }
        if let Some(rest) = args[i].strip_prefix(&prefix) {
            return Ok(Some(rest));
        }
    }
    Ok(None)
}

fn require_opt<'a>(args: &'a [String], flag: &str) -> Result<&'a str> {
    get_opt(args, flag)?.ok_or_else(|| MicrostructError::InvalidInput {
        context: "cli",
        detail: format!("missing required option '{flag}'"),
    })
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|_| MicrostructError::InvalidInput {
            context: "cli",
            detail: format!("invalid integer for {flag}: '{raw}'"),
        })
}

fn parse_f64(raw: &str, flag: &str) -> Result<f64> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| MicrostructError::InvalidInput {
            context: "cli",
            detail: format!("invalid float for {flag}: '{raw}'"),
        })?;
    if !v.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "cli",
            index: None,
        });
    }
    Ok(v)
}

fn resolve_threads(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        requested
    }
    .max(1)
}

fn emit_json(args: &[String], payload: &str) -> Result<()> {
    if let Some(out_path) = get_opt(args, "--output")? {
        write_json_file(Path::new(out_path), payload)?;
    }
    println!("{payload}");
    Ok(())
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn summary_stats_json(values: &[f64]) -> String {
    let mut obj = JsonObject::new();
    if values.is_empty() {
        obj.field_usize("count", 0);
        return obj.to_compact_json();
    }
    let n = values.len();
    let mean = sum_unrolled4_compensated(values) / (n as f64);
    let std = if n >= 2 {
        welford_mean_var(values, 1)
            .map(|(_, v)| v.sqrt())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    obj.field_usize("count", n)
        .field_f64("mean", mean)
        .field_f64("median", median_f64(values))
        .field_f64("std", std)
        .field_f64("min", min_v)
        .field_f64("max", max_v);
    obj.to_compact_json()
}

fn pin_result_to_json(res: &PinResult) -> JsonObject {
    let mut obj = JsonObject::new();
    obj.field_f64("pin", res.pin)
        .field_opt_f64("se_pin", res.se_pin)
        .field_f64("alpha", res.params.alpha)
        .field_f64("delta", res.params.delta)
        .field_f64("mu", res.params.mu)
        .field_f64("eps_b", res.params.eps_b)
        .field_f64("eps_s", res.params.eps_s);
    if let Some(se) = res.se_params {
        obj.field_raw("se_params", format_json_f64_array(&se));
    } else {
        obj.field_raw("se_params", "null".to_string());
    }
    obj.field_f64("log_likelihood", res.log_likelihood)
        .field_f64("kernel_log_likelihood", res.kernel_log_likelihood)
        .field_f64("aic", res.aic)
        .field_f64("bic", res.bic)
        .field_usize("n_days", res.n_days)
        .field_usize("n_starts_total", res.n_starts_total)
        .field_usize("n_starts_feasible", res.n_starts_feasible)
        .field_usize("n_starts_converged", res.n_starts_converged)
        .field_usize("best_iterations", res.best_iterations)
        .field_bool("at_boundary", res.at_boundary);
    obj
}

fn vpin_result_to_json(res: &VpinResult) -> JsonObject {
    let mut obj = JsonObject::new();
    obj.field_f64("bucket_volume", res.bucket_volume)
        .field_usize("window_buckets", res.window_buckets)
        .field_f64("sigma_dp", res.sigma_dp)
        .field_usize("n_bars_processed", res.n_bars_processed)
        .field_usize("n_buckets_completed", res.n_buckets_completed)
        .field_f64("trailing_volume_discarded", res.trailing_volume_discarded)
        .field_usize("n_vpin_obs", res.series.len())
        .field_f64("mean_vpin", res.mean_vpin)
        .field_f64("std_vpin", res.std_vpin)
        .field_f64("min_vpin", res.min_vpin)
        .field_f64("max_vpin", res.max_vpin)
        .field_opt_f64("first_vpin", res.series.first().map(|s| s.vpin))
        .field_opt_f64("last_vpin", res.series.last().map(|s| s.vpin))
        .field_opt_f64(
            "last_cdf_full",
            res.series.last().map(|s| s.cdf_full_sample),
        )
        .field_opt_f64(
            "last_cdf_expanding",
            res.series.last().map(|s| s.cdf_expanding),
        );
    obj
}

fn discovery_result_to_json(res: &PriceDiscoveryResult, include_matrices: bool) -> JsonObject {
    let mut venues_json = Vec::with_capacity(res.shares.len());
    for s in &res.shares {
        let mut v = JsonObject::new();
        v.field_usize("venue_index", s.venue_index)
            .field_str("venue", &s.venue_name)
            .field_f64("hasbrouck_lower", s.hasbrouck_lower)
            .field_f64("hasbrouck_upper", s.hasbrouck_upper)
            .field_f64("hasbrouck_mid", s.hasbrouck_mid)
            .field_f64("hasbrouck_mean", s.hasbrouck_mean)
            .field_f64("hasbrouck_first_pos", s.hasbrouck_first_pos)
            .field_f64("hasbrouck_last_pos", s.hasbrouck_last_pos)
            .field_f64("gonzalo_granger", s.gonzalo_granger)
            .field_f64("modified_is", s.modified_is);
        venues_json.push(v.to_compact_json());
    }
    let mut obj = JsonObject::new();
    obj.field_usize("n_venues", res.vecm.n_venues)
        .field_usize("lags", res.vecm.lags)
        .field_usize("t_eff", res.vecm.t_eff)
        .field_usize("n_regressors", res.vecm.n_regressors)
        .field_f64("permanent_variance", res.permanent_variance)
        .field_f64("aic", res.vecm.aic)
        .field_f64("bic", res.vecm.bic)
        .field_f64("hqic", res.vecm.hqic)
        .field_bool("exact_permutations", res.exact_permutations)
        .field_usize("n_permutations_evaluated", res.n_permutations_evaluated)
        .field_raw("alpha_perp", format_json_f64_array(&res.alpha_perp))
        .field_raw("psi", format_json_f64_array(&res.psi));
    if include_matrices {
        obj.field_raw(
            "alpha_flat",
            format_json_f64_array(res.vecm.alpha.as_slice()),
        )
        .field_raw(
            "omega_flat",
            format_json_f64_array(res.vecm.omega.as_slice()),
        );
        if let Some(ref c) = res.vecm.intercept {
            obj.field_raw("intercept", format_json_f64_array(c));
        }
    }
    obj.field_raw("shares", format!("[{}]", venues_json.join(",")));
    obj
}

fn volatility_results_to_json(rk: &RealizedKernelResult, bp: &BipowerResult) -> JsonObject {
    let mut obj = JsonObject::new();
    obj.field_usize("n_returns", rk.n_returns)
        .field_f64("realized_variance", rk.realized_variance)
        .field_f64("realized_kernel", rk.realized_kernel)
        .field_f64("bandwidth", rk.bandwidth)
        .field_usize("max_lag_used", rk.max_lag_used)
        .field_opt_f64("noise_variance_est", rk.noise_variance_est)
        .field_opt_f64("preliminary_iv_est", rk.preliminary_iv_est)
        .field_opt_f64("xi_squared", rk.xi_squared)
        .field_f64("bipower_variation", bp.bipower_variation)
        .field_opt_f64(
            "staggered_bipower_variation",
            bp.staggered_bipower_variation,
        )
        .field_f64("tri_power_quarticity", bp.tri_power_quarticity)
        .field_f64("jump_variation", bp.jump_variation)
        .field_f64("continuous_variation", bp.continuous_variation)
        .field_f64("relative_jump", bp.relative_jump)
        .field_opt_f64("z_linear", bp.z_linear)
        .field_opt_f64("z_ratio", bp.z_ratio)
        .field_opt_f64("z_log_ratio", bp.z_log_ratio)
        .field_opt_f64("p_value_ratio", bp.p_value_ratio);
    obj
}

fn panel_liquidity_to_json(
    summaries: &[AssetLiquiditySummary],
    include_assets: bool,
) -> JsonObject {
    let roll_vals: Vec<f64> = summaries.iter().map(|s| s.roll.spread).collect();
    let cs_vals: Vec<f64> = summaries
        .iter()
        .map(|s| s.corwin_schultz.mean_spread)
        .collect();
    let ar2_vals: Vec<f64> = summaries
        .iter()
        .map(|s| s.abdi_ranaldo.spread_two_day)
        .collect();
    let arp_vals: Vec<f64> = summaries
        .iter()
        .map(|s| s.abdi_ranaldo.spread_pooled)
        .collect();
    let am_vals: Vec<f64> = summaries.iter().map(|s| s.amihud.illiq).collect();

    let mut obj = JsonObject::new();
    obj.field_usize("n_assets", summaries.len())
        .field_raw("roll_spread_summary", summary_stats_json(&roll_vals))
        .field_raw("corwin_schultz_summary", summary_stats_json(&cs_vals))
        .field_raw(
            "abdi_ranaldo_two_day_summary",
            summary_stats_json(&ar2_vals),
        )
        .field_raw("abdi_ranaldo_pooled_summary", summary_stats_json(&arp_vals))
        .field_raw("amihud_illiq_summary", summary_stats_json(&am_vals));

    if include_assets {
        let mut items = Vec::with_capacity(summaries.len());
        for s in summaries {
            let mut item = JsonObject::new();
            item.field_str("asset", &s.asset)
                .field_usize("n_days", s.n_days)
                .field_f64("roll_spread", s.roll.spread)
                .field_f64("roll_harris_signed", s.roll.harris_signed_spread)
                .field_f64("roll_autocov", s.roll.autocovariance)
                .field_f64("corwin_schultz_spread", s.corwin_schultz.mean_spread)
                .field_f64(
                    "corwin_schultz_untruncated",
                    s.corwin_schultz.mean_untruncated_spread,
                )
                .field_f64("corwin_schultz_vol", s.corwin_schultz.mean_volatility)
                .field_f64("abdi_ranaldo_two_day", s.abdi_ranaldo.spread_two_day)
                .field_f64("abdi_ranaldo_pooled", s.abdi_ranaldo.spread_pooled)
                .field_f64(
                    "abdi_ranaldo_mean_var_proxy",
                    s.abdi_ranaldo.mean_variance_proxy,
                )
                .field_f64("amihud_illiq", s.amihud.illiq)
                .field_f64("amihud_median", s.amihud.median_illiq)
                .field_usize("amihud_valid_days", s.amihud.n_valid_days);
            items.push(item.to_compact_json());
        }
        obj.field_raw("assets", format!("[{}]", items.join(",")));
    }
    obj
}

#[derive(Debug, Clone, Copy)]
struct UnifiedOptions {
    threads: usize,
    estimator: EstimatorFilter,
    lags: Option<usize>,
    bucket_volume: Option<f64>,
    window_buckets: Option<usize>,
    bandwidth: Option<f64>,
    parity_mode: bool,
    include_asset_details: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EstimatorFilter {
    Auto,
    Pin,
    Vpin,
    Liquidity,
    Discovery,
    Volatility,
}

fn parse_estimator_filter(raw: Option<&str>) -> Result<EstimatorFilter> {
    match raw {
        None | Some("auto") => Ok(EstimatorFilter::Auto),
        Some("pin") => Ok(EstimatorFilter::Pin),
        Some("vpin") => Ok(EstimatorFilter::Vpin),
        Some("liquidity") => Ok(EstimatorFilter::Liquidity),
        Some("discovery") => Ok(EstimatorFilter::Discovery),
        Some("volatility") => Ok(EstimatorFilter::Volatility),
        Some(other) => Err(MicrostructError::InvalidInput {
            context: "cli",
            detail: format!(
                "unknown --estimator '{other}' (expected auto|pin|vpin|liquidity|discovery|volatility)"
            ),
        }),
    }
}

fn run_single_ohlcv_suite(
    bars: &[OhlcvBar],
    has_volume: bool,
    has_taker_buy: bool,
    opts: &UnifiedOptions,
    out: &mut JsonObject,
) -> Result<()> {
    let n = bars.len();
    let mut highs = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    let mut closes = Vec::with_capacity(n);
    let mut volumes = Vec::with_capacity(n);
    let mut log_prices = Vec::with_capacity(n);
    let mut has_neg_vol = false;

    for b in bars {
        highs.push(b.high);
        lows.push(b.low);
        closes.push(b.close);
        volumes.push(b.volume);
        if b.close > 0.0 {
            log_prices.push(b.close.ln());
        }
        if b.volume < 0.0 {
            has_neg_vol = true;
        }
    }
    let total_vol = if has_neg_vol {
        let pos_vols: Vec<f64> = volumes.iter().map(|&v| v.max(0.0)).collect();
        sum_unrolled4_compensated(&pos_vols)
    } else {
        sum_unrolled4_compensated(&volumes)
    };

    let run_liq = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Liquidity
    );
    let run_vol = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Volatility
    );
    let run_vpin = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Vpin
    );

    if run_liq && n >= 4 {
        let roll = estimate_roll(&closes, &RollConfig::default())?;
        let cs = estimate_corwin_schultz(&highs, &lows, &closes, &CorwinSchultzConfig::default())?;
        let ar = estimate_abdi_ranaldo(&highs, &lows, &closes)?;
        let mut liq = JsonObject::new();
        liq.field_usize("n_obs", n)
            .field_f64("roll_spread", roll.spread)
            .field_f64("roll_harris_signed", roll.harris_signed_spread)
            .field_f64("roll_autocov", roll.autocovariance)
            .field_f64("corwin_schultz_spread", cs.mean_spread)
            .field_f64("corwin_schultz_untruncated", cs.mean_untruncated_spread)
            .field_f64("corwin_schultz_vol", cs.mean_volatility)
            .field_f64("corwin_schultz_frac_neg", cs.fraction_negative)
            .field_f64("abdi_ranaldo_two_day", ar.spread_two_day)
            .field_f64("abdi_ranaldo_pooled", ar.spread_pooled)
            .field_f64("abdi_ranaldo_mean_var_proxy", ar.mean_variance_proxy)
            .field_f64("abdi_ranaldo_frac_neg", ar.fraction_negative);

        if opts.parity_mode {
            let roll_biased = estimate_roll(
                &closes,
                &RollConfig {
                    cov_mode: RollCovMode::BiasedAutocov,
                    ..RollConfig::default()
                },
            )?;
            let cs_none = estimate_corwin_schultz(
                &highs,
                &lows,
                &closes,
                &CorwinSchultzConfig {
                    overnight_adjustment: OvernightAdjustment::None,
                },
            )?;
            liq.field_f64("roll_spread_biased", roll_biased.spread)
                .field_f64("roll_autocov_biased", roll_biased.autocovariance)
                .field_f64("corwin_schultz_no_overnight", cs_none.mean_spread);
        }

        if has_volume && total_vol > 0.0 {
            if let Ok(am) = estimate_amihud(&closes, &volumes, &AmihudConfig::default()) {
                liq.field_f64("amihud_illiq", am.illiq)
                    .field_f64("amihud_raw", am.raw_illiq)
                    .field_f64("amihud_median", am.median_illiq)
                    .field_usize("amihud_valid_days", am.n_valid_days)
                    .field_usize("amihud_zero_volume_days", am.n_zero_volume_days);
            }
        }
        out.field_raw("liquidity", liq.to_pretty_json());
    }

    if run_vol && log_prices.len() >= 4 {
        let mut rk_cfg = RealizedKernelConfig::default();
        if let Some(h) = opts.bandwidth {
            rk_cfg.bandwidth_mode = BandwidthMode::Fixed(h);
        }
        let rk = estimate_realized_kernel_from_log_prices_with_threads(
            &log_prices,
            &rk_cfg,
            opts.threads,
        )?;
        let mut returns = Vec::with_capacity(log_prices.len() - 1);
        for i in 1..log_prices.len() {
            returns.push(log_prices[i] - log_prices[i - 1]);
        }
        let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
        let mut vol = volatility_results_to_json(&rk, &bp);
        if opts.parity_mode {
            let lag1 = realized_autocovariance(&returns, 1)?;
            let rk_parzen_10 = estimate_realized_kernel_from_log_prices_with_threads(
                &log_prices,
                &RealizedKernelConfig {
                    kernel: KernelType::Parzen,
                    bandwidth_mode: BandwidthMode::Fixed(10.0),
                    jitter_endpoints: 0,
                },
                opts.threads,
            )?;
            let rk_bartlett_10 = estimate_realized_kernel_from_log_prices_with_threads(
                &log_prices,
                &RealizedKernelConfig {
                    kernel: KernelType::Bartlett,
                    bandwidth_mode: BandwidthMode::Fixed(10.0),
                    jitter_endpoints: 0,
                },
                opts.threads,
            )?;
            vol.field_f64("lag1_autocovariance", lag1)
                .field_f64("parzen_rk_h10", rk_parzen_10.realized_kernel)
                .field_f64("bartlett_rk_h10", rk_bartlett_10.realized_kernel);
        }
        out.field_raw("volatility", vol.to_pretty_json());
    }

    if run_vpin && has_volume && total_vol > 0.0 && n >= 10 {
        let bucket_volume = opts
            .bucket_volume
            .unwrap_or_else(|| (total_vol / 200.0).max(1e-6));
        let est_buckets = (total_vol / bucket_volume).floor() as usize;
        let window_buckets = opts
            .window_buckets
            .unwrap_or_else(|| est_buckets.clamp(1, 50));
        if est_buckets >= window_buckets && window_buckets >= 1 {
            let vcfg = VpinConfig {
                bucket_volume,
                window_buckets,
                distribution: BvcDistribution::Normal,
                price_change_mode: BvcPriceChangeMode::CloseToClose,
                bvc_mode: BvcMode::TimeBar,
                sigma_override: None,
            };
            match estimate_vpin_with_threads(bars, &vcfg, opts.threads) {
                Ok(v_norm) => {
                    let mut vobj = vpin_result_to_json(&v_norm);
                    if opts.parity_mode {
                        let vcfg_t = VpinConfig {
                            distribution: BvcDistribution::StudentT { df: 0.25 },
                            ..vcfg.clone()
                        };
                        if let Ok(v_t) = estimate_vpin_with_threads(bars, &vcfg_t, opts.threads) {
                            vobj.field_f64("student_t_df025_mean_vpin", v_t.mean_vpin)
                                .field_f64("student_t_df025_max_vpin", v_t.max_vpin);
                        }
                    }
                    if has_taker_buy {
                        let vcfg_exact = VpinConfig {
                            bvc_mode: BvcMode::ExactSignedVolume,
                            ..vcfg
                        };
                        if let Ok(v_ex) =
                            estimate_vpin_with_threads(bars, &vcfg_exact, opts.threads)
                        {
                            vobj.field_f64("exact_taker_mean_vpin", v_ex.mean_vpin)
                                .field_f64("exact_taker_max_vpin", v_ex.max_vpin);
                        }
                    }
                    out.field_raw("vpin", vobj.to_pretty_json());
                }
                Err(e) if opts.estimator == EstimatorFilter::Vpin => return Err(e),
                Err(_) => {}
            }
        }
    }

    Ok(())
}

fn execute_dataset_suite(ds: &FlexibleDataset, opts: &UnifiedOptions) -> Result<JsonObject> {
    let mut estimates = JsonObject::new();
    let mut ran_any = false;

    // 1. Single-asset OHLCV (intraday or daily)
    if !ds.single_ohlcv.is_empty()
        && matches!(
            opts.estimator,
            EstimatorFilter::Auto
                | EstimatorFilter::Liquidity
                | EstimatorFilter::Volatility
                | EstimatorFilter::Vpin
        )
    {
        run_single_ohlcv_suite(
            &ds.single_ohlcv,
            ds.has_volume,
            ds.has_taker_buy_volume,
            opts,
            &mut estimates,
        )?;
        ran_any = true;
    }

    // 2. Multi-asset daily OHLCV panel
    if !ds.panel_ohlcv.is_empty()
        && matches!(
            opts.estimator,
            EstimatorFilter::Auto | EstimatorFilter::Liquidity
        )
    {
        let pcfg = PanelLiquidityConfig {
            num_threads: opts.threads,
            ..PanelLiquidityConfig::default()
        };
        if ds.has_volume && ds.panel_ohlcv.iter().any(|r| r.volume > 0.0) {
            let summaries = estimate_panel_liquidity(&ds.panel_ohlcv, &pcfg)?;
            let panel_obj = panel_liquidity_to_json(&summaries, opts.include_asset_details);
            estimates.field_raw("panel_liquidity", panel_obj.to_pretty_json());
        } else {
            // Volume-less OHLC panel (e.g. CBOE VIX index family): compute Roll, CS, and AR per asset.
            let mut order: Vec<String> = Vec::new();
            let mut grouped: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
            let mut idx_map: std::collections::HashMap<&str, usize> =
                std::collections::HashMap::new();
            for row in &ds.panel_ohlcv {
                let idx = if let Some(&existing) = idx_map.get(row.asset.as_str()) {
                    existing
                } else {
                    let i = order.len();
                    order.push(row.asset.clone());
                    grouped.push((Vec::new(), Vec::new(), Vec::new()));
                    idx_map.insert(row.asset.as_str(), i);
                    i
                };
                grouped[idx].0.push(row.high);
                grouped[idx].1.push(row.low);
                grouped[idx].2.push(row.close);
            }
            let mut roll_vals = Vec::with_capacity(order.len());
            let mut cs_vals = Vec::with_capacity(order.len());
            let mut ar2_vals = Vec::with_capacity(order.len());
            let mut arp_vals = Vec::with_capacity(order.len());
            let mut items = Vec::new();
            for (sym, (h, l, c)) in order.iter().zip(grouped.iter()) {
                if c.len() < 4 {
                    continue;
                }
                let roll = estimate_roll(c, &pcfg.roll)?;
                let cs = estimate_corwin_schultz(h, l, c, &pcfg.corwin_schultz)?;
                let ar = estimate_abdi_ranaldo(h, l, c)?;
                roll_vals.push(roll.spread);
                cs_vals.push(cs.mean_spread);
                ar2_vals.push(ar.spread_two_day);
                arp_vals.push(ar.spread_pooled);
                if opts.include_asset_details {
                    let mut item = JsonObject::new();
                    item.field_str("asset", sym)
                        .field_usize("n_days", c.len())
                        .field_f64("roll_spread", roll.spread)
                        .field_f64("corwin_schultz_spread", cs.mean_spread)
                        .field_f64("abdi_ranaldo_two_day", ar.spread_two_day)
                        .field_f64("abdi_ranaldo_pooled", ar.spread_pooled);
                    items.push(item.to_compact_json());
                }
            }
            let mut panel_obj = JsonObject::new();
            panel_obj
                .field_usize("n_assets", roll_vals.len())
                .field_raw("roll_spread_summary", summary_stats_json(&roll_vals))
                .field_raw("corwin_schultz_summary", summary_stats_json(&cs_vals))
                .field_raw(
                    "abdi_ranaldo_two_day_summary",
                    summary_stats_json(&ar2_vals),
                )
                .field_raw("abdi_ranaldo_pooled_summary", summary_stats_json(&arp_vals));
            if opts.include_asset_details {
                panel_obj.field_raw("assets", format!("[{}]", items.join(",")));
            }
            estimates.field_raw("panel_liquidity", panel_obj.to_pretty_json());
        }
        ran_any = true;
    }

    // 3. Single-asset PIN buy/sell series
    if !ds.single_buy_sell.is_empty()
        && matches!(opts.estimator, EstimatorFilter::Auto | EstimatorFilter::Pin)
    {
        let pin_cfg = PinConfig {
            num_threads: opts.threads,
            ..PinConfig::default()
        };
        let pin_res = estimate_pin(&ds.single_buy_sell, &pin_cfg)?;
        estimates.field_raw("pin", pin_result_to_json(&pin_res).to_pretty_json());
        ran_any = true;
    }

    // 4. Multi-asset PIN panel
    if !ds.panel_buy_sell_ranges.is_empty()
        && matches!(opts.estimator, EstimatorFilter::Auto | EstimatorFilter::Pin)
    {
        let pin_cfg = PinConfig {
            num_threads: opts.threads,
            ..PinConfig::default()
        };
        let slices: Vec<(&str, &[BuySellDay])> = ds
            .panel_buy_sell_ranges
            .iter()
            .map(|r| (r.asset.as_str(), &ds.panel_buy_sell_flat[r.start..r.end]))
            .collect();
        let panel_pin = estimate_pin_panel(&slices, &pin_cfg)?;
        let pin_vals: Vec<f64> = panel_pin.iter().map(|(_, r)| r.pin).collect();
        let ll_vals: Vec<f64> = panel_pin.iter().map(|(_, r)| r.log_likelihood).collect();
        let mut pp = JsonObject::new();
        pp.field_usize("n_assets", panel_pin.len())
            .field_raw("pin_summary", summary_stats_json(&pin_vals))
            .field_raw("log_likelihood_summary", summary_stats_json(&ll_vals));
        if opts.include_asset_details {
            let mut items = Vec::with_capacity(panel_pin.len());
            for (sym, r) in &panel_pin {
                let mut item = pin_result_to_json(r);
                item.field_str("asset", sym);
                items.push(item.to_compact_json());
            }
            pp.field_raw("assets", format!("[{}]", items.join(",")));
        }
        estimates.field_raw("panel_pin", pp.to_pretty_json());
        ran_any = true;
    }

    // 5. Synchronous multi-venue prices (Hasbrouck IS & Gonzalo-Granger VECM)
    if let Some(ref mv) = ds.multi_venue {
        if matches!(
            opts.estimator,
            EstimatorFilter::Auto | EstimatorFilter::Discovery
        ) {
            let mut dcfg = PriceDiscoveryConfig::default();
            if let Some(k) = opts.lags {
                dcfg.lag_selection = LagSelection::Fixed(k);
            }
            let disc = estimate_price_discovery_compact_with_threads(
                &mv.prices,
                Some(&mv.venue_names),
                &dcfg,
                opts.threads,
            )?;
            estimates.field_raw(
                "discovery",
                discovery_result_to_json(&disc, opts.parity_mode).to_pretty_json(),
            );
            ran_any = true;
        }
    }

    // 6. Close-only fallback series
    if ds.single_ohlcv.is_empty() && ds.panel_ohlcv.is_empty() && ds.single_close.len() >= 4 {
        let mut log_prices = Vec::with_capacity(ds.single_close.len());
        let mut all_pos = true;
        for &c in &ds.single_close {
            if c > 0.0 {
                log_prices.push(c.ln());
            } else {
                all_pos = false;
                break;
            }
        }
        if all_pos {
            if matches!(
                opts.estimator,
                EstimatorFilter::Auto | EstimatorFilter::Liquidity
            ) {
                let roll = estimate_roll(&ds.single_close, &RollConfig::default())?;
                let mut liq = JsonObject::new();
                liq.field_f64("roll_spread", roll.spread)
                    .field_f64("roll_harris_signed", roll.harris_signed_spread)
                    .field_f64("roll_autocov", roll.autocovariance)
                    .field_usize("n_return_pairs", roll.n_return_pairs);
                estimates.field_raw("liquidity", liq.to_pretty_json());
                ran_any = true;
            }
            if matches!(
                opts.estimator,
                EstimatorFilter::Auto | EstimatorFilter::Volatility
            ) {
                let mut rk_cfg = RealizedKernelConfig::default();
                if let Some(h) = opts.bandwidth {
                    rk_cfg.bandwidth_mode = BandwidthMode::Fixed(h);
                }
                let rk = estimate_realized_kernel_from_log_prices_with_threads(
                    &log_prices,
                    &rk_cfg,
                    opts.threads,
                )?;
                let returns: Vec<f64> = log_prices.windows(2).map(|w| w[1] - w[0]).collect();
                let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
                estimates.field_raw(
                    "volatility",
                    volatility_results_to_json(&rk, &bp).to_pretty_json(),
                );
                ran_any = true;
            }
        }
    }

    if !ran_any {
        return Err(MicrostructError::InvalidInput {
            context: "cli",
            detail: "input CSV did not contain compatible columns for the selected estimator"
                .to_string(),
        });
    }
    Ok(estimates)
}

fn parse_unified_opts(
    args: &[String],
    parity_mode: bool,
    include_asset_details: bool,
) -> Result<UnifiedOptions> {
    let threads = match get_opt(args, "--threads")? {
        Some(t) => resolve_threads(parse_usize(t, "--threads")?),
        None => resolve_threads(0),
    };
    let estimator = parse_estimator_filter(get_opt(args, "--estimator")?)?;
    let lags = match get_opt(args, "--lags")? {
        Some(v) => Some(parse_usize(v, "--lags")?),
        None => None,
    };
    let bucket_volume = match get_opt(args, "--bucket-volume")? {
        Some(v) => Some(parse_f64(v, "--bucket-volume")?),
        None => None,
    };
    let window_buckets = match get_opt(args, "--window")? {
        Some(v) => Some(parse_usize(v, "--window")?),
        None => None,
    };
    let bandwidth = match get_opt(args, "--bandwidth")? {
        Some(v) => Some(parse_f64(v, "--bandwidth")?),
        None => None,
    };
    Ok(UnifiedOptions {
        threads,
        estimator,
        lags,
        bucket_volume,
        window_buckets,
        bandwidth,
        parity_mode,
        include_asset_details,
    })
}

fn panel_scalars_to_json(scalars: &[AssetLiquidityScalars], has_amihud: bool) -> JsonObject {
    let roll_vals: Vec<f64> = scalars.iter().map(|s| s.roll_spread).collect();
    let cs_vals: Vec<f64> = scalars.iter().map(|s| s.corwin_schultz_spread).collect();
    let ar2_vals: Vec<f64> = scalars.iter().map(|s| s.abdi_ranaldo_two_day).collect();
    let arp_vals: Vec<f64> = scalars.iter().map(|s| s.abdi_ranaldo_pooled).collect();
    let mut obj = JsonObject::new();
    obj.field_usize("n_assets", scalars.len())
        .field_raw("roll_spread_summary", summary_stats_json(&roll_vals))
        .field_raw("corwin_schultz_summary", summary_stats_json(&cs_vals))
        .field_raw(
            "abdi_ranaldo_two_day_summary",
            summary_stats_json(&ar2_vals),
        )
        .field_raw("abdi_ranaldo_pooled_summary", summary_stats_json(&arp_vals));
    if has_amihud {
        let am_vals: Vec<f64> = scalars.iter().filter_map(|s| s.amihud_illiq).collect();
        obj.field_raw("amihud_illiq_summary", summary_stats_json(&am_vals));
    }
    obj
}

fn run_single_ohlcv_soa_suite(
    soa: &OhlcvSoa,
    has_volume: bool,
    has_taker_buy: bool,
    opts: &UnifiedOptions,
    out: &mut JsonObject,
) -> Result<()> {
    let n = soa.closes.len();
    let total_vol = if has_volume && soa.has_positive_volume {
        if soa.volumes.iter().any(|&v| v < 0.0) {
            let pos_vols: Vec<f64> = soa.volumes.iter().map(|&v| v.max(0.0)).collect();
            sum_unrolled4_compensated(&pos_vols)
        } else {
            sum_unrolled4_compensated(&soa.volumes)
        }
    } else {
        0.0
    };

    let run_liq = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Liquidity
    ) && n >= 4;
    let run_vol = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Volatility
    ) && n >= 4;
    let run_vpin = matches!(
        opts.estimator,
        EstimatorFilter::Auto | EstimatorFilter::Vpin
    ) && has_volume
        && total_vol > 0.0
        && n >= 10;

    let compute_liq = |liq_threads: usize| -> Result<Option<JsonObject>> {
        if !run_liq {
            return Ok(None);
        }
        let vols_opt = if has_volume && total_vol > 0.0 {
            Some(soa.volumes.as_slice())
        } else {
            None
        };
        let sc = estimate_asset_liquidity_scalars_with_threads(
            &soa.highs,
            &soa.lows,
            &soa.closes,
            vols_opt,
            &PanelLiquidityConfig::default(),
            liq_threads,
        )?;
        let mut liq = JsonObject::new();
        liq.field_usize("n_obs", n)
            .field_f64("roll_spread", sc.roll_spread)
            .field_f64("roll_harris_signed", sc.roll_harris_signed)
            .field_f64("roll_autocov", sc.roll_autocov)
            .field_f64("corwin_schultz_spread", sc.corwin_schultz_spread)
            .field_f64("corwin_schultz_untruncated", sc.corwin_schultz_untruncated)
            .field_f64("corwin_schultz_vol", sc.corwin_schultz_vol)
            .field_f64("corwin_schultz_frac_neg", sc.corwin_schultz_frac_neg)
            .field_f64("abdi_ranaldo_two_day", sc.abdi_ranaldo_two_day)
            .field_f64("abdi_ranaldo_pooled", sc.abdi_ranaldo_pooled)
            .field_f64(
                "abdi_ranaldo_mean_var_proxy",
                sc.abdi_ranaldo_mean_var_proxy,
            )
            .field_f64("abdi_ranaldo_frac_neg", sc.abdi_ranaldo_frac_neg);
        if let (Some(illiq), Some(raw), Some(med)) =
            (sc.amihud_illiq, sc.amihud_raw, sc.amihud_median)
        {
            liq.field_f64("amihud_illiq", illiq)
                .field_f64("amihud_raw", raw)
                .field_f64("amihud_median", med)
                .field_usize("amihud_valid_days", sc.amihud_valid_days)
                .field_usize("amihud_zero_volume_days", sc.amihud_zero_volume_days);
        }
        Ok(Some(liq))
    };

    let compute_vol = |vol_threads: usize| -> Result<Option<JsonObject>> {
        if !run_vol {
            return Ok(None);
        }
        let mut log_prices = Vec::with_capacity(n);
        for &c in &soa.closes {
            if c > 0.0 {
                log_prices.push(c.ln());
            }
        }
        if log_prices.len() < 4 {
            return Ok(None);
        }
        let mut returns = Vec::with_capacity(log_prices.len() - 1);
        for i in 1..log_prices.len() {
            returns.push(log_prices[i] - log_prices[i - 1]);
        }
        let mut rk_cfg = RealizedKernelConfig::default();
        if let Some(h) = opts.bandwidth {
            rk_cfg.bandwidth_mode = BandwidthMode::Fixed(h);
        }
        let rk = estimate_realized_kernel_with_precomputed_returns(
            &log_prices,
            &returns,
            &rk_cfg,
            vol_threads,
        )?;
        let bp = estimate_bipower_variation_with_threads(
            &returns,
            &BipowerConfig::default(),
            vol_threads,
        )?;
        Ok(Some(volatility_results_to_json(&rk, &bp)))
    };

    let compute_vpin = |vpin_threads: usize| -> Result<Option<JsonObject>> {
        if !run_vpin {
            return Ok(None);
        }
        let bucket_volume = opts
            .bucket_volume
            .unwrap_or_else(|| (total_vol / 200.0).max(1e-6));
        let est_buckets = (total_vol / bucket_volume).floor() as usize;
        let window_buckets = opts
            .window_buckets
            .unwrap_or_else(|| est_buckets.clamp(1, 50));
        if est_buckets < window_buckets || window_buckets == 0 {
            return Ok(None);
        }
        let vcfg = VpinConfig {
            bucket_volume,
            window_buckets,
            distribution: BvcDistribution::Normal,
            price_change_mode: BvcPriceChangeMode::CloseToClose,
            bvc_mode: BvcMode::TimeBar,
            sigma_override: None,
        };
        let tb_slice = soa.taker_buy.as_deref();
        match estimate_vpin_from_soa_with_threads(
            &soa.opens,
            &soa.closes,
            &soa.volumes,
            tb_slice,
            &vcfg,
            vpin_threads,
        ) {
            Ok(v_norm) => {
                let mut vobj = vpin_result_to_json(&v_norm);
                if has_taker_buy {
                    if let Some(tb) = tb_slice {
                        let vcfg_exact = VpinConfig {
                            bvc_mode: BvcMode::ExactSignedVolume,
                            ..vcfg
                        };
                        if let Ok(v_ex) = estimate_vpin_from_soa_with_threads(
                            &soa.opens,
                            &soa.closes,
                            &soa.volumes,
                            Some(tb),
                            &vcfg_exact,
                            1,
                        ) {
                            vobj.field_f64("exact_taker_mean_vpin", v_ex.mean_vpin)
                                .field_f64("exact_taker_max_vpin", v_ex.max_vpin);
                        }
                    }
                }
                Ok(Some(vobj))
            }
            Err(e) if opts.estimator == EstimatorFilter::Vpin => Err(e),
            Err(_) => Ok(None),
        }
    };

    let active = usize::from(run_liq) + usize::from(run_vol) + usize::from(run_vpin);
    let (liq_opt, vol_opt, vpin_opt) = if opts.threads > 1 && active >= 2 && n >= 16_384 {
        let liq_threads = (opts.threads / 2).max(1);
        let vol_threads = (opts.threads / 3).max(1);
        let vpin_threads = (opts.threads / 4).max(1);
        std::thread::scope(|scope| {
            let h_liq = scope.spawn(|| compute_liq(liq_threads));
            let h_vol = scope.spawn(|| compute_vol(vol_threads));
            let vpin_res = compute_vpin(vpin_threads);
            let liq_res = h_liq.join().unwrap_or_else(|_| {
                Err(MicrostructError::NumericalInstability {
                    context: "cli::single_ohlcv_soa",
                    detail: "liquidity worker panicked".to_string(),
                })
            });
            let vol_res = h_vol.join().unwrap_or_else(|_| {
                Err(MicrostructError::NumericalInstability {
                    context: "cli::single_ohlcv_soa",
                    detail: "volatility worker panicked".to_string(),
                })
            });
            (liq_res, vol_res, vpin_res)
        })
    } else {
        (
            compute_liq(opts.threads),
            compute_vol(opts.threads),
            compute_vpin(opts.threads),
        )
    };

    if let Some(liq) = liq_opt? {
        out.field_raw("liquidity", liq.to_pretty_json());
    }
    if let Some(vol) = vol_opt? {
        out.field_raw("volatility", vol.to_pretty_json());
    }
    if let Some(vpin) = vpin_opt? {
        out.field_raw("vpin", vpin.to_pretty_json());
    }
    Ok(())
}

fn execute_dataset_suite_soa(ds: &FlexibleSoaDataset, opts: &UnifiedOptions) -> Result<JsonObject> {
    let mut estimates = JsonObject::new();
    let mut ran_any = false;

    if !ds.single_ohlcv.closes.is_empty()
        && matches!(
            opts.estimator,
            EstimatorFilter::Auto
                | EstimatorFilter::Liquidity
                | EstimatorFilter::Volatility
                | EstimatorFilter::Vpin
        )
    {
        run_single_ohlcv_soa_suite(
            &ds.single_ohlcv,
            ds.has_volume,
            ds.has_taker_buy_volume,
            opts,
            &mut estimates,
        )?;
        ran_any = true;
    }

    if !ds.panel_ohlcv_ranges.is_empty()
        && matches!(
            opts.estimator,
            EstimatorFilter::Auto | EstimatorFilter::Liquidity
        )
    {
        let pcfg = PanelLiquidityConfig {
            num_threads: opts.threads,
            ..PanelLiquidityConfig::default()
        };
        let has_amihud = ds.has_volume && ds.panel_ohlcv.has_positive_volume;
        let vols_opt = if has_amihud {
            Some(ds.panel_ohlcv.volumes.as_slice())
        } else {
            None
        };
        let raw_ranges: Vec<(usize, usize)> = ds
            .panel_ohlcv_ranges
            .iter()
            .filter(|r| has_amihud || r.end - r.start >= 4)
            .map(|r| (r.start, r.end))
            .collect();
        let scalars = estimate_panel_liquidity_soa(
            &ds.panel_ohlcv.highs,
            &ds.panel_ohlcv.lows,
            &ds.panel_ohlcv.closes,
            vols_opt,
            &raw_ranges,
            &pcfg,
        )?;
        estimates.field_raw(
            "panel_liquidity",
            panel_scalars_to_json(&scalars, has_amihud).to_pretty_json(),
        );
        ran_any = true;
    }

    if !ds.single_buy_sell.is_empty()
        && matches!(opts.estimator, EstimatorFilter::Auto | EstimatorFilter::Pin)
    {
        let pin_cfg = PinConfig {
            num_threads: opts.threads,
            ..PinConfig::default()
        };
        let pin_res = estimate_pin(&ds.single_buy_sell, &pin_cfg)?;
        estimates.field_raw("pin", pin_result_to_json(&pin_res).to_pretty_json());
        ran_any = true;
    }

    if !ds.panel_buy_sell_ranges.is_empty()
        && matches!(opts.estimator, EstimatorFilter::Auto | EstimatorFilter::Pin)
    {
        let pin_cfg = PinConfig {
            num_threads: opts.threads,
            ..PinConfig::default()
        };
        let slices: Vec<(&str, &[BuySellDay])> = ds
            .panel_buy_sell_ranges
            .iter()
            .map(|r| (r.asset.as_str(), &ds.panel_buy_sell_flat[r.start..r.end]))
            .collect();
        let panel_pin = estimate_pin_panel(&slices, &pin_cfg)?;
        let pin_vals: Vec<f64> = panel_pin.iter().map(|(_, r)| r.pin).collect();
        let ll_vals: Vec<f64> = panel_pin.iter().map(|(_, r)| r.log_likelihood).collect();
        let mut pp = JsonObject::new();
        pp.field_usize("n_assets", panel_pin.len())
            .field_raw("pin_summary", summary_stats_json(&pin_vals))
            .field_raw("log_likelihood_summary", summary_stats_json(&ll_vals));
        estimates.field_raw("panel_pin", pp.to_pretty_json());
        ran_any = true;
    }

    if let Some(ref mv) = ds.multi_venue {
        if matches!(
            opts.estimator,
            EstimatorFilter::Auto | EstimatorFilter::Discovery
        ) {
            let mut dcfg = PriceDiscoveryConfig::default();
            if let Some(k) = opts.lags {
                dcfg.lag_selection = LagSelection::Fixed(k);
            }
            let disc = estimate_price_discovery_compact_with_threads(
                &mv.prices,
                Some(&mv.venue_names),
                &dcfg,
                opts.threads,
            )?;
            estimates.field_raw(
                "discovery",
                discovery_result_to_json(&disc, opts.parity_mode).to_pretty_json(),
            );
            ran_any = true;
        }
    }

    if ds.single_ohlcv.closes.is_empty()
        && ds.panel_ohlcv_ranges.is_empty()
        && ds.single_close.len() >= 4
    {
        let mut log_prices = Vec::with_capacity(ds.single_close.len());
        let mut all_pos = true;
        for &c in &ds.single_close {
            if c > 0.0 {
                log_prices.push(c.ln());
            } else {
                all_pos = false;
                break;
            }
        }
        if all_pos {
            if matches!(
                opts.estimator,
                EstimatorFilter::Auto | EstimatorFilter::Liquidity
            ) {
                let roll = estimate_roll(&ds.single_close, &RollConfig::default())?;
                let mut liq = JsonObject::new();
                liq.field_f64("roll_spread", roll.spread)
                    .field_f64("roll_harris_signed", roll.harris_signed_spread)
                    .field_f64("roll_autocov", roll.autocovariance)
                    .field_usize("n_return_pairs", roll.n_return_pairs);
                estimates.field_raw("liquidity", liq.to_pretty_json());
                ran_any = true;
            }
            if matches!(
                opts.estimator,
                EstimatorFilter::Auto | EstimatorFilter::Volatility
            ) {
                let mut rk_cfg = RealizedKernelConfig::default();
                if let Some(h) = opts.bandwidth {
                    rk_cfg.bandwidth_mode = BandwidthMode::Fixed(h);
                }
                let rk = estimate_realized_kernel_from_log_prices_with_threads(
                    &log_prices,
                    &rk_cfg,
                    opts.threads,
                )?;
                let returns: Vec<f64> = log_prices.windows(2).map(|w| w[1] - w[0]).collect();
                let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
                estimates.field_raw(
                    "volatility",
                    volatility_results_to_json(&rk, &bp).to_pretty_json(),
                );
                ran_any = true;
            }
        }
    }

    if !ran_any {
        return Err(MicrostructError::InvalidInput {
            context: "cli",
            detail: "input CSV did not contain compatible columns for the selected estimator"
                .to_string(),
        });
    }
    Ok(estimates)
}

fn cmd_estimate(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let opts = parse_unified_opts(args, false, false)?;

    let t_total = Instant::now();
    let ds = read_flexible_csv_soa(Path::new(input), opts.threads)?;
    let io_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let t_compute = Instant::now();
    let estimates = execute_dataset_suite_soa(&ds, &opts)?;
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut out = JsonObject::new();
    out.field_str("command", "estimate")
        .field_str("input", input)
        .field_usize("threads", opts.threads)
        .field_usize("n_rows", ds.n_rows)
        .field_usize("n_assets", ds.assets.len().max(1))
        .field_f64("io_ms", io_ms)
        .field_f64("compute_ms", compute_ms)
        .field_f64("elapsed_ms", elapsed_ms)
        .field_raw("estimates", estimates.to_pretty_json());

    emit_json(args, &out.to_pretty_json())
}

fn cmd_parity(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let opts = parse_unified_opts(args, true, true)?;

    let t_total = Instant::now();
    let ds = read_flexible_csv(Path::new(input))?;
    let estimates = execute_dataset_suite(&ds, &opts)?;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut out = JsonObject::new();
    out.field_str("command", "parity")
        .field_str("input", input)
        .field_usize("threads", opts.threads)
        .field_usize("n_rows", ds.n_rows)
        .field_usize("n_assets", ds.assets.len().max(1))
        .field_f64("elapsed_ms", elapsed_ms)
        .field_raw("parity", estimates.to_pretty_json());

    emit_json(args, &out.to_pretty_json())
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let runs = match get_opt(args, "--runs")? {
        Some(r) => parse_usize(r, "--runs")?,
        None => 3,
    };
    if runs == 0 {
        return Err(MicrostructError::InvalidInput {
            context: "cli::bench",
            detail: "--runs must be >= 1".to_string(),
        });
    }
    let opts = parse_unified_opts(args, false, false)?;

    // Cold end-to-end run (parallel SoA CSV parsing + first compute pass).
    let t_cold_start = Instant::now();
    let ds = read_flexible_csv_soa(Path::new(input), opts.threads)?;
    let io_ms = t_cold_start.elapsed().as_secs_f64() * 1000.0;

    let t_cold_compute = Instant::now();
    let cold_estimates = execute_dataset_suite_soa(&ds, &opts)?;
    let cold_compute_ms = t_cold_compute.elapsed().as_secs_f64() * 1000.0;
    let cold_e2e_ms = t_cold_start.elapsed().as_secs_f64() * 1000.0;

    // Warm compute runs on parsed in-memory SoA buffers.
    let mut warm_runs_ms = Vec::with_capacity(runs);
    let mut last_estimates = cold_estimates;
    for _ in 0..runs {
        let t_warm = Instant::now();
        last_estimates = execute_dataset_suite_soa(&ds, &opts)?;
        warm_runs_ms.push(t_warm.elapsed().as_secs_f64() * 1000.0);
    }

    let median_warm_ms = median_f64(&warm_runs_ms);
    let mut min_warm_ms = f64::INFINITY;
    let mut max_warm_ms = f64::NEG_INFINITY;
    for &t in &warm_runs_ms {
        if t < min_warm_ms {
            min_warm_ms = t;
        }
        if t > max_warm_ms {
            max_warm_ms = t;
        }
    }
    let median_e2e_ms = io_ms + median_warm_ms;

    // Thread scaling measurement: 1 thread vs N threads.
    let threads_1_ms = if opts.threads == 1 {
        median_warm_ms
    } else {
        let t1_runs = if median_warm_ms > 150.0 {
            1
        } else {
            runs.min(3)
        };
        let opts_1 = UnifiedOptions { threads: 1, ..opts };
        let mut r1 = Vec::with_capacity(t1_runs);
        for _ in 0..t1_runs {
            let t_s = Instant::now();
            let _ = execute_dataset_suite_soa(&ds, &opts_1)?;
            r1.push(t_s.elapsed().as_secs_f64() * 1000.0);
        }
        median_f64(&r1)
    };
    let mut ts_obj = JsonObject::new();
    ts_obj
        .field_f64("threads_1_ms", threads_1_ms)
        .field_usize("threads_n", opts.threads)
        .field_f64("threads_n_ms", median_warm_ms)
        .field_f64(
            "speedup",
            if median_warm_ms > 0.0 {
                threads_1_ms / median_warm_ms
            } else {
                0.0
            },
        );

    let mut out = JsonObject::new();
    out.field_str("command", "bench")
        .field_str("input", input)
        .field_usize("runs", runs)
        .field_usize("threads", opts.threads)
        .field_usize("n_rows", ds.n_rows)
        .field_usize("n_assets", ds.assets.len().max(1))
        .field_f64("io_ms", io_ms)
        .field_f64("cold_compute_ms", cold_compute_ms)
        .field_f64("cold_e2e_ms", cold_e2e_ms)
        .field_raw("warm_runs_ms", format_json_f64_array(&warm_runs_ms))
        .field_f64("median_warm_ms", median_warm_ms)
        .field_f64("min_warm_ms", min_warm_ms)
        .field_f64("max_warm_ms", max_warm_ms)
        .field_f64("median_e2e_ms", median_e2e_ms)
        .field_f64("median_ms", median_warm_ms)
        .field_f64("scale_ms_median", median_warm_ms)
        .field_raw("threads_scaling", ts_obj.to_compact_json())
        .field_raw("estimates", last_estimates.to_pretty_json());

    emit_json(args, &out.to_pretty_json())
}

fn cmd_demo(args: &[String]) -> Result<()> {
    let threads = match get_opt(args, "--threads")? {
        Some(t) => resolve_threads(parse_usize(t, "--threads")?),
        None => resolve_threads(0),
    };
    let as_json = has_flag(args, "--json");
    let t_total = Instant::now();
    let mut rng = Rng::from_seed(2026_1228);

    // 1. PIN MLE: 250 days, high-volume Poisson counts (>4,000/day, Lin & Ke overflow-safe)
    let true_pin_params = PinParams {
        alpha: 0.30,
        delta: 0.40,
        mu: 1_500.0,
        eps_b: 4_000.0,
        eps_s: 3_800.0,
    };
    let mut pin_days = Vec::with_capacity(250);
    for _ in 0..250 {
        let u = rng.next_f64();
        let (lb, ls) = if u < 1.0 - true_pin_params.alpha {
            (true_pin_params.eps_b, true_pin_params.eps_s)
        } else if u < 1.0 - true_pin_params.alpha + true_pin_params.alpha * true_pin_params.delta {
            (
                true_pin_params.eps_b,
                true_pin_params.eps_s + true_pin_params.mu,
            )
        } else {
            (
                true_pin_params.eps_b + true_pin_params.mu,
                true_pin_params.eps_s,
            )
        };
        pin_days.push(BuySellDay {
            buys: rng.poisson(lb)? as f64,
            sells: rng.poisson(ls)? as f64,
        });
    }
    let t_pin = Instant::now();
    let pin_res = estimate_pin(
        &pin_days,
        &PinConfig {
            num_threads: threads,
            ..PinConfig::default()
        },
    )?;
    let pin_ms = t_pin.elapsed().as_secs_f64() * 1000.0;

    // 2. VPIN: 2,000 intraday bars (Normal + Student-t df=0.25)
    let mut price = 100.0_f64;
    let mut bars = Vec::with_capacity(2_000);
    for i in 0..2_000 {
        let open = price;
        let dp = 0.20 * rng.standard_normal();
        price = (price + dp).max(5.0);
        let high = open.max(price) + 0.08 * rng.next_f64();
        let low = (open.min(price) - 0.08 * rng.next_f64()).max(1.0);
        let volume = 80.0 + 40.0 * rng.next_f64();
        bars.push(OhlcvBar {
            timestamp: format!("bar_{i:04}"),
            open,
            high,
            low,
            close: price,
            volume,
            taker_buy_volume: None,
        });
    }
    let t_vpin = Instant::now();
    let vpin_norm = estimate_vpin_with_threads(
        &bars,
        &VpinConfig {
            bucket_volume: 1_000.0,
            window_buckets: 50,
            distribution: BvcDistribution::Normal,
            ..VpinConfig::default()
        },
        threads,
    )?;
    let vpin_t = estimate_vpin_with_threads(
        &bars,
        &VpinConfig {
            bucket_volume: 1_000.0,
            window_buckets: 50,
            distribution: BvcDistribution::StudentT { df: 0.25 },
            ..VpinConfig::default()
        },
        threads,
    )?;
    let vpin_ms = t_vpin.elapsed().as_secs_f64() * 1000.0;

    // 3. Low-frequency liquidity spreads: 250 daily OHLCV bars with 1% bid-ask bounce
    let true_spread = 0.01_f64;
    let mut mid_log = 100.0_f64.ln();
    let mut highs = Vec::with_capacity(250);
    let mut lows = Vec::with_capacity(250);
    let mut closes = Vec::with_capacity(250);
    let mut volumes = Vec::with_capacity(250);
    for _ in 0..250 {
        let mut day_hi = f64::NEG_INFINITY;
        let mut day_lo = f64::INFINITY;
        let step_sd = 0.015 / 16.0_f64.sqrt();
        for _ in 0..16 {
            mid_log += step_sd * rng.standard_normal();
            let q = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
            let p = (mid_log + 0.5 * true_spread * q).exp();
            day_hi = day_hi.max(p);
            day_lo = day_lo.min(p);
        }
        let q_close = if rng.next_f64() < 0.5 { 1.0 } else { -1.0 };
        let close = (mid_log + 0.5 * true_spread * q_close).exp();
        highs.push(day_hi.max(close));
        lows.push(day_lo.min(close));
        closes.push(close);
        volumes.push(25_000.0 + 15_000.0 * rng.next_f64());
    }
    let t_liq = Instant::now();
    let liq_res = estimate_asset_liquidity(
        "SYNTH_EQ",
        &highs,
        &lows,
        &closes,
        &volumes,
        &PanelLiquidityConfig::default(),
    )?;
    let liq_ms = t_liq.elapsed().as_secs_f64() * 1000.0;

    // 4. Multi-venue VECM price discovery: 1,500 bars across 3 venues (NYSE dominant leader)
    let mut p_v = [4.605_f64; 3];
    let mut mv_data = Vec::with_capacity(1_500 * 3);
    for _ in 0..1_500 {
        let eff = 0.0015 * rng.standard_normal();
        let s12 = p_v[0] - p_v[1];
        let s13 = p_v[0] - p_v[2];
        p_v[0] += eff + 0.0004 * rng.standard_normal();
        p_v[1] += 0.4 * eff + 0.45 * s12 + 0.0006 * rng.standard_normal();
        p_v[2] += 0.2 * eff + 0.55 * s13 + 0.0006 * rng.standard_normal();
        mv_data.extend_from_slice(&p_v);
    }
    let mv_mat = Matrix::from_row_major(1_500, 3, mv_data)?;
    let venue_names = vec!["NYSE".to_string(), "NASDAQ".to_string(), "BATS".to_string()];
    let t_disc = Instant::now();
    let disc_res = estimate_price_discovery_with_threads(
        &mv_mat,
        Some(&venue_names),
        &PriceDiscoveryConfig {
            lag_selection: LagSelection::Bic { max_lags: 5 },
            ..PriceDiscoveryConfig::default()
        },
        threads,
    )?;
    let disc_ms = t_disc.elapsed().as_secs_f64() * 1000.0;

    // 5. High-frequency Parzen Realized Kernel + Bipower Variation: 4,000 noisy intraday bars + jump
    let n_hf = 4_000usize;
    let true_iv = 0.0004_f64;
    let step_sd = (true_iv / (n_hf as f64)).sqrt();
    let noise_sd = 0.00025_f64;
    let mut p_eff = 0.0_f64;
    let mut obs_lp = Vec::with_capacity(n_hf + 1);
    obs_lp.push(noise_sd * rng.standard_normal());
    for i in 0..n_hf {
        p_eff += step_sd * rng.standard_normal();
        if i == 2_000 {
            p_eff += 0.015; // Jump
        }
        obs_lp.push(p_eff + noise_sd * rng.standard_normal());
    }
    let hf_returns: Vec<f64> = obs_lp.windows(2).map(|w| w[1] - w[0]).collect();
    let t_vol = Instant::now();
    let rk_res = estimate_realized_kernel_from_log_prices_with_threads(
        &obs_lp,
        &RealizedKernelConfig::default(),
        threads,
    )?;
    let bp_res = estimate_bipower_variation(&hf_returns, &BipowerConfig::default())?;
    let vol_ms = t_vol.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let mut out = JsonObject::new();
        out.field_str("command", "demo")
            .field_usize("threads", threads)
            .field_f64("total_ms", total_ms)
            .field_raw("pin", pin_result_to_json(&pin_res).to_pretty_json())
            .field_raw(
                "vpin_normal",
                vpin_result_to_json(&vpin_norm).to_pretty_json(),
            )
            .field_raw(
                "vpin_student_t",
                vpin_result_to_json(&vpin_t).to_pretty_json(),
            )
            .field_raw(
                "discovery",
                discovery_result_to_json(&disc_res, false).to_pretty_json(),
            )
            .field_raw(
                "volatility",
                volatility_results_to_json(&rk_res, &bp_res).to_pretty_json(),
            );
        return emit_json(args, &out.to_pretty_json());
    }

    println!(
        "microstruct-rs Demo — Pure Base Rust Market Microstructure Suite (threads={threads})"
    );
    println!("=================================================================================");
    println!(
        "1. PIN MLE (250 days, high-count >4k/day, Yan-Zhang 125-start grid) [{pin_ms:.2} ms]"
    );
    println!(
        "   PIN = {:.6} (true {:.6}, SE = {}) | alpha={:.4}, delta={:.4}, mu={:.1}, eps_b={:.1}, eps_s={:.1}",
        pin_res.pin,
        true_pin_params.pin(),
        pin_res
            .se_pin
            .map(|s| format!("{s:.6}"))
            .unwrap_or_else(|| "N/A".to_string()),
        pin_res.params.alpha,
        pin_res.params.delta,
        pin_res.params.mu,
        pin_res.params.eps_b,
        pin_res.params.eps_s
    );
    println!(
        "   logL = {:.2}, feasible starts = {}/{}, converged = {}",
        pin_res.log_likelihood,
        pin_res.n_starts_feasible,
        pin_res.n_starts_total,
        pin_res.n_starts_converged
    );
    println!("2. VPIN (2,000 bars, V=1,000, n=50 buckets) [{vpin_ms:.2} ms]");
    println!(
        "   Normal BVC:    mean={:.4}, std={:.4}, max={:.4} ({} buckets)",
        vpin_norm.mean_vpin, vpin_norm.std_vpin, vpin_norm.max_vpin, vpin_norm.n_buckets_completed
    );
    println!(
        "   Student-t(.25): mean={:.4}, std={:.4}, max={:.4}",
        vpin_t.mean_vpin, vpin_t.std_vpin, vpin_t.max_vpin
    );
    println!(
        "3. Liquidity Spreads (250 daily bars, true s={:.2}%) [{liq_ms:.2} ms]",
        true_spread * 100.0
    );
    println!(
        "   Roll = {:.4}% | Corwin-Schultz = {:.4}% | Abdi-Ranaldo (2d/pool) = {:.4}% / {:.4}% | Amihud = {:.4}",
        liq_res.roll.spread * 100.0,
        liq_res.corwin_schultz.mean_spread * 100.0,
        liq_res.abdi_ranaldo.spread_two_day * 100.0,
        liq_res.abdi_ranaldo.spread_pooled * 100.0,
        liq_res.amihud.illiq
    );
    println!(
        "4. Price Discovery VECM (1,500 bars, 3 venues, BIC lag={}, perms={}) [{disc_ms:.2} ms]",
        disc_res.vecm.lags, disc_res.n_permutations_evaluated
    );
    for s in &disc_res.shares {
        println!(
            "   {:6} | Hasbrouck IS [lo, mid, hi] = [{:.4}, {:.4}, {:.4}] | GG PT = {:.4} | MIS = {:.4}",
            s.venue_name,
            s.hasbrouck_lower,
            s.hasbrouck_mid,
            s.hasbrouck_upper,
            s.gonzalo_granger,
            s.modified_is
        );
    }
    println!("5. High-Frequency Volatility (4,000 noisy bars + jump) [{vol_ms:.2} ms]");
    println!(
        "   RV = {:.6} | Parzen RK = {:.6} (H* = {:.2}, lags = {}) | BV = {:.6} | Jump Z_ratio = {} (p = {})",
        rk_res.realized_variance,
        rk_res.realized_kernel,
        rk_res.bandwidth,
        rk_res.max_lag_used,
        bp_res.bipower_variation,
        bp_res
            .z_ratio
            .map(|z| format!("{z:.3}"))
            .unwrap_or_else(|| "N/A".to_string()),
        bp_res
            .p_value_ratio
            .map(format_json_f64)
            .unwrap_or_else(|| "N/A".to_string())
    );
    println!("Total elapsed: {total_ms:.2} ms");
    Ok(())
}

fn cmd_pin(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let days = read_buy_sell_csv(Path::new(input))?;
    let mut cfg = PinConfig::default();
    if has_flag(args, "--symmetric") {
        cfg.variant = PinModelVariant::SymmetricUninformed;
    }
    if let Some(t) = get_opt(args, "--threads")? {
        cfg.num_threads = parse_usize(t, "--threads")?;
    }
    if has_flag(args, "--no-se") {
        cfg.compute_se = false;
    }

    let t0 = Instant::now();
    let res = estimate_pin(&days, &cfg)?;
    let mut out = pin_result_to_json(&res);
    out.field_f64("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0);
    emit_json(args, &out.to_pretty_json())
}

fn cmd_vpin(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let bars = read_ohlcv_csv(Path::new(input))?;
    let mut cfg = VpinConfig::default();
    if let Some(bv) = get_opt(args, "--bucket-volume")? {
        cfg.bucket_volume = parse_f64(bv, "--bucket-volume")?;
    } else {
        let total_vol: f64 = bars.iter().map(|b| b.volume).sum();
        cfg.bucket_volume = (total_vol / 100.0).max(1e-6);
    }
    if let Some(w) = get_opt(args, "--window")? {
        cfg.window_buckets = parse_usize(w, "--window")?;
    }
    if let Some(df_s) = get_opt(args, "--df")? {
        cfg.distribution = BvcDistribution::StudentT {
            df: parse_f64(df_s, "--df")?,
        };
    }
    if has_flag(args, "--open-to-close") {
        cfg.price_change_mode = BvcPriceChangeMode::OpenToClose;
    }
    if let Some(mode) = get_opt(args, "--mode")? {
        cfg.bvc_mode = match mode {
            "time-bar" => BvcMode::TimeBar,
            "volume-bucket" => BvcMode::VolumeBucket,
            "exact" => BvcMode::ExactSignedVolume,
            other => {
                return Err(MicrostructError::InvalidInput {
                    context: "cli::vpin",
                    detail: format!("unknown --mode '{other}'"),
                });
            }
        };
    }
    let threads = match get_opt(args, "--threads")? {
        Some(t) => parse_usize(t, "--threads")?,
        None => 0,
    };

    let t0 = Instant::now();
    let res = estimate_vpin_with_threads(&bars, &cfg, threads)?;
    let mut out = vpin_result_to_json(&res);
    out.field_f64("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0);
    emit_json(args, &out.to_pretty_json())
}

fn cmd_liquidity(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let mut cfg = PanelLiquidityConfig::default();
    if let Some(ov) = get_opt(args, "--overnight")? {
        cfg.corwin_schultz.overnight_adjustment = match ov {
            "none" => OvernightAdjustment::None,
            "additive" => OvernightAdjustment::AdditiveTwoDay,
            "multiplicative" => OvernightAdjustment::Multiplicative,
            other => {
                return Err(MicrostructError::InvalidInput {
                    context: "cli::liquidity",
                    detail: format!("unknown --overnight '{other}'"),
                });
            }
        };
    }
    if let Some(t) = get_opt(args, "--threads")? {
        cfg.num_threads = parse_usize(t, "--threads")?;
    }

    if has_flag(args, "--panel") {
        let rows = read_daily_panel_csv(Path::new(input))?;
        let summaries = estimate_panel_liquidity(&rows, &cfg)?;
        let mut items = Vec::with_capacity(summaries.len());
        for s in &summaries {
            let mut obj = JsonObject::new();
            obj.field_str("asset", &s.asset)
                .field_usize("n_days", s.n_days)
                .field_f64("roll_spread", s.roll.spread)
                .field_f64("corwin_schultz_spread", s.corwin_schultz.mean_spread)
                .field_f64("abdi_ranaldo_two_day", s.abdi_ranaldo.spread_two_day)
                .field_f64("abdi_ranaldo_pooled", s.abdi_ranaldo.spread_pooled)
                .field_f64("amihud_illiq", s.amihud.illiq);
            items.push(obj.to_compact_json());
        }
        emit_json(args, &format!("[{}]", items.join(",\n")))
    } else {
        let bars = read_ohlcv_csv(Path::new(input))?;
        let highs: Vec<f64> = bars.iter().map(|b| b.high).collect();
        let lows: Vec<f64> = bars.iter().map(|b| b.low).collect();
        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let volumes: Vec<f64> = bars.iter().map(|b| b.volume).collect();
        let t0 = Instant::now();
        let s = estimate_asset_liquidity(input, &highs, &lows, &closes, &volumes, &cfg)?;
        let mut out = JsonObject::new();
        out.field_str("asset", &s.asset)
            .field_usize("n_days", s.n_days)
            .field_f64("roll_spread", s.roll.spread)
            .field_f64("roll_harris_signed", s.roll.harris_signed_spread)
            .field_f64("roll_autocov", s.roll.autocovariance)
            .field_f64("corwin_schultz_spread", s.corwin_schultz.mean_spread)
            .field_f64("corwin_schultz_vol", s.corwin_schultz.mean_volatility)
            .field_f64("abdi_ranaldo_two_day", s.abdi_ranaldo.spread_two_day)
            .field_f64("abdi_ranaldo_pooled", s.abdi_ranaldo.spread_pooled)
            .field_f64("amihud_illiq", s.amihud.illiq)
            .field_f64("amihud_median", s.amihud.median_illiq)
            .field_f64("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0);
        emit_json(args, &out.to_pretty_json())
    }
}

fn cmd_discovery(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let mv = read_multi_venue_csv(Path::new(input))?;
    let mut cfg = PriceDiscoveryConfig::default();
    if let Some(k) = get_opt(args, "--lags")? {
        cfg.lag_selection = LagSelection::Fixed(parse_usize(k, "--lags")?);
    } else if let Some(k) = get_opt(args, "--aic")? {
        cfg.lag_selection = LagSelection::Aic {
            max_lags: parse_usize(k, "--aic")?,
        };
    } else if let Some(k) = get_opt(args, "--bic")? {
        cfg.lag_selection = LagSelection::Bic {
            max_lags: parse_usize(k, "--bic")?,
        };
    } else if let Some(k) = get_opt(args, "--hqic")? {
        cfg.lag_selection = LagSelection::Hqic {
            max_lags: parse_usize(k, "--hqic")?,
        };
    }
    if has_flag(args, "--no-intercept") {
        cfg.include_intercept = false;
    }
    if has_flag(args, "--mle-dof") {
        cfg.dof_correction = DofCorrection::Mle;
    }
    let threads = match get_opt(args, "--threads")? {
        Some(t) => parse_usize(t, "--threads")?,
        None => 0,
    };

    let t0 = Instant::now();
    let res =
        estimate_price_discovery_with_threads(&mv.prices, Some(&mv.venue_names), &cfg, threads)?;
    let mut out = discovery_result_to_json(&res, false);
    out.field_f64("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0);
    emit_json(args, &out.to_pretty_json())
}

fn cmd_volatility(args: &[String]) -> Result<()> {
    let input = require_opt(args, "--input")?;
    let bars = read_ohlcv_csv(Path::new(input))?;
    let mut log_prices = Vec::with_capacity(bars.len());
    for (idx, b) in bars.iter().enumerate() {
        if b.close <= 0.0 || !b.close.is_finite() {
            return Err(MicrostructError::InvalidInput {
                context: "cli::volatility",
                detail: format!("non-positive close at row {idx}"),
            });
        }
        log_prices.push(b.close.ln());
    }
    let mut rk_cfg = RealizedKernelConfig::default();
    if let Some(k) = get_opt(args, "--kernel")? {
        rk_cfg.kernel = match k {
            "parzen" => KernelType::Parzen,
            "bartlett" => KernelType::Bartlett,
            "cubic" => KernelType::Cubic,
            "th2" => KernelType::TukeyHanning2,
            other => {
                return Err(MicrostructError::InvalidInput {
                    context: "cli::volatility",
                    detail: format!("unknown --kernel '{other}'"),
                });
            }
        };
    }
    if let Some(h) = get_opt(args, "--bandwidth")? {
        rk_cfg.bandwidth_mode = BandwidthMode::Fixed(parse_f64(h, "--bandwidth")?);
    }
    if let Some(m) = get_opt(args, "--jitter")? {
        rk_cfg.jitter_endpoints = parse_usize(m, "--jitter")?;
    }
    let threads = match get_opt(args, "--threads")? {
        Some(t) => parse_usize(t, "--threads")?,
        None => 0,
    };

    let t0 = Instant::now();
    let rk = estimate_realized_kernel_from_log_prices_with_threads(&log_prices, &rk_cfg, threads)?;
    let mut returns = Vec::with_capacity(log_prices.len().saturating_sub(1));
    for i in 1..log_prices.len() {
        returns.push(log_prices[i] - log_prices[i - 1]);
    }
    let bp = estimate_bipower_variation(&returns, &BipowerConfig::default())?;
    let mut out = volatility_results_to_json(&rk, &bp);
    out.field_f64("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0);
    emit_json(args, &out.to_pretty_json())
}

fn run(args: &[String]) -> Result<()> {
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match cmd {
        "help" | "-h" | "--help" => {
            println!("{USAGE}");
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("microstruct {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        "pin" => cmd_pin(rest),
        "vpin" => cmd_vpin(rest),
        "liquidity" => cmd_liquidity(rest),
        "discovery" => cmd_discovery(rest),
        "volatility" => cmd_volatility(rest),
        other => Err(MicrostructError::InvalidInput {
            context: "cli",
            detail: format!("unknown command '{other}'; run `microstruct help` for usage"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
