//! Volume-Synchronized Probability of Informed Trading (VPIN) with Bulk Volume Classification.
//!
//! Implements Easley, López de Prado & O'Hara (2012, *RFS*) with Standard Normal and Student-*t*
//! bulk volume classification (BVC), proportional bar-to-bucket splitting, compensated rolling
//! order-imbalance aggregation, and empirical toxicity CDFs.

use crate::error::{MicrostructError, Result};
use crate::io::OhlcvBar;
use crate::special::{norm_cdf, sum_unrolled4_compensated, welford_mean_var, StudentTCdfCache};

/// Cumulative distribution function used to classify bar volume into buy vs. sell volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BvcDistribution {
    /// Standard normal CDF `Phi(Delta P / sigma)` (ELO 2012 baseline).
    Normal,
    /// Student-*t* CDF `F_df(Delta P / sigma)` with degrees of freedom `df > 0` (e.g. `0.25` or `5.0`).
    StudentT {
        /// Positive real degrees of freedom `nu > 0`.
        df: f64,
    },
}

/// Convention for computing bar-level price change `Delta P_i` in BVC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvcPriceChangeMode {
    /// Bar-to-bar close change `P_i - P_{i-1}` (ELO 2012 Eq. 2 default).
    CloseToClose,
    /// Within-bar price change `C_i - O_i`.
    OpenToClose,
}

/// Level at which volume classification is applied prior to computing bucket order imbalance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvcMode {
    /// Classify each time bar first, then proportionally allocate into equal-volume buckets (ELO 2012 Eq. 2).
    TimeBar,
    /// Aggregate bars into equal-volume buckets first, then apply BVC to bucket-to-bucket close changes.
    VolumeBucket,
    /// Use exact observed buyer-initiated (`taker_buy_volume`) and seller-initiated volume directly.
    ExactSignedVolume,
}

/// Configuration for [`estimate_vpin`].
#[derive(Debug, Clone, PartialEq)]
pub struct VpinConfig {
    /// Target volume per equal-volume bucket `V > 0` (typically `ADV / n`).
    pub bucket_volume: f64,
    /// Rolling window size `n >= 1` in complete volume buckets (ELO 2012 default: `50`).
    pub window_buckets: usize,
    /// Distribution `Z(.)` used in bulk volume classification.
    pub distribution: BvcDistribution,
    /// Bar price-change convention for BVC.
    pub price_change_mode: BvcPriceChangeMode,
    /// Time-bar BVC, bucket-level BVC, or exact trade-aggressor volume.
    pub bvc_mode: BvcMode,
    /// Optional externally supplied `sigma_{Delta P}` overriding the sample standard deviation.
    pub sigma_override: Option<f64>,
}

impl Default for VpinConfig {
    fn default() -> Self {
        Self {
            bucket_volume: 1000.0,
            window_buckets: 50,
            distribution: BvcDistribution::Normal,
            price_change_mode: BvcPriceChangeMode::CloseToClose,
            bvc_mode: BvcMode::TimeBar,
            sigma_override: None,
        }
    }
}

/// Completed equal-volume bucket containing classified buy and sell volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeBucket {
    /// Zero-based sequential bucket index `tau`.
    pub bucket_index: usize,
    /// Buyer-initiated volume in bucket `V_tau^B`.
    pub buy_volume: f64,
    /// Seller-initiated volume in bucket `V_tau^S`.
    pub sell_volume: f64,
    /// Total bucket volume `V_tau^B + V_tau^S = V`.
    pub total_volume: f64,
    /// Absolute order imbalance `|V_tau^B - V_tau^S|`.
    pub order_imbalance: f64,
    /// Closing price of the bar that completed this bucket.
    pub close_price: f64,
    /// Zero-based index of the input bar that completed this bucket.
    pub end_bar_index: usize,
}

/// Single observation of the rolling VPIN series at bucket `tau >= window_buckets - 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VpinObservation {
    /// Zero-based bucket index `tau`.
    pub bucket_index: usize,
    /// Zero-based input bar index completing bucket `tau`.
    pub end_bar_index: usize,
    /// Rolling VPIN value in `[0, 1]`.
    pub vpin: f64,
    /// Full-sample empirical CDF rank `F(VPIN_tau)` in `(0, 1]`.
    pub cdf_full_sample: f64,
    /// Expanding-window real-time empirical CDF `F_{<= tau}(VPIN_tau)` in `(0, 1]`.
    pub cdf_expanding: f64,
}

/// Complete output from VPIN estimation.
#[derive(Debug, Clone)]
pub struct VpinResult {
    /// Volume bucket size `V` used.
    pub bucket_volume: f64,
    /// Rolling bucket window `n` used.
    pub window_buckets: usize,
    /// Standard deviation `sigma_{Delta P}` used for BVC standardization (`0.0` in exact-volume mode).
    pub sigma_dp: f64,
    /// Number of input bars processed.
    pub n_bars_processed: usize,
    /// Total number of complete volume buckets formed (`K`).
    pub n_buckets_completed: usize,
    /// Residual volume left in the incomplete final bucket (excluded from `buckets`).
    pub trailing_volume_discarded: f64,
    /// All completed equal-volume buckets.
    pub buckets: Vec<VolumeBucket>,
    /// Rolling VPIN observations of length `K - n + 1`.
    pub series: Vec<VpinObservation>,
    /// Sample mean of the VPIN series.
    pub mean_vpin: f64,
    /// Sample standard deviation (DOF `N - 1`) of the VPIN series.
    pub std_vpin: f64,
    /// Maximum observed VPIN.
    pub max_vpin: f64,
    /// Minimum observed VPIN.
    pub min_vpin: f64,
}

enum BvcEvaluator {
    Normal,
    StudentT(StudentTCdfCache),
}

impl BvcEvaluator {
    fn new(dist: BvcDistribution) -> Result<Self> {
        match dist {
            BvcDistribution::Normal => Ok(Self::Normal),
            BvcDistribution::StudentT { df } => Ok(Self::StudentT(StudentTCdfCache::new(df)?)),
        }
    }

    #[inline]
    fn eval(&self, z: f64) -> Result<f64> {
        match self {
            Self::Normal => norm_cdf(z),
            Self::StudentT(cache) => cache.cdf(z),
        }
    }
}

fn eval_bvc_in_place(
    buf: &mut [f64],
    inv_sigma: f64,
    dist: BvcDistribution,
    num_threads: usize,
) -> Result<()> {
    let eval = BvcEvaluator::new(dist)?;
    let n = buf.len();
    let n_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    let min_parallel = match dist {
        BvcDistribution::Normal => 65_536,
        BvcDistribution::StudentT { .. } => 4_096,
    };
    if n_threads == 1 || n < min_parallel {
        for slot in buf.iter_mut() {
            *slot = eval.eval(*slot * inv_sigma)?;
        }
        return Ok(());
    }

    let chunk_size = n.div_ceil(n_threads);
    let eval_ref = &eval;
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        for chunk in buf.chunks_mut(chunk_size) {
            handles.push(scope.spawn(move || -> Result<()> {
                for slot in chunk.iter_mut() {
                    *slot = eval_ref.eval(*slot * inv_sigma)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => {
                    return Err(MicrostructError::NumericalInstability {
                        context: "vpin::eval_bvc_in_place",
                        detail: "worker thread terminated unexpectedly".to_string(),
                    });
                }
            }
        }
        Ok(())
    })
}

fn eval_bvc_batch(
    dps: &[f64],
    inv_sigma: f64,
    dist: BvcDistribution,
    num_threads: usize,
) -> Result<Vec<f64>> {
    let mut probs = dps.to_vec();
    eval_bvc_in_place(&mut probs, inv_sigma, dist, num_threads)?;
    Ok(probs)
}

/// Fenwick tree (Binary Indexed Tree) for exact `O(S log S)` expanding empirical CDFs.
struct FenwickTree {
    tree: Vec<usize>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0; size + 1],
        }
    }

    fn add(&mut self, mut idx: usize, delta: usize) {
        let n = self.tree.len();
        while idx < n {
            self.tree[idx] += delta;
            idx += idx & idx.wrapping_neg();
        }
    }

    fn prefix_sum(&self, mut idx: usize) -> usize {
        let mut sum = 0usize;
        while idx > 0 {
            sum += self.tree[idx];
            idx -= idx & idx.wrapping_neg();
        }
        sum
    }
}

fn finalize_vpin_from_buckets(
    buckets: Vec<VolumeBucket>,
    bucket_volume: f64,
    window_buckets: usize,
    sigma_dp: f64,
    n_bars_processed: usize,
    trailing_volume_discarded: f64,
) -> Result<VpinResult> {
    let k = buckets.len();
    if k < window_buckets {
        return Err(MicrostructError::InsufficientObservations {
            required: window_buckets,
            actual: k,
            context: "vpin::finalize_vpin_from_buckets",
        });
    }

    let n_obs = k - window_buckets + 1;
    let denom = (window_buckets as f64) * bucket_volume;
    let oi: Vec<f64> = buckets.iter().map(|b| b.order_imbalance).collect();

    let mut raw_vpins = Vec::with_capacity(n_obs);
    if window_buckets <= 16 {
        for start in 0..n_obs {
            let s = sum_unrolled4_compensated(&oi[start..start + window_buckets]);
            raw_vpins.push((s / denom).clamp(0.0, 1.0));
        }
    } else {
        let mut window_sum = sum_unrolled4_compensated(&oi[0..window_buckets]);
        raw_vpins.push((window_sum / denom).clamp(0.0, 1.0));
        for start in 1..n_obs {
            if start % 128 == 0 {
                window_sum = sum_unrolled4_compensated(&oi[start..start + window_buckets]);
            } else {
                window_sum += oi[start + window_buckets - 1] - oi[start - 1];
            }
            raw_vpins.push((window_sum / denom).clamp(0.0, 1.0));
        }
    }

    // Sorted array for exact full-sample CDF and coordinate compression for expanding CDF.
    let mut sorted_all = raw_vpins.clone();
    sorted_all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut unique_vals = sorted_all.clone();
    unique_vals.dedup();
    let mut bit = FenwickTree::new(unique_vals.len());

    let mut series = Vec::with_capacity(n_obs);
    let mut min_vpin = f64::INFINITY;
    let mut max_vpin = f64::NEG_INFINITY;

    for (idx, &v) in raw_vpins.iter().enumerate() {
        if v < min_vpin {
            min_vpin = v;
        }
        if v > max_vpin {
            max_vpin = v;
        }
        let tau = idx + window_buckets - 1;
        let full_count = sorted_all.partition_point(|&x| x <= v);
        let cdf_full_sample = (full_count as f64) / (n_obs as f64);

        let rank_1based = unique_vals.partition_point(|&x| x < v) + 1;
        bit.add(rank_1based, 1);
        let exp_count = bit.prefix_sum(rank_1based);
        let cdf_expanding = (exp_count as f64) / ((idx + 1) as f64);

        series.push(VpinObservation {
            bucket_index: tau,
            end_bar_index: buckets[tau].end_bar_index,
            vpin: v,
            cdf_full_sample,
            cdf_expanding,
        });
    }

    let (mean_vpin, std_vpin) = if n_obs >= 2 {
        let (m, var) = welford_mean_var(&raw_vpins, 1)?;
        (m, var.sqrt())
    } else {
        (raw_vpins[0], 0.0)
    };

    Ok(VpinResult {
        bucket_volume,
        window_buckets,
        sigma_dp,
        n_bars_processed,
        n_buckets_completed: k,
        trailing_volume_discarded,
        buckets,
        series,
        mean_vpin,
        std_vpin,
        max_vpin,
        min_vpin,
    })
}

fn bucket_signed_stream(
    buy_volumes: &[f64],
    sell_volumes: &[f64],
    closes: &[f64],
    bar_indices: &[usize],
    bucket_volume: f64,
) -> (Vec<VolumeBucket>, f64) {
    let mut buckets = Vec::new();
    let mut curr_buy = 0.0;
    let mut curr_sell = 0.0;
    let mut curr_vol = 0.0;
    let tol = 1e-12 * bucket_volume;

    for idx in 0..buy_volumes.len() {
        let b_v = buy_volumes[idx];
        let s_v = sell_volumes[idx];
        let bar_total = b_v + s_v;
        if bar_total <= 0.0 {
            continue;
        }
        let buy_frac = b_v / bar_total;
        let sell_frac = s_v / bar_total;
        let close = closes[idx];
        let orig_bar_idx = bar_indices[idx];

        let mut rem = bar_total;
        while rem > 0.0 {
            let need = bucket_volume - curr_vol;
            if rem < need - tol {
                curr_buy += rem * buy_frac;
                curr_sell += rem * sell_frac;
                curr_vol += rem;
                break;
            } else {
                let exact_match = (rem - need).abs() <= tol;
                let take = if exact_match { rem } else { need };
                let b_final = curr_buy + take * buy_frac;
                let s_final = curr_sell + take * sell_frac;
                let total_final = b_final + s_final;
                buckets.push(VolumeBucket {
                    bucket_index: buckets.len(),
                    buy_volume: b_final,
                    sell_volume: s_final,
                    total_volume: total_final,
                    order_imbalance: (b_final - s_final).abs(),
                    close_price: close,
                    end_bar_index: orig_bar_idx,
                });
                curr_buy = 0.0;
                curr_sell = 0.0;
                curr_vol = 0.0;
                if exact_match {
                    break;
                }
                rem -= need;
            }
        }
    }

    (buckets, curr_vol)
}

fn bucket_prob_stream(
    bars: &[OhlcvBar],
    bar_offset: usize,
    p_buys: &[f64],
    bucket_volume: f64,
) -> (Vec<VolumeBucket>, f64) {
    let mut buckets = Vec::new();
    let mut curr_buy = 0.0;
    let mut curr_sell = 0.0;
    let mut curr_vol = 0.0;
    let tol = 1e-12 * bucket_volume;

    for (idx, &p_buy) in p_buys.iter().enumerate() {
        let orig_bar_idx = idx + bar_offset;
        let bar = &bars[orig_bar_idx];
        let bar_total = bar.volume;
        if bar_total <= 0.0 {
            continue;
        }
        let buy_frac = p_buy;
        let sell_frac = 1.0 - p_buy;
        let close = bar.close;

        let mut rem = bar_total;
        while rem > 0.0 {
            let need = bucket_volume - curr_vol;
            if rem < need - tol {
                curr_buy += rem * buy_frac;
                curr_sell += rem * sell_frac;
                curr_vol += rem;
                break;
            } else {
                let exact_match = (rem - need).abs() <= tol;
                let take = if exact_match { rem } else { need };
                let b_final = curr_buy + take * buy_frac;
                let s_final = curr_sell + take * sell_frac;
                let total_final = b_final + s_final;
                buckets.push(VolumeBucket {
                    bucket_index: buckets.len(),
                    buy_volume: b_final,
                    sell_volume: s_final,
                    total_volume: total_final,
                    order_imbalance: (b_final - s_final).abs(),
                    close_price: close,
                    end_bar_index: orig_bar_idx,
                });
                curr_buy = 0.0;
                curr_sell = 0.0;
                curr_vol = 0.0;
                if exact_match {
                    break;
                }
                rem -= need;
            }
        }
    }

    (buckets, curr_vol)
}

fn bucket_prob_stream_soa(
    closes: &[f64],
    volumes: &[f64],
    bar_offset: usize,
    p_buys: &[f64],
    bucket_volume: f64,
) -> (Vec<VolumeBucket>, f64) {
    let mut buckets = Vec::with_capacity(256);
    let mut curr_buy = 0.0;
    let mut curr_sell = 0.0;
    let mut curr_vol = 0.0;
    let tol = 1e-12 * bucket_volume;

    for (idx, &p_buy) in p_buys.iter().enumerate() {
        let orig_bar_idx = idx + bar_offset;
        let bar_total = volumes[orig_bar_idx];
        if bar_total <= 0.0 {
            continue;
        }
        let buy_frac = p_buy;
        let sell_frac = 1.0 - p_buy;
        let close = closes[orig_bar_idx];

        let mut rem = bar_total;
        while rem > 0.0 {
            let need = bucket_volume - curr_vol;
            if rem < need - tol {
                curr_buy += rem * buy_frac;
                curr_sell += rem * sell_frac;
                curr_vol += rem;
                break;
            } else {
                let exact_match = (rem - need).abs() <= tol;
                let take = if exact_match { rem } else { need };
                let b_final = curr_buy + take * buy_frac;
                let s_final = curr_sell + take * sell_frac;
                let total_final = b_final + s_final;
                buckets.push(VolumeBucket {
                    bucket_index: buckets.len(),
                    buy_volume: b_final,
                    sell_volume: s_final,
                    total_volume: total_final,
                    order_imbalance: (b_final - s_final).abs(),
                    close_price: close,
                    end_bar_index: orig_bar_idx,
                });
                curr_buy = 0.0;
                curr_sell = 0.0;
                curr_vol = 0.0;
                if exact_match {
                    break;
                }
                rem -= need;
            }
        }
    }

    (buckets, curr_vol)
}

/// Estimates VPIN directly over contiguous SoA price/volume slices with in-place BVC evaluation,
/// eliminating `OhlcvBar` packing and duplicate probability vector allocations.
pub fn estimate_vpin_from_soa_with_threads(
    opens: &[f64],
    closes: &[f64],
    volumes: &[f64],
    taker_buy: Option<&[f64]>,
    config: &VpinConfig,
    num_threads: usize,
) -> Result<VpinResult> {
    const CTX: &str = "vpin::estimate_vpin_from_soa_with_threads";
    let n = closes.len();
    if opens.len() != n || volumes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!(
                "opens={}, closes={n}, volumes={}",
                opens.len(),
                volumes.len()
            ),
            context: CTX,
        });
    }
    if !config.bucket_volume.is_finite() || config.bucket_volume <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: CTX,
            detail: format!(
                "bucket_volume must be finite and > 0, got {}",
                config.bucket_volume
            ),
        });
    }
    if config.window_buckets == 0 {
        return Err(MicrostructError::InvalidInput {
            context: CTX,
            detail: "window_buckets must be >= 1".to_string(),
        });
    }
    if let BvcDistribution::StudentT { df } = config.distribution {
        if !df.is_finite() || df <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
    }
    if let Some(s) = config.sigma_override {
        if !s.is_finite() || s <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("sigma_override must be finite and > 0, got {s}"),
            });
        }
    }
    if n == 0 {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: CTX,
        });
    }
    for i in 0..n {
        if !opens[i].is_finite() || !closes[i].is_finite() || !volumes[i].is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: CTX,
                index: Some(i),
            });
        }
        if opens[i] <= 0.0 || closes[i] <= 0.0 || volumes[i] < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: CTX,
                detail: format!("invalid OHLCV value at bar {i}"),
            });
        }
    }

    if matches!(config.bvc_mode, BvcMode::ExactSignedVolume) {
        let tb = taker_buy.ok_or_else(|| MicrostructError::InvalidInput {
            context: CTX,
            detail: "missing taker_buy_volume slice in ExactSignedVolume mode".to_string(),
        })?;
        if tb.len() != n {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("length {n}"),
                actual: format!("length {}", tb.len()),
                context: CTX,
            });
        }
        let mut buys = Vec::with_capacity(n);
        let mut sells = Vec::with_capacity(n);
        for i in 0..n {
            if !tb[i].is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: CTX,
                    index: Some(i),
                });
            }
            if tb[i] < 0.0 || tb[i] > volumes[i] * (1.0 + 1e-9) + 1e-12 {
                return Err(MicrostructError::InvalidInput {
                    context: CTX,
                    detail: format!("taker_buy_volume ({}) out of range at bar {i}", tb[i]),
                });
            }
            let bc = tb[i].min(volumes[i]);
            buys.push(bc);
            sells.push((volumes[i] - bc).max(0.0));
        }
        return estimate_vpin_from_signed_volume(
            &buys,
            &sells,
            closes,
            config.bucket_volume,
            config.window_buckets,
        );
    }

    if !matches!(config.bvc_mode, BvcMode::TimeBar) {
        let mut bars = Vec::with_capacity(n);
        for i in 0..n {
            bars.push(OhlcvBar {
                timestamp: String::new(),
                open: opens[i],
                high: opens[i].max(closes[i]),
                low: opens[i].min(closes[i]),
                close: closes[i],
                volume: volumes[i],
                taker_buy_volume: taker_buy.map(|t| t[i]),
            });
        }
        return estimate_vpin_with_threads(&bars, config, num_threads);
    }

    let (mut buf, bar_offset): (Vec<f64>, usize) = match config.price_change_mode {
        BvcPriceChangeMode::CloseToClose => {
            let req = if config.sigma_override.is_none() {
                3
            } else {
                2
            };
            if n < req {
                return Err(MicrostructError::InsufficientObservations {
                    required: req,
                    actual: n,
                    context: CTX,
                });
            }
            let mut d = Vec::with_capacity(n - 1);
            for i in 1..n {
                d.push(closes[i] - closes[i - 1]);
            }
            (d, 1)
        }
        BvcPriceChangeMode::OpenToClose => {
            let req = if config.sigma_override.is_none() {
                2
            } else {
                1
            };
            if n < req {
                return Err(MicrostructError::InsufficientObservations {
                    required: req,
                    actual: n,
                    context: CTX,
                });
            }
            let mut d = Vec::with_capacity(n);
            for i in 0..n {
                d.push(closes[i] - opens[i]);
            }
            (d, 0)
        }
    };

    let sigma_dp = match config.sigma_override {
        Some(s) => s,
        None => {
            let (_, var) = welford_mean_var(&buf, 1)?;
            let sd = var.sqrt();
            if sd <= 0.0 || !sd.is_finite() {
                return Err(MicrostructError::DegenerateData {
                    context: CTX,
                    detail: "price changes have zero variance; cannot standardize BVC".to_string(),
                });
            }
            sd
        }
    };

    eval_bvc_in_place(&mut buf, 1.0 / sigma_dp, config.distribution, num_threads)?;
    let (buckets, trailing) =
        bucket_prob_stream_soa(closes, volumes, bar_offset, &buf, config.bucket_volume);
    finalize_vpin_from_buckets(
        buckets,
        config.bucket_volume,
        config.window_buckets,
        sigma_dp,
        n,
        trailing,
    )
}

/// Estimates VPIN from time-ordered OHLCV bars using Bulk Volume Classification or exact taker volume.
pub fn estimate_vpin(bars: &[OhlcvBar], config: &VpinConfig) -> Result<VpinResult> {
    estimate_vpin_with_threads(bars, config, 1)
}

/// Estimates VPIN from time-ordered OHLCV bars, parallelizing BVC CDF evaluations across
/// `num_threads` (`0` = available parallelism) on large bar streams via `std::thread::scope`.
pub fn estimate_vpin_with_threads(
    bars: &[OhlcvBar],
    config: &VpinConfig,
    num_threads: usize,
) -> Result<VpinResult> {
    if !config.bucket_volume.is_finite() || config.bucket_volume <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "vpin::estimate_vpin",
            detail: format!(
                "bucket_volume must be finite and > 0, got {}",
                config.bucket_volume
            ),
        });
    }
    if config.window_buckets == 0 {
        return Err(MicrostructError::InvalidInput {
            context: "vpin::estimate_vpin",
            detail: "window_buckets must be >= 1".to_string(),
        });
    }
    if let BvcDistribution::StudentT { df } = config.distribution {
        if !df.is_finite() || df <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "vpin::estimate_vpin",
                detail: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
    }
    if let Some(s) = config.sigma_override {
        if !s.is_finite() || s <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "vpin::estimate_vpin",
                detail: format!("sigma_override must be finite and > 0, got {s}"),
            });
        }
    }
    if bars.is_empty() {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "vpin::estimate_vpin",
        });
    }

    for (idx, b) in bars.iter().enumerate() {
        if !b.open.is_finite()
            || !b.high.is_finite()
            || !b.low.is_finite()
            || !b.close.is_finite()
            || !b.volume.is_finite()
        {
            return Err(MicrostructError::NonFiniteValue {
                context: "vpin::estimate_vpin",
                index: Some(idx),
            });
        }
        if b.close <= 0.0 || b.open <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "vpin::estimate_vpin",
                detail: format!("prices must be > 0 at bar {idx}"),
            });
        }
        if b.volume < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "vpin::estimate_vpin",
                detail: format!("volume must be >= 0 at bar {idx}, got {}", b.volume),
            });
        }
    }

    match config.bvc_mode {
        BvcMode::ExactSignedVolume => {
            let mut buys = Vec::with_capacity(bars.len());
            let mut sells = Vec::with_capacity(bars.len());
            let mut closes = Vec::with_capacity(bars.len());
            for (idx, b) in bars.iter().enumerate() {
                let tb = b
                    .taker_buy_volume
                    .ok_or_else(|| MicrostructError::InvalidInput {
                        context: "vpin::estimate_vpin",
                        detail: format!(
                            "missing taker_buy_volume at bar {idx} in ExactSignedVolume mode"
                        ),
                    })?;
                if !tb.is_finite() {
                    return Err(MicrostructError::NonFiniteValue {
                        context: "vpin::estimate_vpin",
                        index: Some(idx),
                    });
                }
                if tb < 0.0 || tb > b.volume * (1.0 + 1e-9) + 1e-12 {
                    return Err(MicrostructError::InvalidInput {
                        context: "vpin::estimate_vpin",
                        detail: format!(
                            "taker_buy_volume ({tb}) out of [0, volume={}] at bar {idx}",
                            b.volume
                        ),
                    });
                }
                let buy_clamped = tb.min(b.volume);
                buys.push(buy_clamped);
                sells.push((b.volume - buy_clamped).max(0.0));
                closes.push(b.close);
            }
            estimate_vpin_from_signed_volume(
                &buys,
                &sells,
                &closes,
                config.bucket_volume,
                config.window_buckets,
            )
        }
        BvcMode::TimeBar => {
            let (dps, bar_offset): (Vec<f64>, usize) = match config.price_change_mode {
                BvcPriceChangeMode::CloseToClose => {
                    if bars.len() < 3 && config.sigma_override.is_none() {
                        return Err(MicrostructError::InsufficientObservations {
                            required: 3,
                            actual: bars.len(),
                            context: "vpin::estimate_vpin",
                        });
                    }
                    if bars.len() < 2 {
                        return Err(MicrostructError::InsufficientObservations {
                            required: 2,
                            actual: bars.len(),
                            context: "vpin::estimate_vpin",
                        });
                    }
                    let mut d = Vec::with_capacity(bars.len() - 1);
                    for i in 1..bars.len() {
                        d.push(bars[i].close - bars[i - 1].close);
                    }
                    (d, 1)
                }
                BvcPriceChangeMode::OpenToClose => {
                    if bars.len() < 2 && config.sigma_override.is_none() {
                        return Err(MicrostructError::InsufficientObservations {
                            required: 2,
                            actual: bars.len(),
                            context: "vpin::estimate_vpin",
                        });
                    }
                    let mut d = Vec::with_capacity(bars.len());
                    for b in bars {
                        d.push(b.close - b.open);
                    }
                    (d, 0)
                }
            };

            let sigma_dp = match config.sigma_override {
                Some(s) => s,
                None => {
                    let (_, var) = welford_mean_var(&dps, 1)?;
                    let sd = var.sqrt();
                    if sd <= 0.0 || !sd.is_finite() {
                        return Err(MicrostructError::DegenerateData {
                            context: "vpin::estimate_vpin",
                            detail: "price changes have zero variance; cannot standardize BVC"
                                .to_string(),
                        });
                    }
                    sd
                }
            };

            let p_buys = eval_bvc_batch(&dps, 1.0 / sigma_dp, config.distribution, num_threads)?;
            let (buckets, trailing) =
                bucket_prob_stream(bars, bar_offset, &p_buys, config.bucket_volume);
            finalize_vpin_from_buckets(
                buckets,
                config.bucket_volume,
                config.window_buckets,
                sigma_dp,
                bars.len(),
                trailing,
            )
        }
        BvcMode::VolumeBucket => {
            // First aggregate bars into equal-volume buckets of size V.
            let mut raw_closes = Vec::new();
            let mut raw_bar_indices = Vec::new();
            let mut curr_vol = 0.0;
            let v_target = config.bucket_volume;
            let tol = 1e-12 * v_target;

            for (bar_idx, b) in bars.iter().enumerate() {
                let mut rem = b.volume;
                if rem <= 0.0 {
                    continue;
                }
                while rem > 0.0 {
                    let need = v_target - curr_vol;
                    if rem < need - tol {
                        curr_vol += rem;
                        break;
                    } else {
                        let exact_match = (rem - need).abs() <= tol;
                        raw_closes.push(b.close);
                        raw_bar_indices.push(bar_idx);
                        curr_vol = 0.0;
                        if exact_match {
                            break;
                        }
                        rem -= need;
                    }
                }
            }

            if raw_closes.len() < 3 && config.sigma_override.is_none() {
                return Err(MicrostructError::InsufficientObservations {
                    required: 3,
                    actual: raw_closes.len(),
                    context: "vpin::estimate_vpin(VolumeBucket)",
                });
            }
            if raw_closes.len() < 2 {
                return Err(MicrostructError::InsufficientObservations {
                    required: 2,
                    actual: raw_closes.len(),
                    context: "vpin::estimate_vpin(VolumeBucket)",
                });
            }

            let mut dps = Vec::with_capacity(raw_closes.len() - 1);
            for i in 1..raw_closes.len() {
                dps.push(raw_closes[i] - raw_closes[i - 1]);
            }
            let sigma_dp = match config.sigma_override {
                Some(s) => s,
                None => {
                    let (_, var) = welford_mean_var(&dps, 1)?;
                    let sd = var.sqrt();
                    if sd <= 0.0 || !sd.is_finite() {
                        return Err(MicrostructError::DegenerateData {
                            context: "vpin::estimate_vpin(VolumeBucket)",
                            detail: "bucket-to-bucket price changes have zero variance".to_string(),
                        });
                    }
                    sd
                }
            };

            let p_buys = eval_bvc_batch(&dps, 1.0 / sigma_dp, config.distribution, num_threads)?;
            let mut buckets = Vec::with_capacity(dps.len());
            for (idx, &p_buy) in p_buys.iter().enumerate() {
                let buy_vol = v_target * p_buy;
                let sell_vol = v_target * (1.0 - p_buy);
                buckets.push(VolumeBucket {
                    bucket_index: idx,
                    buy_volume: buy_vol,
                    sell_volume: sell_vol,
                    total_volume: v_target,
                    order_imbalance: (buy_vol - sell_vol).abs(),
                    close_price: raw_closes[idx + 1],
                    end_bar_index: raw_bar_indices[idx + 1],
                });
            }

            finalize_vpin_from_buckets(
                buckets,
                v_target,
                config.window_buckets,
                sigma_dp,
                bars.len(),
                curr_vol,
            )
        }
    }
}

/// Estimates VPIN directly from pre-classified per-bar `(buy_volume, sell_volume, close_price)` slices.
pub fn estimate_vpin_from_signed_volume(
    buy_volumes: &[f64],
    sell_volumes: &[f64],
    closes: &[f64],
    bucket_volume: f64,
    window_buckets: usize,
) -> Result<VpinResult> {
    let n = buy_volumes.len();
    if sell_volumes.len() != n || closes.len() != n {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("equal lengths ({n})"),
            actual: format!(
                "buy={}, sell={}, closes={}",
                n,
                sell_volumes.len(),
                closes.len()
            ),
            context: "vpin::estimate_vpin_from_signed_volume",
        });
    }
    if n == 0 {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "vpin::estimate_vpin_from_signed_volume",
        });
    }
    if !bucket_volume.is_finite() || bucket_volume <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "vpin::estimate_vpin_from_signed_volume",
            detail: format!("bucket_volume must be finite and > 0, got {bucket_volume}"),
        });
    }
    if window_buckets == 0 {
        return Err(MicrostructError::InvalidInput {
            context: "vpin::estimate_vpin_from_signed_volume",
            detail: "window_buckets must be >= 1".to_string(),
        });
    }
    for i in 0..n {
        if !buy_volumes[i].is_finite() || !sell_volumes[i].is_finite() || !closes[i].is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "vpin::estimate_vpin_from_signed_volume",
                index: Some(i),
            });
        }
        if buy_volumes[i] < 0.0 || sell_volumes[i] < 0.0 || closes[i] <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "vpin::estimate_vpin_from_signed_volume",
                detail: format!("invalid signed volume or close at index {i}"),
            });
        }
    }

    let bar_indices: Vec<usize> = (0..n).collect();
    let (buckets, trailing) = bucket_signed_stream(
        buy_volumes,
        sell_volumes,
        closes,
        &bar_indices,
        bucket_volume,
    );
    finalize_vpin_from_buckets(buckets, bucket_volume, window_buckets, 0.0, n, trailing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn test_vpin_exact_signed_volume_and_bar_splitting() -> Result<()> {
        // 4 bars, each volume 500 (400 buy, 100 sell) -> bucket_volume 200 -> 10 exact buckets,
        // each with |160 - 40| = 120 -> VPIN = 120 / 200 = 0.6 identically.
        let buys = vec![400.0; 4];
        let sells = vec![100.0; 4];
        let closes = vec![100.0, 101.0, 102.0, 103.0];
        let res = estimate_vpin_from_signed_volume(&buys, &sells, &closes, 200.0, 5)?;
        assert_eq!(res.n_buckets_completed, 10);
        assert!(res.trailing_volume_discarded < 1e-12);
        assert_eq!(res.series.len(), 6);
        for obs in &res.series {
            assert!((obs.vpin - 0.6).abs() < 1e-14);
            assert!((obs.cdf_full_sample - 1.0).abs() < 1e-14);
            assert!((obs.cdf_expanding - 1.0).abs() < 1e-14);
        }
        Ok(())
    }

    #[test]
    fn test_vpin_normal_and_student_t_bvc() -> Result<()> {
        let mut rng = Rng::from_seed(2026);
        let mut price = 100.0;
        let mut bars = Vec::with_capacity(500);
        for i in 0..500 {
            let open = price;
            let dp = 0.25 * rng.standard_normal();
            price = (price + dp).max(1.0);
            let vol = 50.0 + 20.0 * rng.next_f64();
            bars.push(OhlcvBar {
                timestamp: format!("{i}"),
                open,
                high: open.max(price) + 0.1,
                low: (open.min(price) - 0.1).max(0.5),
                close: price,
                volume: vol,
                taker_buy_volume: Some(0.5 * vol),
            });
        }
        let cfg_norm = VpinConfig {
            bucket_volume: 300.0,
            window_buckets: 20,
            distribution: BvcDistribution::Normal,
            ..VpinConfig::default()
        };
        let r_norm = estimate_vpin(&bars, &cfg_norm)?;
        assert!(r_norm.mean_vpin > 0.0 && r_norm.mean_vpin < 1.0);
        assert!(r_norm.n_buckets_completed >= 20);

        let cfg_t = VpinConfig {
            distribution: BvcDistribution::StudentT { df: 0.25 },
            ..cfg_norm
        };
        let r_t = estimate_vpin(&bars, &cfg_t)?;
        assert!(r_t.mean_vpin > 0.0 && r_t.mean_vpin < 1.0);
        assert_eq!(r_t.n_buckets_completed, r_norm.n_buckets_completed);
        Ok(())
    }
}
