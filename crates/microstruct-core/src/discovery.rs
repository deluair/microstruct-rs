//! Multi-market VECM price discovery: Hasbrouck (1995) Information Shares,
//! Gonzalo & Granger (1995) Permanent-Transitory Component Shares, and
//! Lien & Shrestha (2009) Modified Information Shares.

use crate::error::{MicrostructError, Result};
use crate::linalg::{cholesky_lower_in_place_unchecked, dot, dot_unrolled4_compensated, Matrix};
use crate::rng::Rng;
use crate::special::neumaier_sum;

/// Lag-order selection rule for the cointegrated VECM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LagSelection {
    /// Fixed number of lagged difference terms `K >= 0` (corresponding to `VAR(K + 1)` in levels).
    Fixed(usize),
    /// Minimize Akaike Information Criterion over `K in 0..=max_lags` on a common sample.
    Aic {
        /// Maximum candidate VECM lag order `K_max`.
        max_lags: usize,
    },
    /// Minimize Schwarz Bayesian Information Criterion over `K in 0..=max_lags` on a common sample.
    Bic {
        /// Maximum candidate VECM lag order `K_max`.
        max_lags: usize,
    },
    /// Minimize Hannan-Quinn Information Criterion over `K in 0..=max_lags` on a common sample.
    Hqic {
        /// Maximum candidate VECM lag order `K_max`.
        max_lags: usize,
    },
}

/// Residual covariance degrees-of-freedom convention for VECM estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofCorrection {
    /// Finite-sample unbiased OLS divisor `T_eff - P` (default).
    FiniteSample,
    /// Maximum likelihood divisor `T_eff`.
    Mle,
}

/// Configuration for [`estimate_price_discovery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriceDiscoveryConfig {
    /// Lag selection rule (`Fixed`, `Aic`, `Bic`, or `Hqic`).
    pub lag_selection: LagSelection,
    /// Whether to include an unrestricted constant vector `c` in the VECM (default `true`).
    pub include_intercept: bool,
    /// Innovation covariance degrees-of-freedom divisor.
    pub dof_correction: DofCorrection,
    /// Maximum number of venues `N` for exhaustive `N!` permutation evaluation (default `7`).
    pub max_exact_permutation_venues: usize,
    /// Number of deterministic random permutations used when `N > max_exact_permutation_venues`.
    pub mc_permutations: usize,
    /// Deterministic PRNG seed for Monte Carlo permutations when `N > max_exact_permutation_venues`.
    pub seed: u64,
}

impl Default for PriceDiscoveryConfig {
    fn default() -> Self {
        Self {
            lag_selection: LagSelection::Bic { max_lags: 10 },
            include_intercept: true,
            dof_correction: DofCorrection::FiniteSample,
            max_exact_permutation_venues: 7,
            mc_permutations: 5_000,
            seed: 42,
        }
    }
}

/// Estimated cointegrated VECM parameters and diagnostics.
#[derive(Debug, Clone)]
pub struct VecmEstimate {
    /// Number of markets/venues `N >= 2`.
    pub n_venues: usize,
    /// Selected VECM lag order `K` (`VAR(K + 1)` in levels).
    pub lags: usize,
    /// Effective regression sample size `T_eff = T - K - 1`.
    pub t_eff: usize,
    /// Number of regressors per equation `P = (N - 1) + K * N + include_intercept`.
    pub n_regressors: usize,
    /// Speed-of-adjustment matrix `alpha` of shape `N x (N - 1)`.
    pub alpha: Matrix,
    /// Short-run lagged difference matrices `Gamma_1, ..., Gamma_K`, each `N x N`.
    pub gamma_lags: Vec<Matrix>,
    /// Optional intercept vector `c` of length `N`.
    pub intercept: Option<Vec<f64>>,
    /// Innovation covariance matrix `Omega` of shape `N x N`.
    pub omega: Matrix,
    /// Regression residuals `E` of shape `T_eff x N`.
    pub residuals: Matrix,
    /// Akaike Information Criterion evaluated using MLE covariance.
    pub aic: f64,
    /// Bayesian Information Criterion evaluated using MLE covariance.
    pub bic: f64,
    /// Hannan-Quinn Information Criterion evaluated using MLE covariance.
    pub hqic: f64,
}

/// Per-venue price discovery shares across Hasbrouck, Gonzalo-Granger, and Lien-Shrestha metrics.
#[derive(Debug, Clone)]
pub struct MarketShare {
    /// Zero-based venue index.
    pub venue_index: usize,
    /// Human-readable venue label.
    pub venue_name: String,
    /// Hasbrouck (1995) lower bound `min_pi IS_i^(pi)`.
    pub hasbrouck_lower: f64,
    /// Hasbrouck (1995) upper bound `max_pi IS_i^(pi)`.
    pub hasbrouck_upper: f64,
    /// Hasbrouck (1995) midpoint `(lower + upper) / 2`.
    pub hasbrouck_mid: f64,
    /// Mean Hasbrouck Information Share across all evaluated permutations.
    pub hasbrouck_mean: f64,
    /// Closed-form Hasbrouck share when venue `i` is ordered first in Cholesky factorization.
    pub hasbrouck_first_pos: f64,
    /// Closed-form Hasbrouck share when venue `i` is ordered last in Cholesky factorization.
    pub hasbrouck_last_pos: f64,
    /// Gonzalo & Granger (1995) Permanent-Transitory Component Share `CS_i^GG`.
    pub gonzalo_granger: f64,
    /// Lien & Shrestha (2009) order-invariant Modified Information Share `MIS_i`.
    pub modified_is: f64,
}

/// Complete output from multi-market VECM price discovery analysis.
#[derive(Debug, Clone)]
pub struct PriceDiscoveryResult {
    /// Estimated VECM specification.
    pub vecm: VecmEstimate,
    /// Unit-norm left null-space vector `alpha_perp` (`alpha^T * alpha_perp = 0`).
    pub alpha_perp: Vec<f64>,
    /// Common row vector `psi` of the long-run VMA(infinity) impact matrix `Psi(1) = 1_N * psi^T`.
    pub psi: Vec<f64>,
    /// Permanent efficient-price innovation variance `psi^T * Omega * psi`.
    pub permanent_variance: f64,
    /// True if all `N!` permutations were enumerated exhaustively.
    pub exact_permutations: bool,
    /// Number of Cholesky orderings evaluated.
    pub n_permutations_evaluated: usize,
    /// Per-venue price discovery metrics in input venue order.
    pub shares: Vec<MarketShare>,
}

/// Computes residuals `E = Y - X * B` and Gram matrix `E^T * E` without intermediate transposes.
fn compute_residuals_and_gram(
    x_mat: &Matrix,
    b_hat: &Matrix,
    y_mat: &Matrix,
    store_residuals: bool,
) -> Result<(Matrix, Matrix)> {
    let t_eff = x_mat.rows();
    let p_reg = x_mat.cols();
    let n = y_mat.cols();
    let x_slice = x_mat.as_slice();
    let y_slice = y_mat.as_slice();
    let b_t = b_hat.transpose();
    let bt_slice = b_t.as_slice();

    if store_residuals {
        let mut res_data = vec![0.0; t_eff * n];
        for row in 0..t_eff {
            let x_row = &x_slice[row * p_reg..(row + 1) * p_reg];
            let y_row = &y_slice[row * n..(row + 1) * n];
            let r_row = &mut res_data[row * n..(row + 1) * n];
            for j in 0..n {
                let b_col = &bt_slice[j * p_reg..(j + 1) * p_reg];
                r_row[j] = y_row[j] - dot_unrolled4_compensated(x_row, b_col);
            }
        }
        let residuals = Matrix::from_row_major(t_eff, n, res_data)?;
        let ete = residuals.gram_ata();
        Ok((residuals, ete))
    } else {
        // Streaming zero-residual-matrix path used during AIC/BIC/HQIC lag selection.
        const BLOCK: usize = 256;
        let tri_len = n * (n + 1) / 2;
        let mut sum = vec![0.0; tri_len];
        let mut comp = vec![0.0; tri_len];
        let mut blk = vec![0.0; tri_len];
        let mut e_row = vec![0.0; n];

        let mut row = 0usize;
        while row < t_eff {
            let end = (row + BLOCK).min(t_eff);
            blk.fill(0.0);
            for r in row..end {
                let x_row = &x_slice[r * p_reg..(r + 1) * p_reg];
                let y_row = &y_slice[r * n..(r + 1) * n];
                for j in 0..n {
                    let b_col = &bt_slice[j * p_reg..(j + 1) * p_reg];
                    e_row[j] = y_row[j] - dot_unrolled4_compensated(x_row, b_col);
                }
                let mut idx = 0usize;
                for i in 0..n {
                    let ei = e_row[i];
                    for &ej in &e_row[i..n] {
                        blk[idx] += ei * ej;
                        idx += 1;
                    }
                }
            }
            for idx in 0..tri_len {
                let s = sum[idx];
                let b = blk[idx];
                let t = s + b;
                if s.abs() >= b.abs() {
                    comp[idx] += (s - t) + b;
                } else {
                    comp[idx] += (b - t) + s;
                }
                sum[idx] = t;
            }
            row = end;
        }

        let mut ete_data = vec![0.0; n * n];
        let mut idx = 0usize;
        for i in 0..n {
            for j in i..n {
                let v = sum[idx] + comp[idx];
                ete_data[i * n + j] = v;
                ete_data[j * n + i] = v;
                idx += 1;
            }
        }
        Ok((Matrix::zeros(0, n), Matrix::from_row_major(n, n, ete_data)?))
    }
}

fn estimate_vecm_from_offset(
    prices: &Matrix,
    start_row: usize,
    lags: usize,
    include_intercept: bool,
    dof_correction: DofCorrection,
    store_residuals: bool,
) -> Result<VecmEstimate> {
    let total_rows = prices.rows();
    if start_row >= total_rows {
        return Err(MicrostructError::InsufficientObservations {
            required: start_row + 1,
            actual: total_rows,
            context: "discovery::estimate_vecm",
        });
    }
    let t_total = total_rows - start_row;
    let n = prices.cols();
    if n < 2 {
        return Err(MicrostructError::InvalidInput {
            context: "discovery::estimate_vecm",
            detail: format!("requires at least 2 venues/columns, got {n}"),
        });
    }
    let p_data = &prices.as_slice()[start_row * n..];
    for (idx, &v) in p_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "discovery::estimate_vecm",
                index: Some(idx),
            });
        }
    }

    let p_reg = (n - 1) + lags * n + usize::from(include_intercept);
    let min_t = lags + 1 + p_reg + 1;
    if t_total < min_t {
        return Err(MicrostructError::InsufficientObservations {
            required: min_t,
            actual: t_total,
            context: "discovery::estimate_vecm",
        });
    }
    let t_eff = t_total - lags - 1;

    let mut x_data = vec![0.0; t_eff * p_reg];
    let mut y_data = vec![0.0; t_eff * n];

    for row in 0..t_eff {
        let t = lags + 1 + row;
        let p_t = &p_data[t * n..(t + 1) * n];
        let p_tm1 = &p_data[(t - 1) * n..t * n];

        let y_row = &mut y_data[row * n..(row + 1) * n];
        for j in 0..n {
            y_row[j] = p_t[j] - p_tm1[j];
        }

        let x_row = &mut x_data[row * p_reg..(row + 1) * p_reg];
        let p0_tm1 = p_tm1[0];
        for j in 0..(n - 1) {
            x_row[j] = p0_tm1 - p_tm1[j + 1];
        }

        for k in 1..=lags {
            let p_tk = &p_data[(t - k) * n..(t - k + 1) * n];
            let p_tkm1 = &p_data[(t - k - 1) * n..(t - k) * n];
            let offset = (n - 1) + (k - 1) * n;
            for j in 0..n {
                x_row[offset + j] = p_tk[j] - p_tkm1[j];
            }
        }

        if include_intercept {
            x_row[p_reg - 1] = 1.0;
        }
    }

    let x_mat = Matrix::from_row_major(t_eff, p_reg, x_data)?;
    let y_mat = Matrix::from_row_major(t_eff, n, y_data)?;
    let b_hat = x_mat.qr_ols(&y_mat)?;

    let mut alpha = Matrix::zeros(n, n - 1);
    for i in 0..n {
        for j in 0..(n - 1) {
            alpha.set(i, j, b_hat.get(j, i)?)?;
        }
    }

    let mut gamma_lags = Vec::with_capacity(lags);
    for k in 0..lags {
        let mut gk = Matrix::zeros(n, n);
        let offset = (n - 1) + k * n;
        for i in 0..n {
            for j in 0..n {
                gk.set(i, j, b_hat.get(offset + j, i)?)?;
            }
        }
        gamma_lags.push(gk);
    }

    let intercept = if include_intercept {
        let mut c = Vec::with_capacity(n);
        for i in 0..n {
            c.push(b_hat.get(p_reg - 1, i)?);
        }
        Some(c)
    } else {
        None
    };

    let (residuals, ete) = compute_residuals_and_gram(&x_mat, &b_hat, &y_mat, store_residuals)?;
    let tf = t_eff as f64;
    let dof = match dof_correction {
        DofCorrection::FiniteSample => (t_eff - p_reg) as f64,
        DofCorrection::Mle => tf,
    };

    let mut omega_mle_data = vec![0.0; n * n];
    let mut omega_data = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let sym = 0.5 * (ete.get(i, j)? + ete.get(j, i)?);
            let v_mle = sym / tf;
            let v_dof = sym / dof;
            omega_mle_data[i * n + j] = v_mle;
            omega_mle_data[j * n + i] = v_mle;
            omega_data[i * n + j] = v_dof;
            omega_data[j * n + i] = v_dof;
        }
    }
    let omega_mle = Matrix::from_row_major(n, n, omega_mle_data)?;
    let omega = Matrix::from_row_major(n, n, omega_data)?;
    let log_det_mle = omega_mle.log_det_spd()?;

    let n_params = (n * p_reg) as f64;
    let aic = log_det_mle + 2.0 * n_params / tf;
    let bic = log_det_mle + n_params * tf.ln() / tf;
    let ln_tf = tf.ln();
    let hqic = if ln_tf > 0.0 {
        log_det_mle + 2.0 * n_params * ln_tf.ln() / tf
    } else {
        aic
    };

    Ok(VecmEstimate {
        n_venues: n,
        lags,
        t_eff,
        n_regressors: p_reg,
        alpha,
        gamma_lags,
        intercept,
        omega,
        residuals,
        aic,
        bic,
        hqic,
    })
}

/// Estimates the cointegrated VECM of fixed lag order `lags` on a `T x N` synchronous price matrix.
pub fn estimate_vecm(
    prices: &Matrix,
    lags: usize,
    include_intercept: bool,
    dof_correction: DofCorrection,
) -> Result<VecmEstimate> {
    estimate_vecm_from_offset(prices, 0, lags, include_intercept, dof_correction, true)
}

/// Selects the optimal VECM lag order `K in 0..=max_lags` on a common effective sample.
pub fn select_vecm_lags(
    prices: &Matrix,
    selection: LagSelection,
    include_intercept: bool,
) -> Result<usize> {
    select_vecm_lags_with_threads(prices, selection, include_intercept, 1)
}

fn select_vecm_lags_with_threads(
    prices: &Matrix,
    selection: LagSelection,
    include_intercept: bool,
    num_threads: usize,
) -> Result<usize> {
    let max_lags = match selection {
        LagSelection::Fixed(k) => return Ok(k),
        LagSelection::Aic { max_lags }
        | LagSelection::Bic { max_lags }
        | LagSelection::Hqic { max_lags } => max_lags,
    };

    let n = prices.cols();
    if n < 2 {
        return Err(MicrostructError::InvalidInput {
            context: "discovery::select_vecm_lags",
            detail: format!("requires at least 2 venues, got {n}"),
        });
    }
    let p_max = (n - 1) + max_lags * n + usize::from(include_intercept);
    let min_t = max_lags + 1 + p_max + 1;
    if prices.rows() < min_t {
        return Err(MicrostructError::InsufficientObservations {
            required: min_t,
            actual: prices.rows(),
            context: "discovery::select_vecm_lags",
        });
    }

    let n_cands = max_lags + 1;
    let resolved_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .min(n_cands)
    .max(1);

    let eval_k = |k: usize| -> Result<(usize, f64)> {
        let est = estimate_vecm_from_offset(
            prices,
            max_lags - k,
            k,
            include_intercept,
            DofCorrection::Mle,
            false,
        )?;
        let score = match selection {
            LagSelection::Aic { .. } => est.aic,
            LagSelection::Bic { .. } => est.bic,
            LagSelection::Hqic { .. } => est.hqic,
            LagSelection::Fixed(_) => est.bic,
        };
        Ok((k, score))
    };

    let scores: Vec<(usize, f64)> = if resolved_threads == 1 || prices.rows() < 2_048 || n_cands < 3
    {
        let mut out = Vec::with_capacity(n_cands);
        for k in 0..=max_lags {
            out.push(eval_k(k)?);
        }
        out
    } else {
        let ks: Vec<usize> = (0..=max_lags).collect();
        let chunk_size = n_cands.div_ceil(resolved_threads);
        let parts: Vec<Result<Vec<(usize, f64)>>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(resolved_threads);
            for chunk in ks.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<(usize, f64)>> {
                    let mut local = Vec::with_capacity(chunk.len());
                    for &k in chunk {
                        local.push(eval_k(k)?);
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err(MicrostructError::NumericalInstability {
                        context: "discovery::select_vecm_lags",
                        detail: "worker thread terminated unexpectedly".to_string(),
                    }),
                })
                .collect()
        });
        let mut all = Vec::with_capacity(n_cands);
        for p in parts {
            all.extend(p?);
        }
        all
    };

    let mut best_k = 0usize;
    let mut best_score = f64::INFINITY;
    for (k, score) in scores {
        if score < best_score || (score == best_score && k < best_k) {
            best_score = score;
            best_k = k;
        }
    }
    Ok(best_k)
}

/// Zero-allocation reusable workspace for Cholesky permutation evaluations.
struct PermWorkspace {
    perm_omega: Vec<f64>,
    f_buf: Vec<f64>,
    perm_psi: Vec<f64>,
}

impl PermWorkspace {
    fn new(n: usize) -> Self {
        Self {
            perm_omega: vec![0.0; n * n],
            f_buf: vec![0.0; n * n],
            perm_psi: vec![0.0; n],
        }
    }
}

/// Per-thread accumulator for Hasbrouck Information Share bounds and means.
struct PermAccum {
    min_is: Vec<f64>,
    max_is: Vec<f64>,
    sum_is: Vec<f64>,
    count: usize,
}

impl PermAccum {
    fn new(n: usize) -> Self {
        Self {
            min_is: vec![f64::INFINITY; n],
            max_is: vec![f64::NEG_INFINITY; n],
            sum_is: vec![0.0; n],
            count: 0,
        }
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        for v in 0..self.min_is.len() {
            if other.min_is[v] < self.min_is[v] {
                self.min_is[v] = other.min_is[v];
            }
            if other.max_is[v] > self.max_is[v] {
                self.max_is[v] = other.max_is[v];
            }
            self.sum_is[v] += other.sum_is[v];
        }
    }
}

#[inline]
fn eval_permutation_shares_ws(
    omega_slice: &[f64],
    psi: &[f64],
    inv_perm_var: f64,
    perm: &[usize],
    ws: &mut PermWorkspace,
    acc: &mut PermAccum,
) -> Result<()> {
    let n = perm.len();
    for a in 0..n {
        let pa = perm[a];
        ws.perm_psi[a] = psi[pa];
        let src_row = &omega_slice[pa * n..(pa + 1) * n];
        let dst_row = &mut ws.perm_omega[a * n..(a + 1) * n];
        for b in 0..n {
            dst_row[b] = src_row[perm[b]];
        }
    }
    cholesky_lower_in_place_unchecked(n, &ws.perm_omega, &mut ws.f_buf)?;

    // g = F^T * psi_p (F is lower triangular so F[a, j] = 0 for a < j).
    for (j, &venue) in perm.iter().enumerate() {
        let mut g_j = 0.0;
        for a in j..n {
            g_j += ws.f_buf[a * n + j] * ws.perm_psi[a];
        }
        let share = (g_j * g_j) * inv_perm_var;
        if share < acc.min_is[venue] {
            acc.min_is[venue] = share;
        }
        if share > acc.max_is[venue] {
            acc.max_is[venue] = share;
        }
        acc.sum_is[venue] += share;
    }
    acc.count += 1;
    Ok(())
}

/// Estimates VECM price discovery shares (Hasbrouck upper/lower/midpoint IS, Gonzalo-Granger PT
/// Component Shares, and Lien-Shrestha MIS) on a `T x N` synchronous price matrix.
pub fn estimate_price_discovery(
    prices: &Matrix,
    venue_names: Option<&[String]>,
    config: &PriceDiscoveryConfig,
) -> Result<PriceDiscoveryResult> {
    estimate_price_discovery_with_threads(prices, venue_names, config, 1)
}

/// Estimates VECM price discovery shares, using `num_threads` (`0` = available parallelism)
/// via `std::thread::scope` for lag selection and large Cholesky permutation sweeps.
pub fn estimate_price_discovery_with_threads(
    prices: &Matrix,
    venue_names: Option<&[String]>,
    config: &PriceDiscoveryConfig,
    num_threads: usize,
) -> Result<PriceDiscoveryResult> {
    let n = prices.cols();
    if let Some(names) = venue_names {
        if names.len() != n {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("{n} venue names"),
                actual: format!("{} venue names", names.len()),
                context: "discovery::estimate_price_discovery",
            });
        }
    }

    let lags = select_vecm_lags_with_threads(
        prices,
        config.lag_selection,
        config.include_intercept,
        num_threads,
    )?;
    let vecm = estimate_vecm(
        prices,
        lags,
        config.include_intercept,
        config.dof_correction,
    )?;

    // 1. Left null vector alpha_perp of alpha (N x (N - 1)).
    let alpha_perp = vecm.alpha.left_null_vector()?;

    // 2. Gamma = I_N - sum_{k=1}^K Gamma_k, then Gamma * 1_N (row sums).
    let mut gamma_ones = vec![1.0; n];
    for gk in &vecm.gamma_lags {
        let g_slice = gk.as_slice();
        for i in 0..n {
            let mut row_sum = 0.0;
            for j in 0..n {
                row_sum += g_slice[i * n + j];
            }
            gamma_ones[i] -= row_sum;
        }
    }

    let denom = dot(&alpha_perp, &gamma_ones)?;
    if !denom.is_finite() || denom.abs() <= 1e-14 {
        return Err(MicrostructError::NumericalInstability {
            context: "discovery::estimate_price_discovery",
            detail: format!("alpha_perp^T * Gamma * 1_N is near zero ({denom:.3e})"),
        });
    }
    let psi: Vec<f64> = alpha_perp.iter().map(|&v| v / denom).collect();

    // 3. Permanent variance psi^T * Omega * psi.
    let omega_psi = vecm.omega.matvec(&psi)?;
    let permanent_variance = dot(&psi, &omega_psi)?;
    if !permanent_variance.is_finite() || permanent_variance <= 0.0 {
        return Err(MicrostructError::NotPositiveDefinite {
            context: "discovery::estimate_price_discovery",
        });
    }
    let inv_perm_var = 1.0 / permanent_variance;

    // 4. Gonzalo-Granger Component Shares: psi_i / sum_j psi_j.
    let sum_psi = neumaier_sum(&psi);
    if !sum_psi.is_finite() || sum_psi.abs() <= 1e-14 {
        return Err(MicrostructError::NumericalInstability {
            context: "discovery::estimate_price_discovery",
            detail: format!("sum(psi) is near zero ({sum_psi:.3e})"),
        });
    }
    let gg_shares: Vec<f64> = psi.iter().map(|&v| v / sum_psi).collect();

    // 5. Closed-form first-position and last-position Hasbrouck shares.
    let omega_inv = vecm.omega.invert_spd()?;
    let mut first_pos = Vec::with_capacity(n);
    let mut last_pos = Vec::with_capacity(n);
    for i in 0..n {
        let o_ii = vecm.omega.get(i, i)?;
        let oinv_ii = omega_inv.get(i, i)?;
        if o_ii <= 0.0 || oinv_ii <= 0.0 {
            return Err(MicrostructError::NotPositiveDefinite {
                context: "discovery::estimate_price_discovery",
            });
        }
        first_pos.push((omega_psi[i] * omega_psi[i]) / (o_ii * permanent_variance));
        last_pos.push((psi[i] * psi[i]) / (oinv_ii * permanent_variance));
    }

    // 6. Hasbrouck Information Share bounds across permutations (zero-alloc Cholesky workspace).
    let mut acc = PermAccum::new(n);
    let exact_permutations = n <= config.max_exact_permutation_venues;
    let omega_slice = vecm.omega.as_slice();

    let resolved_threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    if exact_permutations {
        if n >= 6 && resolved_threads > 1 {
            // Partition N! permutations by fixed first venue `first in 0..n` across threads.
            let n_workers = resolved_threads.min(n);
            let firsts: Vec<usize> = (0..n).collect();
            let chunk_size = n.div_ceil(n_workers);
            let psi_ref: &[f64] = &psi;

            let parts: Vec<Result<PermAccum>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_workers);
                for chunk in firsts.chunks(chunk_size) {
                    handles.push(scope.spawn(move || -> Result<PermAccum> {
                        let mut local_acc = PermAccum::new(n);
                        let mut ws = PermWorkspace::new(n);
                        let mut perm = Vec::with_capacity(n);
                        let mut c = vec![0usize; n - 1];

                        for &first in chunk {
                            perm.clear();
                            perm.push(first);
                            for v in 0..n {
                                if v != first {
                                    perm.push(v);
                                }
                            }
                            c.fill(0);
                            eval_permutation_shares_ws(
                                omega_slice,
                                psi_ref,
                                inv_perm_var,
                                &perm,
                                &mut ws,
                                &mut local_acc,
                            )?;

                            let m = n - 1;
                            let mut i = 0usize;
                            while i < m {
                                if c[i] < i {
                                    if i.is_multiple_of(2) {
                                        perm.swap(1, 1 + i);
                                    } else {
                                        perm.swap(1 + c[i], 1 + i);
                                    }
                                    eval_permutation_shares_ws(
                                        omega_slice,
                                        psi_ref,
                                        inv_perm_var,
                                        &perm,
                                        &mut ws,
                                        &mut local_acc,
                                    )?;
                                    c[i] += 1;
                                    i = 0;
                                } else {
                                    c[i] = 0;
                                    i += 1;
                                }
                            }
                        }
                        Ok(local_acc)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(res) => res,
                        Err(_) => Err(MicrostructError::NumericalInstability {
                            context: "discovery::estimate_price_discovery",
                            detail: "worker thread terminated unexpectedly".to_string(),
                        }),
                    })
                    .collect()
            });

            for part in parts {
                let local = part?;
                acc.merge(&local);
            }
        } else {
            let mut ws = PermWorkspace::new(n);
            let mut perm: Vec<usize> = (0..n).collect();
            let mut c = vec![0usize; n];
            eval_permutation_shares_ws(omega_slice, &psi, inv_perm_var, &perm, &mut ws, &mut acc)?;

            let mut i = 0usize;
            while i < n {
                if c[i] < i {
                    if i.is_multiple_of(2) {
                        perm.swap(0, i);
                    } else {
                        perm.swap(c[i], i);
                    }
                    eval_permutation_shares_ws(
                        omega_slice,
                        &psi,
                        inv_perm_var,
                        &perm,
                        &mut ws,
                        &mut acc,
                    )?;
                    c[i] += 1;
                    i = 0;
                } else {
                    c[i] = 0;
                    i += 1;
                }
            }
        }
    } else {
        // Deterministic structured anchor permutations (each venue placed first and last)
        // plus Monte Carlo permutations.
        let mut ws = PermWorkspace::new(n);
        let mut perm: Vec<usize> = (0..n).collect();
        for anchor in 0..n {
            perm.clear();
            perm.push(anchor);
            for v in 0..n {
                if v != anchor {
                    perm.push(v);
                }
            }
            eval_permutation_shares_ws(omega_slice, &psi, inv_perm_var, &perm, &mut ws, &mut acc)?;

            perm.clear();
            for v in 0..n {
                if v != anchor {
                    perm.push(v);
                }
            }
            perm.push(anchor);
            eval_permutation_shares_ws(omega_slice, &psi, inv_perm_var, &perm, &mut ws, &mut acc)?;
        }

        if resolved_threads > 1 && config.mc_permutations >= 512 {
            let n_workers = resolved_threads.min(config.mc_permutations);
            let base = config.mc_permutations / n_workers;
            let rem = config.mc_permutations % n_workers;
            let psi_ref: &[f64] = &psi;
            let seed_base = config.seed;

            let parts: Vec<Result<PermAccum>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_workers);
                for worker_id in 0..n_workers {
                    let count = base + usize::from(worker_id < rem);
                    let worker_seed = seed_base
                        .wrapping_add((worker_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    handles.push(scope.spawn(move || -> Result<PermAccum> {
                        let mut local_acc = PermAccum::new(n);
                        let mut l_ws = PermWorkspace::new(n);
                        let mut rng = Rng::from_seed(worker_seed);
                        let mut rand_perm: Vec<usize> = (0..n).collect();
                        for _ in 0..count {
                            rng.shuffle(&mut rand_perm);
                            eval_permutation_shares_ws(
                                omega_slice,
                                psi_ref,
                                inv_perm_var,
                                &rand_perm,
                                &mut l_ws,
                                &mut local_acc,
                            )?;
                        }
                        Ok(local_acc)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(res) => res,
                        Err(_) => Err(MicrostructError::NumericalInstability {
                            context: "discovery::estimate_price_discovery",
                            detail: "worker thread terminated unexpectedly".to_string(),
                        }),
                    })
                    .collect()
            });

            for part in parts {
                let local = part?;
                acc.merge(&local);
            }
        } else {
            let mut rng = Rng::from_seed(config.seed);
            let mut rand_perm: Vec<usize> = (0..n).collect();
            for _ in 0..config.mc_permutations {
                rng.shuffle(&mut rand_perm);
                eval_permutation_shares_ws(
                    omega_slice,
                    &psi,
                    inv_perm_var,
                    &rand_perm,
                    &mut ws,
                    &mut acc,
                )?;
            }
        }
    }
    let min_is = acc.min_is;
    let max_is = acc.max_is;
    let sum_is = acc.sum_is;
    let n_perms = acc.count;

    // 7. Lien & Shrestha (2009) Modified Information Shares (MIS):
    // R = D^{-1} Omega D^{-1} = G Lambda G^T, F* = D G Lambda^{1/2} G^T.
    let mut d_diag = Vec::with_capacity(n);
    for i in 0..n {
        d_diag.push(vecm.omega.get(i, i)?.sqrt());
    }
    let mut corr_data = vec![0.0; n * n];
    for i in 0..n {
        corr_data[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let r_ij = (vecm.omega.get(i, j)? / (d_diag[i] * d_diag[j])).clamp(-1.0, 1.0);
            corr_data[i * n + j] = r_ij;
            corr_data[j * n + i] = r_ij;
        }
    }
    let corr = Matrix::from_row_major(n, n, corr_data)?;
    let eig = corr.jacobi_symmetric_eigen(250, 1e-14)?;
    for &lam in &eig.eigenvalues {
        if !lam.is_finite() || lam <= 0.0 {
            return Err(MicrostructError::NotPositiveDefinite {
                context: "discovery::estimate_price_discovery(MIS)",
            });
        }
    }
    // Form R^{1/2} = G * diag(sqrt(lambda)) * G^T, then F* = D * R^{1/2}.
    let g_slice = eig.eigenvectors.as_slice();
    let sqrt_lams: Vec<f64> = eig.eigenvalues.iter().map(|&l| l.sqrt()).collect();
    let mut f_star_data = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += g_slice[i * n + k] * sqrt_lams[k] * g_slice[j * n + k];
            }
            f_star_data[i * n + j] = d_diag[i] * s;
        }
    }
    let f_star = Matrix::from_row_major(n, n, f_star_data)?;
    // (psi^T * F*)_j = ((F*)^T * psi)_j
    let psi_f_star = f_star.transpose().matvec(&psi)?;
    let mis_shares: Vec<f64> = psi_f_star
        .iter()
        .map(|&v| (v * v) / permanent_variance)
        .collect();

    let mut shares = Vec::with_capacity(n);
    for i in 0..n {
        let name = match venue_names {
            Some(names) => names[i].clone(),
            None => format!("venue_{}", i + 1),
        };
        shares.push(MarketShare {
            venue_index: i,
            venue_name: name,
            hasbrouck_lower: min_is[i],
            hasbrouck_upper: max_is[i],
            hasbrouck_mid: 0.5 * (min_is[i] + max_is[i]),
            hasbrouck_mean: sum_is[i] / (n_perms as f64),
            hasbrouck_first_pos: first_pos[i],
            hasbrouck_last_pos: last_pos[i],
            gonzalo_granger: gg_shares[i],
            modified_is: mis_shares[i],
        });
    }

    Ok(PriceDiscoveryResult {
        vecm,
        alpha_perp,
        psi,
        permanent_variance,
        exact_permutations,
        n_permutations_evaluated: n_perms,
        shares,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_two_venue_dominant_leader_price_discovery() -> Result<()> {
        // Venue 1 is the efficient random walk; Venue 2 adjusts strongly to Venue 1.
        // Expected: Venue 1 gets ~100% of price discovery (IS ~ 1, GG ~ 1, MIS ~ 1).
        let t_len = 2_000usize;
        let mut rng = Rng::from_seed(42);
        let mut p1 = 4.6_f64;
        let mut p2 = 4.6_f64;
        let mut data = Vec::with_capacity(t_len * 2);
        for _ in 0..t_len {
            let e1 = 0.002 * rng.standard_normal();
            let e2 = 0.0005 * rng.standard_normal();
            let prev_spread = p1 - p2;
            p1 += e1;
            p2 += 0.65 * prev_spread + e2;
            data.push(p1);
            data.push(p2);
        }
        let mat = Matrix::from_row_major(t_len, 2, data)?;
        let cfg = PriceDiscoveryConfig {
            lag_selection: LagSelection::Bic { max_lags: 5 },
            ..PriceDiscoveryConfig::default()
        };
        let names = vec!["Leader".to_string(), "Follower".to_string()];
        let res = estimate_price_discovery(&mat, Some(&names), &cfg)?;

        assert!(res.exact_permutations);
        assert_eq!(res.n_permutations_evaluated, 2);
        let leader = &res.shares[0];
        let follower = &res.shares[1];
        assert!(
            leader.hasbrouck_mid > 0.90,
            "leader mid={}",
            leader.hasbrouck_mid
        );
        assert!(
            leader.gonzalo_granger > 0.90,
            "leader gg={}",
            leader.gonzalo_granger
        );
        assert!(
            leader.modified_is > 0.90,
            "leader mis={}",
            leader.modified_is
        );
        assert!((leader.gonzalo_granger + follower.gonzalo_granger - 1.0).abs() < 1e-13);
        assert!((leader.modified_is + follower.modified_is - 1.0).abs() < 1e-13);
        // For N=2, first_pos and last_pos must equal upper/lower exactly.
        assert!(
            (leader.hasbrouck_first_pos.max(leader.hasbrouck_last_pos) - leader.hasbrouck_upper)
                .abs()
                < 1e-13
        );
        assert!(
            (leader.hasbrouck_first_pos.min(leader.hasbrouck_last_pos) - leader.hasbrouck_lower)
                .abs()
                < 1e-13
        );
        Ok(())
    }

    #[test]
    fn test_three_venue_exact_permutations_and_invariants() -> Result<()> {
        let t_len = 1_500usize;
        let mut rng = Rng::from_seed(314);
        let mut p = [4.6_f64; 3];
        let mut data = Vec::with_capacity(t_len * 3);
        for _ in 0..t_len {
            let common = 0.0015 * rng.standard_normal();
            let s12 = p[0] - p[1];
            let s13 = p[0] - p[2];
            p[0] += common + 0.0008 * rng.standard_normal();
            p[1] += 0.5 * common + 0.4 * s12 + 0.0006 * rng.standard_normal();
            p[2] += 0.2 * common + 0.5 * s13 + 0.0006 * rng.standard_normal();
            data.extend_from_slice(&p);
        }
        let mat = Matrix::from_row_major(t_len, 3, data)?;
        let cfg = PriceDiscoveryConfig {
            lag_selection: LagSelection::Fixed(2),
            ..PriceDiscoveryConfig::default()
        };
        let res = estimate_price_discovery(&mat, None, &cfg)?;
        assert!(res.exact_permutations);
        assert_eq!(res.n_permutations_evaluated, 6);
        let sum_gg: f64 = res.shares.iter().map(|s| s.gonzalo_granger).sum();
        let sum_mis: f64 = res.shares.iter().map(|s| s.modified_is).sum();
        let sum_mean_is: f64 = res.shares.iter().map(|s| s.hasbrouck_mean).sum();
        assert!((sum_gg - 1.0).abs() < 1e-13);
        assert!((sum_mis - 1.0).abs() < 1e-13);
        assert!((sum_mean_is - 1.0).abs() < 1e-13);
        for s in &res.shares {
            assert!(s.hasbrouck_lower <= s.hasbrouck_first_pos + 1e-12);
            assert!(s.hasbrouck_first_pos <= s.hasbrouck_upper + 1e-12);
            assert!(s.hasbrouck_lower <= s.hasbrouck_last_pos + 1e-12);
            assert!(s.hasbrouck_last_pos <= s.hasbrouck_upper + 1e-12);
        }
        Ok(())
    }
}
