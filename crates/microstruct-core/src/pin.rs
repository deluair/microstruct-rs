//! Probability of Informed Trading (PIN) maximum likelihood estimation.
//!
//! Implements Easley, Kiefer, O'Hara & Paperman (1996, *JF*) and Easley, Hvidkjaer & O'Hara
//! (2002, *JF*) using the Lin & Ke (2011, *JFM*) overflow-safe log-sum-exp factorization, the
//! Yan & Zhang (2012, *JBF*) 125-point moment-matched multi-start grid, unconstrained logit/log
//! BFGS optimization with analytical gradients, and Louis-identity observed Hessian standard errors.

use crate::error::{MicrostructError, Result};
use crate::io::BuySellDay;
use crate::linalg::{bfgs_minimize_in_place, dot, BfgsConfig, BfgsWorkspace, Matrix};
use crate::special::{neumaier_sum, stirling_minus_ln_gamma_p1, sum_unrolled4_compensated};

/// Structural parameterization variant for uninformed trade arrival rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinModelVariant {
    /// Five-parameter EHO (2002) / Yan & Zhang (2012) model with distinct `eps_b` and `eps_s`.
    AsymmetricUninformed,
    /// Four-parameter EKOP (1996) model restricting `eps_b = eps_s = eps`.
    SymmetricUninformed,
}

/// Multi-start initialization strategy for PIN maximum likelihood estimation.
#[derive(Debug, Clone, PartialEq)]
pub enum PinInitStrategy {
    /// Canonical Yan & Zhang (2012) `5 x 5 x 5 = 125`-point moment-matched grid.
    YanZhangGrid,
    /// User-supplied initial parameter vectors.
    CustomStarts(Vec<PinParams>),
}

/// Configuration options for [`estimate_pin`] and [`estimate_pin_panel`].
#[derive(Debug, Clone, PartialEq)]
pub struct PinConfig {
    /// Four-parameter symmetric or five-parameter asymmetric uninformed rates.
    pub variant: PinModelVariant,
    /// Multi-start initialization strategy.
    pub init_strategy: PinInitStrategy,
    /// Maximum BFGS iterations per starting point.
    pub max_iter: usize,
    /// Stopping tolerance on the infinity norm of the unconstrained gradient.
    pub grad_tol: f64,
    /// Relative function improvement tolerance for BFGS termination.
    pub rel_tol: f64,
    /// Distance threshold from `{0, 1}` used to flag boundary solutions for `alpha` or `delta`.
    pub boundary_tol: f64,
    /// Number of worker threads (`0` = use available parallelism via `std::thread::scope`).
    pub num_threads: usize,
    /// Whether to compute the exact observed Hessian and delta-method standard errors.
    pub compute_se: bool,
}

impl Default for PinConfig {
    fn default() -> Self {
        Self {
            variant: PinModelVariant::AsymmetricUninformed,
            init_strategy: PinInitStrategy::YanZhangGrid,
            max_iter: 500,
            grad_tol: 1e-10,
            rel_tol: 1e-13,
            boundary_tol: 1e-6,
            num_threads: 0,
            compute_se: true,
        }
    }
}

/// Structural parameter vector `theta = (alpha, delta, mu, eps_b, eps_s)` of the PIN model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PinParams {
    /// Probability of an information event on a given day (`alpha in [0, 1]`).
    pub alpha: f64,
    /// Conditional probability that an information event is bad news (`delta in [0, 1]`).
    pub delta: f64,
    /// Arrival rate of informed traders on information days (`mu >= 0`).
    pub mu: f64,
    /// Arrival rate of uninformed buyers (`eps_b > 0`).
    pub eps_b: f64,
    /// Arrival rate of uninformed sellers (`eps_s > 0`).
    pub eps_s: f64,
}

impl PinParams {
    /// Computes the implied Probability of Informed Trading:
    /// `PIN = (alpha * mu) / (alpha * mu + eps_b + eps_s)`.
    pub fn pin(&self) -> f64 {
        let num = self.alpha * self.mu;
        let denom = num + self.eps_b + self.eps_s;
        if denom > 0.0 {
            num / denom
        } else {
            0.0
        }
    }

    /// Validates that all parameters are finite and lie in the structural domain.
    pub fn validate(&self) -> Result<()> {
        let vals = [self.alpha, self.delta, self.mu, self.eps_b, self.eps_s];
        for (idx, &v) in vals.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "PinParams::validate",
                    index: Some(idx),
                });
            }
        }
        if !(0.0..=1.0).contains(&self.alpha) {
            return Err(MicrostructError::InvalidInput {
                context: "PinParams::validate",
                detail: format!("alpha must lie in [0, 1], got {}", self.alpha),
            });
        }
        if !(0.0..=1.0).contains(&self.delta) {
            return Err(MicrostructError::InvalidInput {
                context: "PinParams::validate",
                detail: format!("delta must lie in [0, 1], got {}", self.delta),
            });
        }
        if self.mu < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "PinParams::validate",
                detail: format!("mu must be >= 0, got {}", self.mu),
            });
        }
        if self.eps_b <= 0.0 || self.eps_s <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "PinParams::validate",
                detail: format!(
                    "eps_b and eps_s must be > 0, got ({}, {})",
                    self.eps_b, self.eps_s
                ),
            });
        }
        Ok(())
    }
}

/// Detailed log-likelihood, analytical gradient, and posterior state responsibilities at `theta`.
#[derive(Debug, Clone)]
pub struct PinLikelihoodEval {
    /// Exact full log-likelihood including `-ln(B_t!) - ln(S_t!)`.
    pub log_likelihood: f64,
    /// Kernel log-likelihood excluding parameter-independent factorial constants.
    pub kernel_log_likelihood: f64,
    /// Analytical score vector `[d/d_alpha, d/d_delta, d/d_mu, d/d_eps_b, d/d_eps_s]`.
    pub grad_theta: [f64; 5],
    /// Daily posterior state probabilities `[P(no news), P(bad news), P(good news)]`.
    pub responsibilities: Vec<[f64; 3]>,
}

/// Full output from PIN maximum likelihood estimation.
#[derive(Debug, Clone)]
pub struct PinResult {
    /// Maximum likelihood parameter estimates.
    pub params: PinParams,
    /// Implied PIN estimate in `[0, 1]`.
    pub pin: f64,
    /// Delta-method asymptotic standard error of `pin` (`None` at boundary or singular Hessian).
    pub se_pin: Option<f64>,
    /// Asymptotic standard errors for `[alpha, delta, mu, eps_b, eps_s]` if interior and invertible.
    pub se_params: Option<[f64; 5]>,
    /// Maximized full log-likelihood (including factorial constants).
    pub log_likelihood: f64,
    /// Maximized kernel log-likelihood (excluding factorial constants).
    pub kernel_log_likelihood: f64,
    /// Akaike Information Criterion `2k - 2 * log_likelihood`.
    pub aic: f64,
    /// Bayesian Information Criterion `k * ln(T) - 2 * log_likelihood`.
    pub bic: f64,
    /// Number of trading days `T`.
    pub n_days: usize,
    /// Total starting points considered (125 for Yan & Zhang grid).
    pub n_starts_total: usize,
    /// Number of feasible starting points retained after filtering.
    pub n_starts_feasible: usize,
    /// Number of starts whose BFGS trajectory met convergence tolerances.
    pub n_starts_converged: usize,
    /// Iteration count of the winning global-maximum trajectory.
    pub best_iterations: usize,
    /// True if `alpha` or `delta` converged within `boundary_tol` of `0` or `1`.
    pub at_boundary: bool,
    /// Optional `5 x 5` observed Hessian `nabla^2_theta ell(theta_hat)` via Louis's identity.
    pub hessian_theta: Option<Matrix>,
}

fn validate_days(days: &[BuySellDay], context: &'static str) -> Result<()> {
    if days.len() < 2 {
        return Err(MicrostructError::InsufficientObservations {
            required: 2,
            actual: days.len(),
            context,
        });
    }
    let mut total_trades = 0.0;
    for (idx, d) in days.iter().enumerate() {
        if !d.buys.is_finite() || !d.sells.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context,
                index: Some(idx),
            });
        }
        if d.buys < 0.0 || d.sells < 0.0 {
            return Err(MicrostructError::InvalidInput {
                context,
                detail: format!(
                    "trade counts must be >= 0 at day {idx}, got B={}, S={}",
                    d.buys, d.sells
                ),
            });
        }
        total_trades += d.buys + d.sells;
    }
    if total_trades <= 0.0 {
        return Err(MicrostructError::DegenerateData {
            context,
            detail: "all buy and sell counts are zero".to_string(),
        });
    }
    Ok(())
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    if s.abs() >= x.abs() {
        *comp += (s - t) + x;
    } else {
        *comp += (x - t) + s;
    }
    *sum = t;
}

const EXP_SKIP_THRESH: f64 = -45.0; // exp(-45) ~= 2.86e-20 (< 1e-16 even against 1e4 counts)

#[inline]
fn exp_skip_negligible(d: f64) -> f64 {
    if d < EXP_SKIP_THRESH {
        0.0
    } else {
        d.exp()
    }
}

/// Fused overflow-safe 3-term log-sum-exp and normalized posterior responsibilities using at most
/// two `exp()` evaluations (and skipping negligible tails `< -45` where `exp(d) < 3e-20`).
#[inline]
fn lse3_and_resp(a0: f64, a1: f64, a2: f64) -> (f64, f64, f64, f64) {
    if a0 >= a1 && a0 >= a2 {
        if !a0.is_finite() {
            return (a0, 0.0, 0.0, 0.0);
        }
        let d1 = a1 - a0;
        let d2 = a2 - a0;
        if d1 < EXP_SKIP_THRESH && d2 < EXP_SKIP_THRESH {
            return (a0, 1.0, 0.0, 0.0);
        }
        let e1 = exp_skip_negligible(d1);
        let e2 = exp_skip_negligible(d2);
        let other = e1 + e2;
        let inv = 1.0 / (1.0 + other);
        (a0 + other.ln_1p(), inv, e1 * inv, e2 * inv)
    } else if a1 >= a0 && a1 >= a2 {
        if !a1.is_finite() {
            return (a1, 0.0, 0.0, 0.0);
        }
        let d0 = a0 - a1;
        let d2 = a2 - a1;
        if d0 < EXP_SKIP_THRESH && d2 < EXP_SKIP_THRESH {
            return (a1, 0.0, 1.0, 0.0);
        }
        let e0 = exp_skip_negligible(d0);
        let e2 = exp_skip_negligible(d2);
        let other = e0 + e2;
        let inv = 1.0 / (1.0 + other);
        (a1 + other.ln_1p(), e0 * inv, inv, e2 * inv)
    } else {
        if !a2.is_finite() {
            return (a2, 0.0, 0.0, 0.0);
        }
        let d0 = a0 - a2;
        let d1 = a1 - a2;
        if d0 < EXP_SKIP_THRESH && d1 < EXP_SKIP_THRESH {
            return (a2, 0.0, 0.0, 1.0);
        }
        let e0 = exp_skip_negligible(d0);
        let e1 = exp_skip_negligible(d1);
        let other = e0 + e1;
        let inv = 1.0 / (1.0 + other);
        (a2 + other.ln_1p(), e0 * inv, e1 * inv, inv)
    }
}

/// Specialized `lse(0, x, y)` returning `(lse_val, r1, r2)` for the shifted PIN mixture
/// after factoring out `ln(1 - alpha) - b * phi_b - s * phi_s`.
#[inline]
fn lse0_and_resp(x: f64, y: f64) -> (f64, f64, f64) {
    if x <= 0.0 && y <= 0.0 {
        if x < EXP_SKIP_THRESH && y < EXP_SKIP_THRESH {
            return (0.0, 0.0, 0.0);
        }
        let e1 = exp_skip_negligible(x);
        let e2 = exp_skip_negligible(y);
        let other = e1 + e2;
        let inv = 1.0 / (1.0 + other);
        (other.ln_1p(), e1 * inv, e2 * inv)
    } else if x >= y {
        let d0 = -x;
        let d2 = y - x;
        if d0 < EXP_SKIP_THRESH && d2 < EXP_SKIP_THRESH {
            return (x, 1.0, 0.0);
        }
        let e0 = exp_skip_negligible(d0);
        let e2 = exp_skip_negligible(d2);
        let other = e0 + e2;
        let inv = 1.0 / (1.0 + other);
        (x + other.ln_1p(), inv, e2 * inv)
    } else {
        let d0 = -y;
        let d1 = x - y;
        if d0 < EXP_SKIP_THRESH && d1 < EXP_SKIP_THRESH {
            return (y, 0.0, 1.0);
        }
        let e0 = exp_skip_negligible(d0);
        let e1 = exp_skip_negligible(d1);
        let other = e0 + e1;
        let inv = 1.0 / (1.0 + other);
        (y + other.ln_1p(), e1 * inv, inv)
    }
}

#[inline]
fn sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let e = u.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn log_sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        -(-u).exp().ln_1p()
    } else {
        u - u.exp().ln_1p()
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-12, 1.0 - 1e-12);
    (pc / (1.0 - pc)).ln()
}

#[inline]
fn params_to_u_buf(p: &PinParams, variant: PinModelVariant, out: &mut [f64; 5]) -> usize {
    out[0] = logit(p.alpha);
    out[1] = logit(p.delta);
    out[2] = p.mu.max(1e-10).ln();
    match variant {
        PinModelVariant::AsymmetricUninformed => {
            out[3] = p.eps_b.max(1e-10).ln();
            out[4] = p.eps_s.max(1e-10).ln();
            5
        }
        PinModelVariant::SymmetricUninformed => {
            let eps = (0.5 * (p.eps_b + p.eps_s)).max(1e-10);
            out[3] = eps.ln();
            4
        }
    }
}

fn u_to_params(u: &[f64], variant: PinModelVariant) -> PinParams {
    let alpha = sigmoid(u[0]);
    let delta = sigmoid(u[1]);
    let mu = u[2].exp();
    match variant {
        PinModelVariant::AsymmetricUninformed => PinParams {
            alpha,
            delta,
            mu,
            eps_b: u[3].exp(),
            eps_s: u[4].exp(),
        },
        PinModelVariant::SymmetricUninformed => {
            let eps = u[3].exp();
            PinParams {
                alpha,
                delta,
                mu,
                eps_b: eps,
                eps_s: eps,
            }
        }
    }
}

/// Zero-allocation evaluation of Poisson-deviance-centered negative kernel log-likelihood and
/// exact analytical gradient in unconstrained `u`-space over contiguous SoA slices with
/// 2-exp LSE (zero `a0`-factoring cancellation on 100k+ counts) and hoisted gradient accumulators
/// (5 accumulators instead of 6, eliminating `r0` and per-day constant multiplications).
fn neg_centered_ll_and_grad_u_in_place(
    soa: PinSoa<'_>,
    u: &[f64],
    variant: PinModelVariant,
    grad_out: &mut [f64],
) -> Result<f64> {
    if u[0].abs() > 40.0
        || u[1].abs() > 40.0
        || u[2] > 35.0
        || u[2] < -40.0
        || u[3] > 35.0
        || u[3] < -40.0
        || (matches!(variant, PinModelVariant::AsymmetricUninformed)
            && (u[4] > 35.0 || u[4] < -40.0))
    {
        return Err(MicrostructError::NumericalInstability {
            context: "pin::neg_kernel_ll_and_grad_u_in_place",
            detail: "unconstrained parameter proposal out of safe exponential bounds".to_string(),
        });
    }

    let alpha = sigmoid(u[0]);
    let delta = sigmoid(u[1]);
    let one_m_delta = sigmoid(-u[1]);
    let ln_1m_a = log_sigmoid(-u[0]);
    let ln_d = log_sigmoid(u[1]);
    let ln_1m_d = log_sigmoid(-u[1]);

    let mu = u[2].exp();
    let ln_eps_b = u[3];
    let eps_b = ln_eps_b.exp();
    let (ln_eps_s, eps_s) = match variant {
        PinModelVariant::AsymmetricUninformed => (u[4], u[4].exp()),
        PinModelVariant::SymmetricUninformed => (ln_eps_b, eps_b),
    };

    let phi_b = (mu / eps_b).ln_1p();
    let phi_s = (mu / eps_s).ln_1p();
    let mu_eb = mu + eps_b;
    let mu_es = mu + eps_s;
    let frac_mu_eb = mu / mu_eb;
    let frac_mu_es = mu / mu_es;
    // After factoring out ln(1 - alpha) - b * phi_b - s * phi_s from all 3 states:
    //   a0' = 0, a1' = u[0] + ln_d - mu + s * phi_s, a2' = u[0] + ln_1m_d - mu + b * phi_b.
    // Note: ln(mu + eps_b) - phi_b == ln(eps_b) == u[3], and similarly for eps_s.
    let d10 = u[0] + ln_d - mu;
    let d20 = u[0] + ln_1m_d - mu;

    const BLOCK: usize = 256;
    let mut ll_sum = 0.0;
    let mut ll_comp = 0.0;
    let mut r1_sum = 0.0;
    let mut r1_comp = 0.0;
    let mut r2_sum = 0.0;
    let mut r2_comp = 0.0;
    let mut tb_sum = 0.0;
    let mut tb_comp = 0.0;
    let mut ts_sum = 0.0;
    let mut ts_comp = 0.0;

    for (((bb, sb), lbb), lsb) in soa
        .buys
        .chunks(BLOCK)
        .zip(soa.sells.chunks(BLOCK))
        .zip(soa.ln_buys.chunks(BLOCK))
        .zip(soa.ln_sells.chunks(BLOCK))
    {
        let mut bll0 = 0.0;
        let mut bll1 = 0.0;
        let mut bll2 = 0.0;
        let mut bll3 = 0.0;
        let mut br1_0 = 0.0;
        let mut br1_1 = 0.0;
        let mut br1_2 = 0.0;
        let mut br1_3 = 0.0;
        let mut br2_0 = 0.0;
        let mut br2_1 = 0.0;
        let mut br2_2 = 0.0;
        let mut br2_3 = 0.0;
        let mut btb_0 = 0.0;
        let mut btb_1 = 0.0;
        let mut btb_2 = 0.0;
        let mut btb_3 = 0.0;
        let mut bts_0 = 0.0;
        let mut bts_1 = 0.0;
        let mut bts_2 = 0.0;
        let mut bts_3 = 0.0;

        let bc = bb.chunks_exact(4);
        let br = bc.remainder();
        let sc = sb.chunks_exact(4);
        let sr = sc.remainder();
        let lbc = lbb.chunks_exact(4);
        let lbr = lbc.remainder();
        let lsc = lsb.chunks_exact(4);
        let lsr = lsc.remainder();

        for (((b4, s4), lb4), ls4) in bc.zip(sc).zip(lbc).zip(lsc) {
            let b0 = b4[0];
            let s0 = s4[0];
            let (lse0, r10, r20) = lse0_and_resp(d10 + s0 * phi_s, d20 + b0 * phi_b);
            bll0 += (b0 * (ln_eps_b - lb4[0]) + (b0 - eps_b))
                + (s0 * (ln_eps_s - ls4[0]) + (s0 - eps_s))
                + lse0;
            br1_0 += r10;
            br2_0 += r20;
            btb_0 += r20 * b0;
            bts_0 += r10 * s0;

            let b1 = b4[1];
            let s1 = s4[1];
            let (lse1, r11, r21) = lse0_and_resp(d10 + s1 * phi_s, d20 + b1 * phi_b);
            bll1 += (b1 * (ln_eps_b - lb4[1]) + (b1 - eps_b))
                + (s1 * (ln_eps_s - ls4[1]) + (s1 - eps_s))
                + lse1;
            br1_1 += r11;
            br2_1 += r21;
            btb_1 += r21 * b1;
            bts_1 += r11 * s1;

            let b2 = b4[2];
            let s2 = s4[2];
            let (lse2, r12, r22) = lse0_and_resp(d10 + s2 * phi_s, d20 + b2 * phi_b);
            bll2 += (b2 * (ln_eps_b - lb4[2]) + (b2 - eps_b))
                + (s2 * (ln_eps_s - ls4[2]) + (s2 - eps_s))
                + lse2;
            br1_2 += r12;
            br2_2 += r22;
            btb_2 += r22 * b2;
            bts_2 += r12 * s2;

            let b3 = b4[3];
            let s3 = s4[3];
            let (lse3, r13, r23) = lse0_and_resp(d10 + s3 * phi_s, d20 + b3 * phi_b);
            bll3 += (b3 * (ln_eps_b - lb4[3]) + (b3 - eps_b))
                + (s3 * (ln_eps_s - ls4[3]) + (s3 - eps_s))
                + lse3;
            br1_3 += r13;
            br2_3 += r23;
            btb_3 += r23 * b3;
            bts_3 += r13 * s3;
        }

        let mut rem_ll = (bll0 + bll1) + (bll2 + bll3);
        let mut rem_r1 = (br1_0 + br1_1) + (br1_2 + br1_3);
        let mut rem_r2 = (br2_0 + br2_1) + (br2_2 + br2_3);
        let mut rem_tb = (btb_0 + btb_1) + (btb_2 + btb_3);
        let mut rem_ts = (bts_0 + bts_1) + (bts_2 + bts_3);

        for (((&b, &s), &lb), &ls) in br.iter().zip(sr.iter()).zip(lbr.iter()).zip(lsr.iter()) {
            let (lse, r1, r2) = lse0_and_resp(d10 + s * phi_s, d20 + b * phi_b);
            rem_ll +=
                (b * (ln_eps_b - lb) + (b - eps_b)) + (s * (ln_eps_s - ls) + (s - eps_s)) + lse;
            rem_r1 += r1;
            rem_r2 += r2;
            rem_tb += r2 * b;
            rem_ts += r1 * s;
        }

        neumaier_add(&mut ll_sum, &mut ll_comp, rem_ll);
        neumaier_add(&mut r1_sum, &mut r1_comp, rem_r1);
        neumaier_add(&mut r2_sum, &mut r2_comp, rem_r2);
        neumaier_add(&mut tb_sum, &mut tb_comp, rem_tb);
        neumaier_add(&mut ts_sum, &mut ts_comp, rem_ts);
    }

    let t_f = soa.buys.len() as f64;
    let ll = (ll_sum + ll_comp) + t_f * ln_1m_a;
    let r1_tot = r1_sum + r1_comp;
    let r2_tot = r2_sum + r2_comp;
    let r12_tot = r1_tot + r2_tot;
    let q_b = frac_mu_eb * (tb_sum + tb_comp);
    let q_s = frac_mu_es * (ts_sum + ts_comp);
    let g4 = (soa.sum_b - t_f * eps_b) - q_b;
    let g5 = (soa.sum_s - t_f * eps_s) - q_s;

    grad_out[0] = -(r12_tot - t_f * alpha);
    grad_out[1] = -(one_m_delta * r1_tot - delta * r2_tot);
    grad_out[2] = -((q_b + q_s) - r12_tot * mu);
    match variant {
        PinModelVariant::AsymmetricUninformed => {
            grad_out[3] = -g4;
            grad_out[4] = -g5;
        }
        PinModelVariant::SymmetricUninformed => {
            grad_out[3] = -(g4 + g5);
        }
    }
    Ok(-ll)
}

/// Evaluates log-likelihood, analytical gradient, and daily posterior state responsibilities.
pub fn pin_log_likelihood_and_grad(
    days: &[BuySellDay],
    params: &PinParams,
) -> Result<PinLikelihoodEval> {
    validate_days(days, "pin::pin_log_likelihood_and_grad")?;
    params.validate()?;

    let alpha = params.alpha;
    let delta = params.delta;
    let mu = params.mu;
    let eps_b = params.eps_b;
    let eps_s = params.eps_s;

    let ln_a = if alpha > 0.0 {
        alpha.ln()
    } else {
        f64::NEG_INFINITY
    };
    let ln_1m_a = if alpha < 1.0 {
        (-alpha).ln_1p()
    } else {
        f64::NEG_INFINITY
    };
    let ln_d = if delta > 0.0 {
        delta.ln()
    } else {
        f64::NEG_INFINITY
    };
    let ln_1m_d = if delta < 1.0 {
        (-delta).ln_1p()
    } else {
        f64::NEG_INFINITY
    };

    let phi_b = (mu / eps_b).ln_1p();
    let phi_s = (mu / eps_s).ln_1p();
    let mu_eb = mu + eps_b;
    let mu_es = mu + eps_s;
    let ln_mu_eb = mu_eb.ln();
    let ln_mu_es = mu_es.ln();
    let const_neg_eps = -eps_b - eps_s;

    let mut kernel_terms = Vec::with_capacity(days.len());
    let mut full_terms = Vec::with_capacity(days.len());
    let mut responsibilities = Vec::with_capacity(days.len());
    let mut grad = [0.0; 5];

    for d in days {
        let b = d.buys;
        let s = d.sells;

        let e1 = -mu - b * phi_b;
        let e2 = -mu - s * phi_s;
        let e3 = -b * phi_b - s * phi_s;

        let a0 = ln_1m_a + e3;
        let a1 = ln_a + ln_d + e1;
        let a2 = ln_a + ln_1m_d + e2;
        let (lse, r0, r1, r2) = lse3_and_resp(a0, a1, a2);
        if !lse.is_finite() {
            return Err(MicrostructError::NumericalInstability {
                context: "pin::pin_log_likelihood_and_grad",
                detail: "all mixture log-weights are -Inf".to_string(),
            });
        }

        let kt = const_neg_eps + b * ln_mu_eb + s * ln_mu_es + lse;
        // Compute full daily log-likelihood via Stirling-centered Poisson deviance + exact
        // Stirling residual so large counts (B_t, S_t > 10^4) suffer zero O(k ln k) cancellation.
        let lb = if b > 0.0 { b.ln() } else { 0.0 };
        let ls = if s > 0.0 { s.ln() } else { 0.0 };
        let tb = b * (ln_mu_eb - lb) + (b - eps_b) + stirling_minus_ln_gamma_p1(b)?;
        let ts = s * (ln_mu_es - ls) + (s - eps_s) + stirling_minus_ln_gamma_p1(s)?;
        kernel_terms.push(kt);
        full_terms.push((tb + ts) + lse);
        responsibilities.push([r0, r1, r2]);

        if alpha > 0.0 {
            grad[0] += (r1 + r2) / alpha;
        }
        if alpha < 1.0 {
            grad[0] -= r0 / (1.0 - alpha);
        }
        if delta > 0.0 {
            grad[1] += r1 / delta;
        }
        if delta < 1.0 {
            grad[1] -= r2 / (1.0 - delta);
        }
        grad[2] += r1 * (s / mu_es - 1.0) + r2 * (b / mu_eb - 1.0);
        grad[3] += (r0 + r1) * (b / eps_b - 1.0) + r2 * (b / mu_eb - 1.0);
        grad[4] += (r0 + r2) * (s / eps_s - 1.0) + r1 * (s / mu_es - 1.0);
    }

    let kernel_log_likelihood = neumaier_sum(&kernel_terms);
    let log_likelihood = neumaier_sum(&full_terms);

    Ok(PinLikelihoodEval {
        log_likelihood,
        kernel_log_likelihood,
        grad_theta: grad,
        responsibilities,
    })
}

/// Evaluates the overflow-safe Lin & Ke (2011) full log-likelihood `ell(theta)`.
pub fn pin_log_likelihood(days: &[BuySellDay], params: &PinParams) -> Result<f64> {
    Ok(pin_log_likelihood_and_grad(days, params)?.log_likelihood)
}

/// Evaluates the exact `5 x 5` observed Hessian `nabla^2_theta ell(theta)` via Louis's identity
/// over contiguous SoA slices without heap allocations or Stirling factorial evaluations.
fn pin_observed_hessian_soa(buys: &[f64], sells: &[f64], params: &PinParams) -> Result<Matrix> {
    let alpha = params.alpha;
    let delta = params.delta;
    let mu = params.mu;
    let eps_b = params.eps_b;
    let eps_s = params.eps_s;

    if alpha <= 0.0 || alpha >= 1.0 || delta <= 0.0 || delta >= 1.0 {
        return Err(MicrostructError::InvalidInput {
            context: "pin::pin_observed_hessian",
            detail: "observed Hessian requires interior alpha, delta in (0, 1)".to_string(),
        });
    }

    let ln_a = alpha.ln();
    let ln_1ma = (-alpha).ln_1p();
    let ln_d = delta.ln();
    let ln_1md = (-delta).ln_1p();
    let phi_b = (mu / eps_b).ln_1p();
    let phi_s = (mu / eps_s).ln_1p();
    let mu_eb = mu + eps_b;
    let mu_es = mu + eps_s;
    let inv_a = 1.0 / alpha;
    let inv_1ma = 1.0 / (1.0 - alpha);
    let inv_d = 1.0 / delta;
    let inv_1md = 1.0 / (1.0 - delta);

    let inv_a2 = inv_a * inv_a;
    let inv_1ma2 = inv_1ma * inv_1ma;
    let inv_d2 = inv_d * inv_d;
    let inv_1md2 = inv_1md * inv_1md;
    let inv_eb2 = 1.0 / (eps_b * eps_b);
    let inv_es2 = 1.0 / (eps_s * eps_s);
    let inv_mueb2 = 1.0 / (mu_eb * mu_eb);
    let inv_mues2 = 1.0 / (mu_es * mu_es);

    let mut h = [0.0; 25];

    for (&b, &s) in buys.iter().zip(sells.iter()) {
        let bp = b * phi_b;
        let sp = s * phi_s;
        let a0 = ln_1ma - bp - sp;
        let a1 = ln_a + ln_d - mu - bp;
        let a2 = ln_a + ln_1md - mu - sp;
        let (lse, r0, r1, r2) = lse3_and_resp(a0, a1, a2);
        if !lse.is_finite() {
            return Err(MicrostructError::NumericalInstability {
                context: "pin::pin_observed_hessian",
                detail: "all mixture log-weights are -Inf".to_string(),
            });
        }

        h[0] += -r0 * inv_1ma2 - (r1 + r2) * inv_a2;
        h[6] += -r1 * inv_d2 - r2 * inv_1md2;

        let h_mumu = -r1 * s * inv_mues2 - r2 * b * inv_mueb2;
        h[12] += h_mumu;

        let h_mu_eb = -r2 * b * inv_mueb2;
        let h_mu_es = -r1 * s * inv_mues2;
        h[13] += h_mu_eb;
        h[17] += h_mu_eb;
        h[14] += h_mu_es;
        h[22] += h_mu_es;

        h[18] += -(r0 + r1) * b * inv_eb2 - r2 * b * inv_mueb2;
        h[24] += -(r0 + r2) * s * inv_es2 - r1 * s * inv_mues2;

        let b_eb = b / eps_b - 1.0;
        let s_es = s / eps_s - 1.0;
        let b_mueb = b / mu_eb - 1.0;
        let s_mues = s / mu_es - 1.0;

        let g0 = [-inv_1ma, 0.0, 0.0, b_eb, s_es];
        let g1 = [inv_a, inv_d, s_mues, b_eb, s_mues];
        let g2 = [inv_a, -inv_1md, b_mueb, b_mueb, s_es];

        let mut g_bar = [0.0; 5];
        for i in 0..5 {
            g_bar[i] = r0 * g0[i] + r1 * g1[i] + r2 * g2[i];
        }

        for &(rk, gk) in &[(r0, g0), (r1, g1), (r2, g2)] {
            if rk == 0.0 {
                continue;
            }
            let diff = [
                gk[0] - g_bar[0],
                gk[1] - g_bar[1],
                gk[2] - g_bar[2],
                gk[3] - g_bar[3],
                gk[4] - g_bar[4],
            ];
            for i in 0..5 {
                let rd = rk * diff[i];
                for j in 0..5 {
                    h[i * 5 + j] += rd * diff[j];
                }
            }
        }
    }

    for i in 0..5 {
        for j in (i + 1)..5 {
            let avg = 0.5 * (h[i * 5 + j] + h[j * 5 + i]);
            h[i * 5 + j] = avg;
            h[j * 5 + i] = avg;
        }
    }

    Matrix::from_row_major(5, 5, h.to_vec())
}

/// Evaluates the exact `5 x 5` observed Hessian `nabla^2_theta ell(theta)` via Louis's identity.
pub fn pin_observed_hessian(days: &[BuySellDay], params: &PinParams) -> Result<Matrix> {
    validate_days(days, "pin::pin_observed_hessian")?;
    params.validate()?;
    let mut buys = Vec::with_capacity(days.len());
    let mut sells = Vec::with_capacity(days.len());
    for d in days {
        buys.push(d.buys);
        sells.push(d.sells);
    }
    pin_observed_hessian_soa(&buys, &sells, params)
}

fn yan_zhang_grid_from_soa(
    buys: &[f64],
    sells: &[f64],
    variant: PinModelVariant,
) -> Vec<PinParams> {
    let t_f = buys.len() as f64;
    let b_bar = sum_unrolled4_compensated(buys) / t_f;
    let s_bar = sum_unrolled4_compensated(sells) / t_f;
    let mut max_obs = 0.0_f64;
    for (&b, &s) in buys.iter().zip(sells.iter()) {
        max_obs = max_obs.max(b).max(s);
    }

    const LEVELS: [f64; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
    let mut starts = Vec::with_capacity(125);

    match variant {
        PinModelVariant::AsymmetricUninformed => {
            for &alpha in &LEVELS {
                for &delta in &LEVELS {
                    for &gamma in &LEVELS {
                        let eb = gamma * b_bar;
                        let mu = (b_bar - eb) / (alpha * (1.0 - delta));
                        let es = s_bar - alpha * delta * mu;
                        if eb > 0.0 && es > 0.0 && mu >= 0.0 && mu <= max_obs {
                            starts.push(PinParams {
                                alpha,
                                delta,
                                mu: mu.max(1e-6),
                                eps_b: eb,
                                eps_s: es,
                            });
                        }
                    }
                }
            }
        }
        PinModelVariant::SymmetricUninformed => {
            let avg_bs = 0.5 * (b_bar + s_bar);
            for &alpha in &LEVELS {
                for &delta in &LEVELS {
                    for &gamma in &LEVELS {
                        let eps = gamma * avg_bs;
                        let mu = (b_bar + s_bar - 2.0 * eps) / alpha;
                        if eps > 0.0 && mu >= 0.0 && mu <= max_obs {
                            starts.push(PinParams {
                                alpha,
                                delta,
                                mu: mu.max(1e-6),
                                eps_b: eps,
                                eps_s: eps,
                            });
                        }
                    }
                }
            }
        }
    }

    // Fallback moment-matched starts if extreme skewness filtered out all 125 grid points.
    if starts.is_empty() {
        let eb_safe = b_bar.max(1e-3);
        let es_safe = s_bar.max(1e-3);
        let eps_sym = (0.5 * (eb_safe + es_safe)).max(1e-3);
        let mu_safe = (0.25 * (b_bar + s_bar)).max(1e-2).min(max_obs.max(1.0));
        for &alpha in &[0.2, 0.5, 0.8] {
            for &delta in &[0.2, 0.5, 0.8] {
                let (eb, es) = match variant {
                    PinModelVariant::AsymmetricUninformed => (0.8 * eb_safe, 0.8 * es_safe),
                    PinModelVariant::SymmetricUninformed => (0.8 * eps_sym, 0.8 * eps_sym),
                };
                starts.push(PinParams {
                    alpha,
                    delta,
                    mu: mu_safe,
                    eps_b: eb,
                    eps_s: es,
                });
            }
        }
    }

    starts
}

/// Constructs the feasible Yan & Zhang (2012) `5 x 5 x 5` moment-matched initial grid.
pub fn yan_zhang_initial_grid(
    days: &[BuySellDay],
    variant: PinModelVariant,
) -> Result<Vec<PinParams>> {
    validate_days(days, "pin::yan_zhang_initial_grid")?;
    let mut buys = Vec::with_capacity(days.len());
    let mut sells = Vec::with_capacity(days.len());
    for d in days {
        buys.push(d.buys);
        sells.push(d.sells);
    }
    Ok(yan_zhang_grid_from_soa(&buys, &sells, variant))
}

#[derive(Debug, Clone, Copy)]
struct PinSoa<'a> {
    buys: &'a [f64],
    sells: &'a [f64],
    ln_buys: &'a [f64],
    ln_sells: &'a [f64],
    sum_b: f64,
    sum_s: f64,
}

#[derive(Debug, Clone)]
struct StartOutcome {
    params: PinParams,
    kernel_ll: f64,
    iterations: usize,
    converged: bool,
}

fn run_single_start_soa(
    soa: PinSoa<'_>,
    start: &PinParams,
    variant: PinModelVariant,
    bfgs_cfg: &BfgsConfig,
    ws: &mut BfgsWorkspace,
) -> Option<StartOutcome> {
    let mut u0_buf = [0.0; 5];
    let dim = params_to_u_buf(start, variant, &mut u0_buf);
    let (f_val, _grad_inf, iterations, converged) =
        bfgs_minimize_in_place(&u0_buf[..dim], bfgs_cfg, ws, |u, g_out| {
            neg_centered_ll_and_grad_u_in_place(soa, u, variant, g_out)
        })
        .ok()?;
    if !f_val.is_finite() {
        return None;
    }
    let params = u_to_params(ws.x_slice(dim), variant);
    if params.validate().is_err() {
        return None;
    }
    Some(StartOutcome {
        params,
        kernel_ll: -f_val,
        iterations,
        converged,
    })
}

fn solve_spd_cholesky(a: &[f64], dim: usize, rhs: &[f64], out: &mut [f64]) -> bool {
    let mut l = [0.0_f64; 25];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return false;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    let mut y = [0.0_f64; 5];
    for i in 0..dim {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * dim + k] * y[k];
        }
        y[i] = sum / l[i * dim + i];
    }
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= l[k * dim + i] * out[k];
        }
        out[i] = sum / l[i * dim + i];
    }
    out[..dim].iter().all(|v| v.is_finite())
}

fn pin_neg_hessian_u_soa(
    buys: &[f64],
    sells: &[f64],
    u: &[f64],
    variant: PinModelVariant,
    out: &mut [f64; 25],
) -> Option<usize> {
    if u[0].abs() > 35.0
        || u[1].abs() > 35.0
        || u[2] > 35.0
        || u[2] < -40.0
        || u[3] > 35.0
        || u[3] < -40.0
        || (matches!(variant, PinModelVariant::AsymmetricUninformed)
            && (u[4] > 35.0 || u[4] < -40.0))
    {
        return None;
    }

    let alpha = sigmoid(u[0]);
    let one_m_alpha = sigmoid(-u[0]);
    let delta = sigmoid(u[1]);
    let one_m_delta = sigmoid(-u[1]);
    let mu = u[2].exp();
    let eps_b = u[3].exp();
    let eps_s = match variant {
        PinModelVariant::AsymmetricUninformed => u[4].exp(),
        PinModelVariant::SymmetricUninformed => eps_b,
    };
    if alpha <= 0.0
        || one_m_alpha <= 0.0
        || delta <= 0.0
        || one_m_delta <= 0.0
        || mu <= 0.0
        || eps_b <= 0.0
        || eps_s <= 0.0
    {
        return None;
    }

    let mu_eb = mu + eps_b;
    let mu_es = mu + eps_s;
    let phi_b = (mu / eps_b).ln_1p();
    let phi_s = (mu / eps_s).ln_1p();
    let ln_a = log_sigmoid(u[0]);
    let ln_1ma = log_sigmoid(-u[0]);
    let ln_d = log_sigmoid(u[1]);
    let ln_1md = log_sigmoid(-u[1]);

    let inv_a = 1.0 / alpha;
    let inv_1ma = 1.0 / one_m_alpha;
    let inv_d = 1.0 / delta;
    let inv_1md = 1.0 / one_m_delta;
    let inv_a2 = inv_a * inv_a;
    let inv_1ma2 = inv_1ma * inv_1ma;
    let inv_d2 = inv_d * inv_d;
    let inv_1md2 = inv_1md * inv_1md;
    let inv_eb = 1.0 / eps_b;
    let inv_es = 1.0 / eps_s;
    let inv_mueb = 1.0 / mu_eb;
    let inv_mues = 1.0 / mu_es;
    let inv_eb2 = inv_eb * inv_eb;
    let inv_es2 = inv_es * inv_es;
    let inv_mueb2 = inv_mueb * inv_mueb;
    let inv_mues2 = inv_mues * inv_mues;

    let mut g_sum = [0.0_f64; 5];
    let mut g_comp = [0.0_f64; 5];
    let mut h_sum = [0.0_f64; 25];
    let mut h_comp = [0.0_f64; 25];

    for (&b, &s) in buys.iter().zip(sells.iter()) {
        let bp = b * phi_b;
        let sp = s * phi_s;
        let a0 = ln_1ma - bp - sp;
        let a1 = ln_a + ln_d - mu - bp;
        let a2 = ln_a + ln_1md - mu - sp;
        let (_, r0, r1, r2) = lse3_and_resp(a0, a1, a2);

        let b_eb = b * inv_eb - 1.0;
        let s_es = s * inv_es - 1.0;
        let b_mueb = b * inv_mueb - 1.0;
        let s_mues = s * inv_mues - 1.0;

        neumaier_add(
            &mut g_sum[0],
            &mut g_comp[0],
            (r1 + r2) * inv_a - r0 * inv_1ma,
        );
        neumaier_add(&mut g_sum[1], &mut g_comp[1], r1 * inv_d - r2 * inv_1md);
        neumaier_add(&mut g_sum[2], &mut g_comp[2], r1 * s_mues + r2 * b_mueb);
        neumaier_add(
            &mut g_sum[3],
            &mut g_comp[3],
            (r0 + r1) * b_eb + r2 * b_mueb,
        );
        neumaier_add(
            &mut g_sum[4],
            &mut g_comp[4],
            (r0 + r2) * s_es + r1 * s_mues,
        );

        let h_mu_eb = -r2 * b * inv_mueb2;
        let h_mu_es = -r1 * s * inv_mues2;
        neumaier_add(
            &mut h_sum[0],
            &mut h_comp[0],
            -r0 * inv_1ma2 - (r1 + r2) * inv_a2,
        );
        neumaier_add(&mut h_sum[6], &mut h_comp[6], -r1 * inv_d2 - r2 * inv_1md2);
        neumaier_add(&mut h_sum[12], &mut h_comp[12], h_mu_eb + h_mu_es);
        neumaier_add(&mut h_sum[13], &mut h_comp[13], h_mu_eb);
        neumaier_add(&mut h_sum[17], &mut h_comp[17], h_mu_eb);
        neumaier_add(&mut h_sum[14], &mut h_comp[14], h_mu_es);
        neumaier_add(&mut h_sum[22], &mut h_comp[22], h_mu_es);
        neumaier_add(
            &mut h_sum[18],
            &mut h_comp[18],
            -(r0 + r1) * b * inv_eb2 + h_mu_eb,
        );
        neumaier_add(
            &mut h_sum[24],
            &mut h_comp[24],
            -(r0 + r2) * s * inv_es2 + h_mu_es,
        );

        let g0 = [-inv_1ma, 0.0, 0.0, b_eb, s_es];
        let g1 = [inv_a, inv_d, s_mues, b_eb, s_mues];
        let g2 = [inv_a, -inv_1md, b_mueb, b_mueb, s_es];
        let mut g_bar = [0.0_f64; 5];
        for i in 0..5 {
            g_bar[i] = r0 * g0[i] + r1 * g1[i] + r2 * g2[i];
        }
        for &(rk, gk) in &[(r0, g0), (r1, g1), (r2, g2)] {
            if rk == 0.0 {
                continue;
            }
            let diff = [
                gk[0] - g_bar[0],
                gk[1] - g_bar[1],
                gk[2] - g_bar[2],
                gk[3] - g_bar[3],
                gk[4] - g_bar[4],
            ];
            for i in 0..5 {
                let rd = rk * diff[i];
                for j in 0..5 {
                    neumaier_add(&mut h_sum[i * 5 + j], &mut h_comp[i * 5 + j], rd * diff[j]);
                }
            }
        }
    }

    let g_th = [
        g_sum[0] + g_comp[0],
        g_sum[1] + g_comp[1],
        g_sum[2] + g_comp[2],
        g_sum[3] + g_comp[3],
        g_sum[4] + g_comp[4],
    ];
    let mut h_th = [0.0_f64; 25];
    for k in 0..25 {
        h_th[k] = h_sum[k] + h_comp[k];
    }

    let d1 = [alpha * one_m_alpha, delta * one_m_delta, mu, eps_b, eps_s];
    let d2 = [
        alpha * one_m_alpha * (one_m_alpha - alpha),
        delta * one_m_delta * (one_m_delta - delta),
        mu,
        eps_b,
        eps_s,
    ];

    *out = [0.0; 25];
    let dim = match variant {
        PinModelVariant::AsymmetricUninformed => {
            for i in 0..5 {
                for j in 0..5 {
                    let diag = if i == j { g_th[i] * d2[i] } else { 0.0 };
                    out[i * 5 + j] = -(h_th[i * 5 + j] * d1[i] * d1[j] + diag);
                }
            }
            5
        }
        PinModelVariant::SymmetricUninformed => {
            for i in 0..5 {
                let ii = if i == 4 { 3 } else { i };
                for j in 0..5 {
                    let jj = if j == 4 { 3 } else { j };
                    let diag = if i == j { g_th[i] * d2[i] } else { 0.0 };
                    out[ii * 4 + jj] -= h_th[i * 5 + j] * d1[i] * d1[j] + diag;
                }
            }
            4
        }
    };

    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = 0.5 * (out[i * dim + j] + out[j * dim + i]);
            out[i * dim + j] = avg;
            out[j * dim + i] = avg;
        }
    }
    Some(dim)
}

/// Damped Newton polish on the winning interior solution using the exact analytical Hessian in
/// unconstrained `u`-space. Eliminates early BFGS line-search stalls caused by floating-point
/// cancellation in `f(u + alpha*p) - f(u)` when `cond(H) ~ 10^4 - 10^6`.
fn newton_polish_winner_soa(soa: PinSoa<'_>, winner: &mut StartOutcome, variant: PinModelVariant) {
    let p0 = winner.params;
    if p0.alpha <= 1e-8
        || p0.alpha >= 1.0 - 1e-8
        || p0.delta <= 1e-8
        || p0.delta >= 1.0 - 1e-8
        || p0.mu <= 1e-8
    {
        return;
    }

    let mut u = [0.0_f64; 5];
    let dim = params_to_u_buf(&p0, variant, &mut u);
    let mut g = [0.0_f64; 5];
    let mut f_val =
        match neg_centered_ll_and_grad_u_in_place(soa, &u[..dim], variant, &mut g[..dim]) {
            Ok(v) if v.is_finite() => v,
            _ => return,
        };

    let mut g_norm = g[..dim].iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut h_buf = [0.0_f64; 25];
    let mut hm_buf = [0.0_f64; 25];
    let mut neg_g = [0.0_f64; 5];
    let mut step = [0.0_f64; 5];
    let mut u_try = [0.0_f64; 5];
    let mut g_try = [0.0_f64; 5];
    let mut polish_iters = 0usize;

    const DAMPINGS: [f64; 8] = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0];
    for _ in 0..15 {
        let g_inf = g[..dim].iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if g_inf <= 1e-11 || !g_inf.is_finite() {
            break;
        }
        if pin_neg_hessian_u_soa(soa.buys, soa.sells, &u[..dim], variant, &mut h_buf).is_none() {
            break;
        }
        for i in 0..dim {
            neg_g[i] = -g[i];
        }
        let mut solved = false;
        for &lam in &DAMPINGS {
            hm_buf[..dim * dim].copy_from_slice(&h_buf[..dim * dim]);
            for i in 0..dim {
                hm_buf[i * dim + i] += lam;
            }
            if solve_spd_cholesky(&hm_buf, dim, &neg_g[..dim], &mut step[..dim]) {
                solved = true;
                break;
            }
        }
        if !solved {
            break;
        }

        let mut alpha_ls = 1.0_f64;
        let mut accepted = false;
        let f_scale = f_val.abs().max(1.0);
        for _ in 0..20 {
            for i in 0..dim {
                u_try[i] = u[i] + alpha_ls * step[i];
            }
            if let Ok(f_try) =
                neg_centered_ll_and_grad_u_in_place(soa, &u_try[..dim], variant, &mut g_try[..dim])
            {
                let g_try_norm = g_try[..dim].iter().map(|v| v * v).sum::<f64>().sqrt();
                let improved_f = f_try < f_val - 1e-12 * f_scale;
                let improved_g = g_try_norm < g_norm && f_try <= f_val + 1e-11 * f_scale;
                if f_try.is_finite() && g_try_norm.is_finite() && (improved_f || improved_g) {
                    u[..dim].copy_from_slice(&u_try[..dim]);
                    g[..dim].copy_from_slice(&g_try[..dim]);
                    f_val = f_try;
                    g_norm = g_try_norm;
                    polish_iters += 1;
                    accepted = true;
                    break;
                }
            }
            alpha_ls *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let polished = u_to_params(&u[..dim], variant);
    if polish_iters > 0 && polished.validate().is_ok() && f_val.is_finite() {
        winner.params = polished;
        winner.kernel_ll = -f_val;
        winner.iterations += polish_iters;
    }
}

fn compute_pin_standard_errors(
    hessian_5: &Matrix,
    params: &PinParams,
    variant: PinModelVariant,
) -> (Option<f64>, Option<[f64; 5]>) {
    let d = params.alpha * params.mu + params.eps_b + params.eps_s;
    if d <= 0.0 {
        return (None, None);
    }
    let d2 = d * d;
    let eps_sum = params.eps_b + params.eps_s;
    let am = params.alpha * params.mu;

    match variant {
        PinModelVariant::AsymmetricUninformed => {
            // Observed information I = -H (5 x 5).
            let info_data: Vec<f64> = hessian_5.as_slice().iter().map(|&v| -v).collect();
            let info = match Matrix::from_row_major(5, 5, info_data) {
                Ok(m) => m,
                Err(_) => return (None, None),
            };
            // Verify positive definiteness via Cholesky before inverting.
            let cov = match info.invert_spd() {
                Ok(m) => m,
                Err(_) => return (None, None),
            };
            let mut se_params = [0.0; 5];
            for (i, slot) in se_params.iter_mut().enumerate() {
                let diag = match cov.get(i, i) {
                    Ok(v) if v.is_finite() && v >= 0.0 => v,
                    _ => return (None, None),
                };
                *slot = diag.sqrt();
            }
            let grad_pin = [
                params.mu * eps_sum / d2,
                0.0,
                params.alpha * eps_sum / d2,
                -am / d2,
                -am / d2,
            ];
            let cov_g = match cov.matvec(&grad_pin) {
                Ok(v) => v,
                Err(_) => return (None, Some(se_params)),
            };
            let var_pin = match dot(&grad_pin, &cov_g) {
                Ok(v) if v.is_finite() && v >= 0.0 => v,
                _ => return (None, Some(se_params)),
            };
            (Some(var_pin.sqrt()), Some(se_params))
        }
        PinModelVariant::SymmetricUninformed => {
            // Reduce 5x5 Hessian to 4x4 via Jacobian J where eps_b = eps_s = eps.
            let mut j_mat = Matrix::zeros(5, 4);
            let _ = j_mat.set(0, 0, 1.0);
            let _ = j_mat.set(1, 1, 1.0);
            let _ = j_mat.set(2, 2, 1.0);
            let _ = j_mat.set(3, 3, 1.0);
            let _ = j_mat.set(4, 3, 1.0);

            let h4 = match j_mat
                .transpose()
                .matmul(hessian_5)
                .and_then(|m| m.matmul(&j_mat))
            {
                Ok(m) => m,
                Err(_) => return (None, None),
            };
            let info_data: Vec<f64> = h4.as_slice().iter().map(|&v| -v).collect();
            let info = match Matrix::from_row_major(4, 4, info_data) {
                Ok(m) => m,
                Err(_) => return (None, None),
            };
            let cov = match info.invert_spd() {
                Ok(m) => m,
                Err(_) => return (None, None),
            };
            let mut se4 = [0.0; 4];
            for (i, slot) in se4.iter_mut().enumerate() {
                let diag = match cov.get(i, i) {
                    Ok(v) if v.is_finite() && v >= 0.0 => v,
                    _ => return (None, None),
                };
                *slot = diag.sqrt();
            }
            let se_params = [se4[0], se4[1], se4[2], se4[3], se4[3]];
            let grad_pin_4 = [
                params.mu * eps_sum / d2,
                0.0,
                params.alpha * eps_sum / d2,
                -2.0 * am / d2,
            ];
            let cov_g = match cov.matvec(&grad_pin_4) {
                Ok(v) => v,
                Err(_) => return (None, Some(se_params)),
            };
            let var_pin = match dot(&grad_pin_4, &cov_g) {
                Ok(v) if v.is_finite() && v >= 0.0 => v,
                _ => return (None, Some(se_params)),
            };
            (Some(var_pin.sqrt()), Some(se_params))
        }
    }
}

fn exact_pin_log_likelihoods_soa(soa: PinSoa<'_>, params: &PinParams) -> Result<(f64, f64)> {
    let alpha = params.alpha;
    let delta = params.delta;
    let mu = params.mu;
    let eps_b = params.eps_b;
    let eps_s = params.eps_s;

    let ln_a = if alpha > 0.0 {
        alpha.ln()
    } else {
        f64::NEG_INFINITY
    };
    let ln_1m_a = if alpha < 1.0 {
        (-alpha).ln_1p()
    } else {
        f64::NEG_INFINITY
    };
    let ln_d = if delta > 0.0 {
        delta.ln()
    } else {
        f64::NEG_INFINITY
    };
    let ln_1m_d = if delta < 1.0 {
        (-delta).ln_1p()
    } else {
        f64::NEG_INFINITY
    };
    let phi_b = (mu / eps_b).ln_1p();
    let phi_s = (mu / eps_s).ln_1p();
    let mu_eb = mu + eps_b;
    let mu_es = mu + eps_s;
    let ln_mu_eb = mu_eb.ln();
    let ln_mu_es = mu_es.ln();
    let const_neg_eps = -eps_b - eps_s;

    let mut k_sum = 0.0;
    let mut k_comp = 0.0;
    let mut f_sum = 0.0;
    let mut f_comp = 0.0;

    for (((&b, &s), &lb), &ls) in soa
        .buys
        .iter()
        .zip(soa.sells.iter())
        .zip(soa.ln_buys.iter())
        .zip(soa.ln_sells.iter())
    {
        let e1 = -mu - b * phi_b;
        let e2 = -mu - s * phi_s;
        let e3 = -b * phi_b - s * phi_s;
        let a0 = ln_1m_a + e3;
        let a1 = ln_a + ln_d + e1;
        let a2 = ln_a + ln_1m_d + e2;
        let (lse, _, _, _) = lse3_and_resp(a0, a1, a2);
        if !lse.is_finite() {
            return Err(MicrostructError::NumericalInstability {
                context: "pin::exact_pin_log_likelihoods_soa",
                detail: "all mixture log-weights are -Inf".to_string(),
            });
        }
        let kt = const_neg_eps + b * ln_mu_eb + s * ln_mu_es + lse;
        let tb = b * (ln_mu_eb - lb) + (b - eps_b) + stirling_minus_ln_gamma_p1(b)?;
        let ts = s * (ln_mu_es - ls) + (s - eps_s) + stirling_minus_ln_gamma_p1(s)?;
        neumaier_add(&mut k_sum, &mut k_comp, kt);
        neumaier_add(&mut f_sum, &mut f_comp, (tb + ts) + lse);
    }
    Ok((k_sum + k_comp, f_sum + f_comp))
}

fn estimate_pin_with_scratch(
    days: &[BuySellDay],
    config: &PinConfig,
    buys_buf: &mut Vec<f64>,
    sells_buf: &mut Vec<f64>,
    ln_buys_buf: &mut Vec<f64>,
    ln_sells_buf: &mut Vec<f64>,
    serial_ws: &mut BfgsWorkspace,
) -> Result<PinResult> {
    validate_days(days, "pin::estimate_pin")?;

    buys_buf.clear();
    sells_buf.clear();
    ln_buys_buf.clear();
    ln_sells_buf.clear();
    buys_buf.reserve(days.len());
    sells_buf.reserve(days.len());
    ln_buys_buf.reserve(days.len());
    ln_sells_buf.reserve(days.len());
    for d in days {
        buys_buf.push(d.buys);
        sells_buf.push(d.sells);
        ln_buys_buf.push(if d.buys > 0.0 { d.buys.ln() } else { 0.0 });
        ln_sells_buf.push(if d.sells > 0.0 { d.sells.ln() } else { 0.0 });
    }
    let buys: &[f64] = buys_buf;
    let sells: &[f64] = sells_buf;
    let ln_buys: &[f64] = ln_buys_buf;
    let ln_sells: &[f64] = ln_sells_buf;
    let sum_b = sum_unrolled4_compensated(buys);
    let sum_s = sum_unrolled4_compensated(sells);

    let (n_starts_total, feasible_starts) = match &config.init_strategy {
        PinInitStrategy::YanZhangGrid => {
            let starts = yan_zhang_grid_from_soa(buys, sells, config.variant);
            (125usize, starts)
        }
        PinInitStrategy::CustomStarts(custom) => {
            if custom.is_empty() {
                return Err(MicrostructError::InvalidInput {
                    context: "pin::estimate_pin",
                    detail: "CustomStarts vector must be non-empty".to_string(),
                });
            }
            for p in custom {
                p.validate()?;
            }
            (custom.len(), custom.clone())
        }
    };

    let n_starts_feasible = feasible_starts.len();
    let bfgs_cfg = BfgsConfig {
        max_iter: config.max_iter,
        grad_tol: config.grad_tol,
        rel_tol: config.rel_tol,
        ..BfgsConfig::default()
    };

    let n_threads = if config.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        config.num_threads
    }
    .min(n_starts_feasible)
    .max(1);

    let soa = PinSoa {
        buys,
        sells,
        ln_buys,
        ln_sells,
        sum_b,
        sum_s,
    };
    let outcomes: Vec<Option<StartOutcome>> = if n_threads == 1 || n_starts_feasible < 4 {
        feasible_starts
            .iter()
            .map(|s| run_single_start_soa(soa, s, config.variant, &bfgs_cfg, serial_ws))
            .collect()
    } else {
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let next_ref = &next_idx;
        let starts_ref = &feasible_starts;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let variant = config.variant;
                handles.push(scope.spawn(move || {
                    let mut ws = BfgsWorkspace::new(5);
                    let mut local = Vec::new();
                    loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n_starts_feasible {
                            break;
                        }
                        local.push(run_single_start_soa(
                            soa,
                            &starts_ref[i],
                            variant,
                            &bfgs_cfg,
                            &mut ws,
                        ));
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(n_starts_feasible);
            for h in handles {
                match h.join() {
                    Ok(part) => all.extend(part),
                    Err(_) => {
                        return Err(MicrostructError::NumericalInstability {
                            context: "pin::estimate_pin",
                            detail: "worker thread terminated unexpectedly".to_string(),
                        });
                    }
                }
            }
            Ok(all)
        })?
    };

    let mut best: Option<StartOutcome> = None;
    let mut n_starts_converged = 0usize;

    for out in outcomes.into_iter().flatten() {
        if out.converged {
            n_starts_converged += 1;
        }
        match &best {
            None => best = Some(out),
            Some(curr) => {
                if out.kernel_ll > curr.kernel_ll {
                    best = Some(out);
                }
            }
        }
    }

    let mut winner = best.ok_or_else(|| MicrostructError::ConvergenceFailure {
        context: "pin::estimate_pin",
        iterations: config.max_iter,
        detail: "no starting point yielded a valid finite likelihood".to_string(),
    })?;

    newton_polish_winner_soa(soa, &mut winner, config.variant);

    let params = winner.params;
    // Compute final reported log-likelihoods once using exact per-day Neumaier summation
    // so 100k+ trade-count regimes agree with `pin_log_likelihood_and_grad` to ~0 ulps.
    let (kernel_log_likelihood, log_likelihood) = exact_pin_log_likelihoods_soa(soa, &params)?;
    let pin = params.pin();

    let k_params = match config.variant {
        PinModelVariant::AsymmetricUninformed => 5.0,
        PinModelVariant::SymmetricUninformed => 4.0,
    };
    let t_f = days.len() as f64;
    let aic = 2.0 * k_params - 2.0 * log_likelihood;
    let bic = k_params * t_f.ln() - 2.0 * log_likelihood;

    let btol = config.boundary_tol;
    let at_boundary = params.alpha <= btol
        || params.alpha >= 1.0 - btol
        || params.delta <= btol
        || params.delta >= 1.0 - btol
        || params.mu <= btol;

    let (hessian_theta, se_pin, se_params) = if config.compute_se && !at_boundary {
        match pin_observed_hessian_soa(buys, sells, &params) {
            Ok(h) => {
                let (se_p, se_th) = compute_pin_standard_errors(&h, &params, config.variant);
                (Some(h), se_p, se_th)
            }
            Err(_) => (None, None, None),
        }
    } else {
        (None, None, None)
    };

    Ok(PinResult {
        params,
        pin,
        se_pin,
        se_params,
        log_likelihood,
        kernel_log_likelihood,
        aic,
        bic,
        n_days: days.len(),
        n_starts_total,
        n_starts_feasible,
        n_starts_converged,
        best_iterations: winner.iterations,
        at_boundary,
        hessian_theta,
    })
}

/// Estimates PIN by multi-start MLE for a single security's daily `(B_t, S_t)` sequence.
pub fn estimate_pin(days: &[BuySellDay], config: &PinConfig) -> Result<PinResult> {
    let mut buys_buf = Vec::with_capacity(days.len());
    let mut sells_buf = Vec::with_capacity(days.len());
    let mut ln_buys_buf = Vec::with_capacity(days.len());
    let mut ln_sells_buf = Vec::with_capacity(days.len());
    let mut serial_ws = BfgsWorkspace::new(5);
    estimate_pin_with_scratch(
        days,
        config,
        &mut buys_buf,
        &mut sells_buf,
        &mut ln_buys_buf,
        &mut ln_sells_buf,
        &mut serial_ws,
    )
}

/// Estimates PIN in parallel across a slice of securities using `std::thread::scope`.
pub fn estimate_pin_panel(
    panel: &[(&str, &[BuySellDay])],
    config: &PinConfig,
) -> Result<Vec<(String, PinResult)>> {
    if panel.is_empty() {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "pin::estimate_pin_panel",
        });
    }

    let n_assets = panel.len();
    let n_threads = if config.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        config.num_threads
    }
    .min(n_assets)
    .max(1);

    if n_threads == 1 || n_assets < 2 {
        let mut buys_buf = Vec::new();
        let mut sells_buf = Vec::new();
        let mut ln_buys_buf = Vec::new();
        let mut ln_sells_buf = Vec::new();
        let mut ws = BfgsWorkspace::new(5);
        let mut out = Vec::with_capacity(n_assets);
        for &(sym, days) in panel {
            out.push((
                sym.to_string(),
                estimate_pin_with_scratch(
                    days,
                    config,
                    &mut buys_buf,
                    &mut sells_buf,
                    &mut ln_buys_buf,
                    &mut ln_sells_buf,
                    &mut ws,
                )?,
            ));
        }
        return Ok(out);
    }

    // Avoid thread oversubscription: dynamically load-balance assets across workers
    // with per-thread reusable BFGS & SoA workspaces (zero inner-loop allocations).
    let mut inner_cfg = config.clone();
    inner_cfg.num_threads = 1;
    let next_asset = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next_asset;

    let chunk_results: Vec<Result<Vec<(usize, String, PinResult)>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let cfg_ref = &inner_cfg;
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, String, PinResult)>> {
                    let mut buys_buf = Vec::new();
                    let mut sells_buf = Vec::new();
                    let mut ln_buys_buf = Vec::new();
                    let mut ln_sells_buf = Vec::new();
                    let mut ws = BfgsWorkspace::new(5);
                    let mut local = Vec::new();
                    loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n_assets {
                            break;
                        }
                        let (sym, days) = panel[i];
                        local.push((
                            i,
                            sym.to_string(),
                            estimate_pin_with_scratch(
                                days,
                                cfg_ref,
                                &mut buys_buf,
                                &mut sells_buf,
                                &mut ln_buys_buf,
                                &mut ln_sells_buf,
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
                    context: "pin::estimate_pin_panel",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut slots: Vec<Option<(String, PinResult)>> = vec![None; n_assets];
    for chunk_res in chunk_results {
        for (i, sym, res) in chunk_res? {
            slots[i] = Some((sym, res));
        }
    }
    let out: Vec<(String, PinResult)> = slots.into_iter().flatten().collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn simulate_pin_days(params: &PinParams, n_days: usize, seed: u64) -> Result<Vec<BuySellDay>> {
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

    #[test]
    fn test_pin_gradient_and_hessian_against_finite_differences() -> Result<()> {
        let true_p = PinParams {
            alpha: 0.35,
            delta: 0.45,
            mu: 45.0,
            eps_b: 80.0,
            eps_s: 70.0,
        };
        let days = simulate_pin_days(&true_p, 80, 123)?;
        let eval = pin_log_likelihood_and_grad(&days, &true_p)?;
        let hess = pin_observed_hessian(&days, &true_p)?;

        let base = [
            true_p.alpha,
            true_p.delta,
            true_p.mu,
            true_p.eps_b,
            true_p.eps_s,
        ];
        let make_p = |v: [f64; 5]| PinParams {
            alpha: v[0],
            delta: v[1],
            mu: v[2],
            eps_b: v[3],
            eps_s: v[4],
        };

        for i in 0..5 {
            // Relative step size balances truncation O(h^2) and cancellation O(eps_mach * |ll| / h).
            let step = 1e-5 * base[i].abs().max(1.0);
            let mut plus = base;
            let mut minus = base;
            plus[i] += step;
            minus[i] -= step;
            let e_plus = pin_log_likelihood_and_grad(&days, &make_p(plus))?;
            let e_minus = pin_log_likelihood_and_grad(&days, &make_p(minus))?;
            let fd_g =
                (e_plus.kernel_log_likelihood - e_minus.kernel_log_likelihood) / (2.0 * step);
            let scale = eval.grad_theta[i].abs().max(1.0);
            assert!(
                (eval.grad_theta[i] - fd_g).abs() < 1e-6 * scale,
                "grad[{i}]: analytic={}, fd={}",
                eval.grad_theta[i],
                fd_g
            );
            for j in 0..5 {
                let fd_h = (e_plus.grad_theta[j] - e_minus.grad_theta[j]) / (2.0 * step);
                let h_ij = hess.get(i, j)?;
                let h_scale = h_ij.abs().max(1.0);
                assert!(
                    (h_ij - fd_h).abs() < 1e-5 * h_scale,
                    "H[{i},{j}]: analytic={h_ij}, fd={fd_h}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_pin_large_counts_overflow_safe_and_mle_recovery() -> Result<()> {
        // High-frequency trade counts > 5,000/day where naive Poisson factorials overflow f64.
        let true_p = PinParams {
            alpha: 0.30,
            delta: 0.40,
            mu: 1_500.0,
            eps_b: 4_000.0,
            eps_s: 3_800.0,
        };
        let days = simulate_pin_days(&true_p, 250, 777)?;
        let res = estimate_pin(&days, &PinConfig::default())?;
        assert!(res.log_likelihood.is_finite());
        assert!(!res.at_boundary);
        assert!(res.se_pin.is_some());
        let true_pin = true_p.pin();
        assert!(
            (res.pin - true_pin).abs() < 0.03,
            "recovered PIN={}, true={true_pin}",
            res.pin
        );
        assert!((res.params.mu - true_p.mu).abs() / true_p.mu < 0.08);
        Ok(())
    }
}
