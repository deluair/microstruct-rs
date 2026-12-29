//! Pure-Rust IEEE-754 special functions, log-sum-exp, and compensated summation primitives.
//!
//! All implementations target `< 1e-14` accuracy in `f64` without external dependencies.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{MicrostructError, Result};

/// Computes `ln(sum_i exp(values[i]))` without floating-point overflow or underflow.
///
/// Returns `f64::NEG_INFINITY` for an empty slice or if all elements equal `f64::NEG_INFINITY`.
pub fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_val = f64::NEG_INFINITY;
    let mut max_idx = 0usize;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_val {
            max_val = v;
            max_idx = idx;
        }
    }
    if !max_val.is_finite() {
        return max_val;
    }
    let mut sum_other = 0.0;
    for (idx, &v) in values.iter().enumerate() {
        if idx != max_idx {
            sum_other += (v - max_val).exp();
        }
    }
    max_val + sum_other.ln_1p()
}

/// Overflow-safe three-term log-sum-exp specialized for the 3-state PIN Poisson mixture.
pub fn log_sum_exp3(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return f64::NAN;
    }
    let (m, x, y) = if a >= b && a >= c {
        (a, b, c)
    } else if b >= a && b >= c {
        (b, a, c)
    } else {
        (c, a, b)
    };
    if !m.is_finite() {
        return m;
    }
    m + ((x - m).exp() + (y - m).exp()).ln_1p()
}

/// Computes the sum of `values` using Neumaier-Kahan compensated summation.
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Computes the sum of `values` using 4x-unrolled SIMD-friendly block accumulation
/// (256-element blocks) folded into an outer Neumaier compensated accumulator.
#[inline]
pub fn sum_unrolled4_compensated(values: &[f64]) -> f64 {
    const BLOCK: usize = 256;
    let mut sum = 0.0;
    let mut comp = 0.0;

    for block in values.chunks(BLOCK) {
        let mut a0 = 0.0;
        let mut a1 = 0.0;
        let mut a2 = 0.0;
        let mut a3 = 0.0;
        let chunks = block.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            a0 += c[0];
            a1 += c[1];
            a2 += c[2];
            a3 += c[3];
        }
        let mut bsum = (a0 + a1) + (a2 + a3);
        for &r in rem {
            bsum += r;
        }
        let t = sum + bsum;
        if sum.abs() >= bsum.abs() {
            comp += (sum - t) + bsum;
        } else {
            comp += (bsum - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Computes `(mean, variance)` with denominator `n - ddof` using Chan-Golub-LeVeque
/// compensated two-pass 4x-unrolled accumulation (falling back to Welford for tiny slices).
pub fn welford_mean_var(values: &[f64], ddof: usize) -> Result<(f64, f64)> {
    let n = values.len();
    if n <= ddof {
        return Err(MicrostructError::InsufficientObservations {
            required: ddof + 1,
            actual: n,
            context: "special::welford_mean_var",
        });
    }
    if n < 32 {
        let mut mean = 0.0;
        let mut m2 = 0.0;
        for (i, &x) in values.iter().enumerate() {
            if !x.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "special::welford_mean_var",
                    index: Some(i),
                });
            }
            let count = (i + 1) as f64;
            let delta = x - mean;
            mean += delta / count;
            let delta2 = x - mean;
            m2 += delta * delta2;
        }
        let denom = (n - ddof) as f64;
        return Ok((mean, (m2 / denom).max(0.0)));
    }

    for (i, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "special::welford_mean_var",
                index: Some(i),
            });
        }
    }
    let nf = n as f64;
    let mean = sum_unrolled4_compensated(values) / nf;

    const BLOCK: usize = 256;
    let mut ss_sum = 0.0;
    let mut ss_comp = 0.0;
    let mut sd_sum = 0.0;
    let mut sd_comp = 0.0;

    for block in values.chunks(BLOCK) {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let mut d0 = 0.0;
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        let mut d3 = 0.0;
        let chunks = block.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            let v0 = c[0] - mean;
            let v1 = c[1] - mean;
            let v2 = c[2] - mean;
            let v3 = c[3] - mean;
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
            d0 += v0;
            d1 += v1;
            d2 += v2;
            d3 += v3;
        }
        let mut b_ss = (s0 + s1) + (s2 + s3);
        let mut b_sd = (d0 + d1) + (d2 + d3);
        for &r in rem {
            let v = r - mean;
            b_ss += v * v;
            b_sd += v;
        }

        let t_ss = ss_sum + b_ss;
        if ss_sum.abs() >= b_ss.abs() {
            ss_comp += (ss_sum - t_ss) + b_ss;
        } else {
            ss_comp += (b_ss - t_ss) + ss_sum;
        }
        ss_sum = t_ss;

        let t_sd = sd_sum + b_sd;
        if sd_sum.abs() >= b_sd.abs() {
            sd_comp += (sd_sum - t_sd) + b_sd;
        } else {
            sd_comp += (b_sd - t_sd) + sd_sum;
        }
        sd_sum = t_sd;
    }

    let ss = ss_sum + ss_comp;
    let sd = sd_sum + sd_comp;
    let m2 = (ss - (sd * sd) / nf).max(0.0);
    let denom = (n - ddof) as f64;
    Ok((mean, m2 / denom))
}

/// Computes the natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0`
/// using the double-precision Lanczos approximation (`g = 7`, 9 coefficients).
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::ln_gamma",
            index: None,
        });
    }
    if x <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::ln_gamma",
            detail: format!("x must be > 0, got {x}"),
        });
    }
    if x == 1.0 || x == 2.0 {
        return Ok(0.0);
    }

    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    // 0.5 * ln(2 * pi)
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

    if x < 0.5 {
        let sin_px = (PI * x).sin();
        if sin_px <= 0.0 {
            return Err(MicrostructError::NumericalInstability {
                context: "special::ln_gamma",
                detail: format!("reflection sine non-positive at x = {x}"),
            });
        }
        return Ok(PI.ln() - sin_px.ln() - ln_gamma(1.0 - x)?);
    }

    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (k, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + k as f64);
    }
    let t = z + G + 0.5;
    Ok(HALF_LN_2PI + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Computes `(k * ln(k) - k) - ln Gamma(k + 1)` for `k >= 0` without `O(k ln k)` catastrophic
/// cancellation in large-count Poisson log-likelihoods (e.g., high-volume PIN estimation).
///
/// For `k >= 50`, evaluates the exact asymptotic Stirling residual
/// `-(0.5 * ln(2*pi*k) + 1/(12k) - 1/(360k^3) + 1/(1260k^5) - 1/(1680k^7))`, whose omitted
/// remainder is `< 5e-19` (`< 1 ulp` in IEEE-754 `f64`).
pub fn stirling_minus_ln_gamma_p1(k: f64) -> Result<f64> {
    if !k.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::stirling_minus_ln_gamma_p1",
            index: None,
        });
    }
    if k < 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::stirling_minus_ln_gamma_p1",
            detail: format!("k must be >= 0, got {k}"),
        });
    }
    if k == 0.0 {
        return Ok(0.0);
    }
    if k < 50.0 {
        return Ok((k * k.ln() - k) - ln_gamma(k + 1.0)?);
    }
    let inv_k = 1.0 / k;
    let inv_k2 = inv_k * inv_k;
    let series =
        inv_k * (1.0 / 12.0 + inv_k2 * (-1.0 / 360.0 + inv_k2 * (1.0 / 1260.0 - inv_k2 / 1680.0)));
    Ok(-(0.5 * (2.0 * PI * k).ln() + series))
}

/// Core Cody (1969) rational Chebyshev evaluator for `erf` (`jint = 0`) and `erfc` (`jint = 1`).
fn calerf(arg: f64, jint: u8) -> f64 {
    const THRESH: f64 = 0.46875;
    const SQRPI: f64 = 0.564_189_583_547_756_3; // 1 / sqrt(pi)
    const XBIG: f64 = 26.543;
    const XSMALL: f64 = 1.11e-16;

    const A: [f64; 5] = [
        3.161_123_743_870_565_6e00,
        1.138_641_541_510_501_6e02,
        3.774_852_376_853_02e02,
        3.209_377_589_138_469_5e03,
        1.857_777_061_846_031_5e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412e01,
        2.440_246_379_344_441_7e02,
        1.282_616_526_077_372_3e03,
        2.844_236_833_439_171e03,
    ];
    const C: [f64; 9] = [
        5.641_884_969_886_701e-1,
        8.883_149_794_388_376e00,
        6.611_919_063_714_163e01,
        2.986_351_381_974_001e02,
        8.819_522_212_417_69e02,
        1.712_047_612_634_070_6e03,
        2.051_078_377_826_071_5e03,
        1.230_339_354_797_997_2e03,
        2.153_115_354_744_038_5e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e01,
        1.176_939_508_913_125e02,
        5.371_811_018_620_099e02,
        1.621_389_574_566_690_2e03,
        3.290_799_235_733_459_6e03,
        4.362_619_090_143_247e03,
        3.439_367_674_143_721_6e03,
        1.230_339_354_803_749_4e03,
    ];
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5e00,
        5.279_051_029_514_284e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_9e-3,
    ];

    let y = arg.abs();
    let mut result: f64;

    if y <= THRESH {
        let ysq = if y > XSMALL { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        result = arg * (xnum + A[3]) / (xden + B[3]);
        if jint != 0 {
            result = 1.0 - result;
        }
        return result;
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        result = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        result *= (-ysq * ysq).exp() * (-del).exp();
    } else {
        if y >= XBIG {
            result = 0.0;
        } else {
            let ysq = 1.0 / (y * y);
            let mut xnum = P[5] * ysq;
            let mut xden = ysq;
            for i in 0..4 {
                xnum = (xnum + P[i]) * ysq;
                xden = (xden + Q[i]) * ysq;
            }
            result = ysq * (xnum + P[4]) / (xden + Q[4]);
            result = (SQRPI - result) / y;
            let ysq_trunc = (y * 16.0).trunc() / 16.0;
            let del = (y - ysq_trunc) * (y + ysq_trunc);
            result *= (-ysq_trunc * ysq_trunc).exp() * (-del).exp();
        }
    }

    if jint == 0 {
        result = (0.5 - result) + 0.5;
        if arg < 0.0 {
            result = -result;
        }
    } else if arg < 0.0 {
        result = 2.0 - result;
    }
    result
}

/// Computes the Gauss error function `erf(x)` via Cody's (1969) rational Chebyshev approximation.
pub fn erf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::erf",
            index: None,
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 1.0 } else { -1.0 });
    }
    Ok(calerf(x, 0))
}

/// Computes the complementary error function `erfc(x) = 1 - erf(x)` accurately in the tails.
pub fn erfc(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::erfc",
            index: None,
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 0.0 } else { 2.0 });
    }
    Ok(calerf(x, 1))
}

/// Computes the standard normal probability density function `phi(z)`.
pub fn norm_pdf(z: f64) -> Result<f64> {
    if z.is_nan() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::norm_pdf",
            index: None,
        });
    }
    if z.is_infinite() {
        return Ok(0.0);
    }
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    Ok(INV_SQRT_2PI * (-0.5 * z * z).exp())
}

/// Computes the standard normal cumulative distribution function `Phi(z) = 0.5 * erfc(-z / sqrt(2))`.
pub fn norm_cdf(z: f64) -> Result<f64> {
    if z.is_nan() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::norm_cdf",
            index: None,
        });
    }
    if z.is_infinite() {
        return Ok(if z.is_sign_positive() { 1.0 } else { 0.0 });
    }
    Ok(0.5 * calerf(-z * FRAC_1_SQRT_2, 1))
}

/// Computes the standard normal inverse CDF (probit) `Phi^{-1}(p)` for `p in (0, 1)`
/// using Acklam's rational approximation followed by two Halley refinement steps.
pub fn norm_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::norm_inv_cdf",
            index: None,
        });
    }
    if !(0.0..1.0).contains(&p) || p == 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::norm_inv_cdf",
            detail: format!("p must lie strictly in (0, 1), got {p}"),
        });
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Halley refinement for full IEEE-754 precision.
    for _ in 0..2 {
        let err = norm_cdf(x)? - p;
        let pdf = norm_pdf(x)?;
        if pdf > 0.0 {
            let u = err / pdf;
            let denom = 1.0 + 0.5 * x * u;
            if denom.abs() > 1e-12 {
                x -= u / denom;
            }
        }
    }
    Ok(x)
}

/// Evaluates the continued fraction for `I_x(a, b)` via modified Lentz's algorithm.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 500;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() <= EPS {
            return Ok(h);
        }
    }

    Err(MicrostructError::ConvergenceFailure {
        context: "special::beta_continued_fraction",
        iterations: MAX_ITER,
        detail: format!("continued fraction did not converge for a={a}, b={b}, x={x}"),
    })
}

/// Computes the regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`
/// via Lentz's modified continued fraction.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::regularized_incomplete_beta",
            index: None,
        });
    }
    if !(0.0..=1.0).contains(&x) {
        return Err(MicrostructError::InvalidInput {
            context: "special::regularized_incomplete_beta",
            detail: format!("x must lie in [0, 1], got {x}"),
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::regularized_incomplete_beta",
            detail: format!("a and b must be > 0, got ({a}, {b})"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let log_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = log_bt.exp();

    let threshold = (a + 1.0) / (a + b + 2.0);
    if x < threshold {
        let cf = beta_continued_fraction(a, b, x)?;
        Ok((bt * cf / a).clamp(0.0, 1.0))
    } else {
        let cf = beta_continued_fraction(b, a, 1.0 - x)?;
        Ok((1.0 - bt * cf / b).clamp(0.0, 1.0))
    }
}

/// Precomputed constants for fast repeated evaluation of the Student-*t* CDF at fixed `df`.
#[derive(Debug, Clone, Copy)]
pub struct StudentTCdfCache {
    df: f64,
    half_df: f64,
    inv_sqrt_df: f64,
    ln_beta_const: f64,
    r2_threshold: f64,
}

impl StudentTCdfCache {
    /// Precomputes normalizing constants for `df > 0`.
    pub fn new(df: f64) -> Result<Self> {
        if !df.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "special::StudentTCdfCache::new",
                index: None,
            });
        }
        if df <= 0.0 {
            return Err(MicrostructError::InvalidInput {
                context: "special::StudentTCdfCache::new",
                detail: format!("degrees of freedom must be > 0, got {df}"),
            });
        }
        let half_df = 0.5 * df;
        let inv_sqrt_df = 1.0 / df.sqrt();
        // Avoid O(a ln a) catastrophic cancellation in ln_gamma(a + 0.5) - ln_gamma(a) for large a
        // via the exact odd-power Stirling ratio expansion (error < 1e-15 for half_df >= 100).
        let ln_gamma_ratio = if half_df >= 100.0 {
            let inv = 1.0 / half_df;
            let inv2 = inv * inv;
            0.5 * half_df.ln() + inv * (-1.0 / 8.0 + inv2 * (1.0 / 192.0 - inv2 / 640.0))
        } else {
            ln_gamma(half_df + 0.5)? - ln_gamma(half_df)?
        };
        let ln_beta_const = ln_gamma_ratio - 0.5 * PI.ln();
        // x = 1 / (1 + r^2) < (a + 1) / (a + 2.5)  <=>  r^2 > 1.5 / (a + 1).
        let r2_threshold = 1.5 / (half_df + 1.0);
        Ok(Self {
            df,
            half_df,
            inv_sqrt_df,
            ln_beta_const,
            r2_threshold,
        })
    }

    /// Evaluates `F_df(t)` without recomputing `ln_gamma` constants and without catastrophic
    /// cancellation near `t = 0`, overflow for large `|t|`, or slow CF convergence for huge `df`.
    #[inline]
    pub fn cdf(&self, t: f64) -> Result<f64> {
        if t.is_nan() {
            return Err(MicrostructError::NonFiniteValue {
                context: "special::StudentTCdfCache::cdf",
                index: None,
            });
        }
        if t.is_infinite() {
            return Ok(if t.is_sign_positive() { 1.0 } else { 0.0 });
        }
        if t == 0.0 {
            return Ok(0.5);
        }
        // Large-df asymptotic expansion (Abramowitz & Stegun 26.7.5, O(df^-3) < 1e-24 for df >= 1e8).
        if self.df >= 1.0e8 {
            let phi = norm_pdf(t)?;
            let big_phi = norm_cdf(t)?;
            if phi == 0.0 {
                return Ok(big_phi);
            }
            let t2 = t * t;
            let inv_df = 1.0 / self.df;
            let g1 = t * (t2 + 1.0) * 0.25;
            let g2 = t * (3.0 * t2 * t2 - 7.0 * t2 - 5.0) / 96.0;
            return Ok((big_phi - phi * inv_df * (g1 + g2 * inv_df)).clamp(0.0, 1.0));
        }
        let ratio = t.abs() * self.inv_sqrt_df;
        let r2 = if ratio > 1.0e150 {
            f64::INFINITY
        } else {
            ratio * ratio
        };

        if r2 <= self.r2_threshold {
            // Small/moderate |t|: work directly in y = 1 - x = r^2 / (1 + r^2) so there is zero
            // cancellation when r << 1. Here bt = B(a, 1/2)^{-1} * r * (1 + r^2)^{-(a + 1/2)},
            // and 0.5 * I_y(1/2, a) = bt * cf(1/2, a, y).
            let y = r2 / (1.0 + r2);
            let bt = ratio * (self.ln_beta_const - (self.half_df + 0.5) * r2.ln_1p()).exp();
            let cf = if y == 0.0 {
                1.0
            } else {
                beta_continued_fraction(0.5, self.half_df, y)?
            };
            let delta = (bt * cf).clamp(0.0, 0.5);
            if t > 0.0 {
                Ok(0.5 + delta)
            } else {
                Ok(0.5 - delta)
            }
        } else {
            // Tail regime: work directly in x = 1 / (1 + r^2) without overflow.
            let (x, ln_x, ln_y) = if ratio > 1.0e8 {
                let inv = 1.0 / ratio;
                let inv2 = inv * inv;
                let l1p = inv2.ln_1p();
                (inv2 / (1.0 + inv2), -2.0 * ratio.ln() - l1p, -l1p)
            } else {
                let l1p = r2.ln_1p();
                let inv2 = 1.0 / r2;
                (1.0 / (1.0 + r2), -l1p, -inv2.ln_1p())
            };
            let ib = if x == 0.0 {
                0.0
            } else {
                let bt = (self.ln_beta_const + self.half_df * ln_x + 0.5 * ln_y).exp();
                if bt == 0.0 {
                    0.0
                } else {
                    let cf = beta_continued_fraction(self.half_df, 0.5, x)?;
                    (bt * cf / self.half_df).clamp(0.0, 1.0)
                }
            };
            if t > 0.0 {
                Ok(1.0 - 0.5 * ib)
            } else {
                Ok(0.5 * ib)
            }
        }
    }
}

/// Computes the Student-*t* cumulative distribution function `F_df(t)` for any real `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if t.is_nan() || !df.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::student_t_cdf",
            index: None,
        });
    }
    if df <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::student_t_cdf",
            detail: format!("degrees of freedom must be > 0, got {df}"),
        });
    }
    StudentTCdfCache::new(df)?.cdf(t)
}

/// Computes the lower regularized incomplete gamma function `P(a, x)` for `a > 0`, `x >= 0`.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::regularized_gamma_p",
            index: None,
        });
    }
    if a <= 0.0 || x < 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::regularized_gamma_p",
            detail: format!("requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        gamma_series(a, x)
    } else {
        Ok(1.0 - gamma_continued_fraction(a, x)?)
    }
}

/// Computes the upper regularized incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::regularized_gamma_q",
            index: None,
        });
    }
    if a <= 0.0 || x < 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::regularized_gamma_q",
            detail: format!("requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok(1.0 - gamma_series(a, x)?)
    } else {
        gamma_continued_fraction(a, x)
    }
}

fn gamma_series(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 2000;
    const EPS: f64 = 3.0e-15;

    let gln = ln_gamma(a)?;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() < sum.abs() * EPS {
            return Ok((sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0));
        }
    }
    Err(MicrostructError::ConvergenceFailure {
        context: "special::gamma_series",
        iterations: MAX_ITER,
        detail: format!("series did not converge for a={a}, x={x}"),
    })
}

fn gamma_continued_fraction(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 2000;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let gln = ln_gamma(a)?;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=MAX_ITER {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            return Ok(((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0));
        }
    }
    Err(MicrostructError::ConvergenceFailure {
        context: "special::gamma_continued_fraction",
        iterations: MAX_ITER,
        detail: format!("continued fraction did not converge for a={a}, x={x}"),
    })
}

/// Computes the chi-squared cumulative distribution function `F_{df}(x)` for `x >= 0`, `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::chi2_cdf",
            index: None,
        });
    }
    if df <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::chi2_cdf",
            detail: format!("df must be > 0, got {df}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Computes the Snedecor *F* cumulative distribution function `F_{df1, df2}(x)` for `df1, df2 > 0`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || !df2.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "special::f_cdf",
            index: None,
        });
    }
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(MicrostructError::InvalidInput {
            context: "special::f_cdf",
            detail: format!("df1 and df2 must be > 0, got ({df1}, {df2})"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let ratio = (df1 / df2) * x;
    let y = if ratio.is_infinite() {
        1.0
    } else {
        ratio / (1.0 + ratio)
    };
    regularized_incomplete_beta(y, 0.5 * df1, 0.5 * df2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_sum_exp_and_neumaier() {
        assert!((log_sum_exp(&[1000.0, 1000.0]) - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);
        assert!((log_sum_exp3(-1000.0, -1000.0, -1000.0) - (-1000.0 + 3.0_f64.ln())).abs() < 1e-12);
        assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
        assert_eq!(
            log_sum_exp3(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            f64::NEG_INFINITY
        );
        // Classic Neumaier cancellation test: 1.0 + 1e100 + 1.0 - 1e100 = 2.0
        assert!((neumaier_sum(&[1.0, 1e100, 1.0, -1e100]) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_welford_mean_var() -> Result<()> {
        let data = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0];
        let (mean, var) = welford_mean_var(&data, 1)?;
        assert!((mean - (1e9 + 2.5)).abs() < 1e-9);
        assert!((var - (5.0 / 3.0)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_ln_gamma_reference() -> Result<()> {
        assert!((ln_gamma(0.5)? - 0.5 * PI.ln()).abs() < 1e-14);
        assert!((ln_gamma(1.0)?).abs() < 1e-15);
        assert!((ln_gamma(6.0)? - 120.0_f64.ln()).abs() < 1e-14);
        // Reflection x = 0.25: Gamma(0.25) = 3.6256099082219083
        assert!((ln_gamma(0.25)? - 3.625_609_908_221_908_f64.ln()).abs() < 1e-13);
        // Large factorial: ln(100!) = 363.739375555563490144
        assert!((ln_gamma(101.0)? - 363.739_375_555_563_47).abs() < 1e-11);
        Ok(())
    }

    #[test]
    fn test_erf_erfc_norm_cdf_and_inv() -> Result<()> {
        assert!((erf(0.0)?).abs() < 1e-15);
        assert!((erf(1.0)? - 0.842_700_792_949_714_9).abs() < 1e-14);
        assert!((erfc(1.0)? - 0.157_299_207_050_285_13).abs() < 1e-14);
        assert!((erfc(5.0)? - 1.537_459_794_428_035e-12).abs() < 1e-25);
        assert!((norm_cdf(0.0)? - 0.5).abs() < 1e-15);
        assert!((norm_cdf(1.959_963_984_540_054)? - 0.975).abs() < 1e-14);
        assert!((norm_cdf(-5.0)? - 2.866_515_718_791_939e-7).abs() < 1e-20);

        for &p in &[1e-6, 0.001, 0.025, 0.5, 0.975, 0.999, 1.0 - 1e-6] {
            let z = norm_inv_cdf(p)?;
            let p_back = norm_cdf(z)?;
            assert!((p_back - p).abs() < 1e-14, "p={p}, back={p_back}");
        }
        Ok(())
    }

    #[test]
    fn test_student_t_and_incomplete_beta() -> Result<()> {
        // df = 1 is Cauchy: F_1(t) = 0.5 + atan(t) / pi
        for &t in &[-5.0_f64, -1.0, 0.0, 1.0, 5.0] {
            let exact = 0.5 + t.atan() / PI;
            let got = student_t_cdf(t, 1.0)?;
            assert!(
                (got - exact).abs() < 1e-13,
                "t={t}: got={got}, exact={exact}"
            );
        }
        // df = 2: F_2(t) = 0.5 * (1 + t / sqrt(2 + t^2))
        for &t in &[-3.0_f64, -0.5, 0.75, 4.0] {
            let exact = 0.5 * (1.0 + t / (2.0 + t * t).sqrt());
            let got = student_t_cdf(t, 2.0)?;
            assert!(
                (got - exact).abs() < 1e-13,
                "t={t}: got={got}, exact={exact}"
            );
        }
        // Fractional df = 0.25 (ELO 2012)
        let f_pos = student_t_cdf(1.5, 0.25)?;
        let f_neg = student_t_cdf(-1.5, 0.25)?;
        assert!((f_pos + f_neg - 1.0).abs() < 1e-14);
        assert!(f_pos > 0.5 && f_pos < 1.0);
        Ok(())
    }

    #[test]
    fn test_chi2_and_f_cdf() -> Result<()> {
        // chi2 with df = 2 is Exponential(1/2): F(x) = 1 - exp(-x/2)
        let got = chi2_cdf(3.0, 2.0)?;
        let exact = 1.0 - (-1.5_f64).exp();
        assert!((got - exact).abs() < 1e-14);
        // F(1, 1) median is 1.0 -> CDF(1.0) = 0.5
        assert!((f_cdf(1.0, 1.0, 1.0)? - 0.5).abs() < 1e-14);
        Ok(())
    }
}
