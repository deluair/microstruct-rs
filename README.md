# microstruct-rs

Market microstructure econometrics in **pure base Rust**: PIN/VPIN maximum likelihood estimation, Roll/Corwin-Schultz/Abdi-Ranaldo/Amihud liquidity spreads, Hasbrouck/Gonzalo-Granger VECM price discovery, and Parzen Realized Kernel & Bipower Variation.

[![Rust: 1.97+ std-only](https://img.shields.io/badge/dependencies-0%20external%20crates-2e7d32.svg)](crates/microstruct-core/Cargo.toml)
[![Unsafe: forbidden](https://img.shields.io/badge/unsafe-forbidden-1565c0.svg)](crates/microstruct-core/src/lib.rs)
[![CI: local](https://img.shields.io/badge/CI-100%25%20local%20verify.sh-455a64.svg)](scripts/verify.sh)
[![License: MIT](https://img.shields.io/badge/license-MIT-6a1b9a.svg)](LICENSE)

---

## Overview

Empirical market microstructure pipelines routinely bottleneck on five computational tasks:

1. **Overflow and local-optimum traps in PIN MLE.** Standard EKOP/EHO Poisson-mixture likelihoods overflow IEEE-754 `f64` whenever daily trade counts exceed `B_t > 170` (`171! > 1.8e308`), and single-start optimizers routinely stall in interior local maxima or near parameter boundaries. `microstruct-rs` implements the Lin & Ke (2011) overflow-safe log-sum-exp factorization, the Yan & Zhang (2012) 125-point moment-matched multi-start grid, unconstrained logit/log BFGS with analytical gradients, damped analytical Newton polish, and exact Louis (1982) observed-Hessian delta-method standard errors.
2. **High-frequency order-flow toxicity (VPIN).** Volume-clock bucketing with proportional bar splitting across 200,000+ intraday bars, supporting both Standard Normal and fractional-df Student-*t* Bulk Volume Classification (Easley, López de Prado & O'Hara, 2012) as well as exact exchange taker-buy volume and expanding/full-sample empirical toxicity CDFs.
3. **Large cross-sectional spread panels.** Zero-allocation-per-bar computation of Roll (1984), Corwin & Schultz (2012), Abdi & Ranaldo (2017), and Amihud (2002) across 500 securities × 1,000 trading days (500,000 rows).
4. **Multi-market VECM price discovery.** Householder QR estimation of cointegrated VECMs with common-sample AIC/BIC/HQIC lag selection, exhaustive `N!` Cholesky permutation sweeps for Hasbrouck (1995) upper/lower/midpoint Information Shares (`N <= 7`), Gonzalo & Granger (1995) Permanent-Transitory Component Shares, and order-invariant Lien & Shrestha (2009) Modified Information Shares.
5. **Noise-robust realized volatility & jump detection.** Non-negative Barndorff-Nielsen, Hansen, Lunde & Shephard (2008, 2009) Parzen Realized Kernel with exact optimal plug-in bandwidth `H*` (plus Bartlett, Cubic, Tukey-Hanning$_2$, and endpoint jittering), paired with Barndorff-Nielsen & Shephard (2004, 2006) / Huang & Tauchen (2005) Bipower Variation, staggered BV, Tri-Power Quarticity, and `Z_lin`/`Z_ratio`/`Z_log` jump tests.

### Why Pure Base Rust (Zero External Dependencies)

- **Zero supply-chain surface:** [`crates/microstruct-core/Cargo.toml`](crates/microstruct-core/Cargo.toml) has an empty `[dependencies]` section; [`crates/microstruct-cli/Cargo.toml`](crates/microstruct-cli/Cargo.toml) depends only on `microstruct-core`. No `serde`, `clap`, `ndarray`, `nalgebra`, `rayon`, `rand`, or BLAS/LAPACK bindings are pulled in.
- **Memory safety and explicit errors:** Both crates enforce `#![forbid(unsafe_code)]`. Library code contains zero `unwrap()`/`expect()` calls; every fallible operation returns `Result<T, MicrostructError>`.
- **Self-contained numerical stack:** Lanczos `ln_gamma`, Cody (1969) rational-Chebyshev `erf`/`erfc`/`norm_cdf`, Lentz continued-fraction regularized incomplete Beta and Student-*t* CDF, Neumaier-Kahan compensated summation, Welford online moments, Householder QR, partial-pivot LU, Cholesky, cyclic Jacobi symmetric eigendecomposition, and unconstrained BFGS—all implemented in strict IEEE-754 `f64` inside `microstruct-core`.
- **Deterministic multi-core execution:** Parallelism uses `std::thread::scope` directly over disjoint assets, multi-start grid points, lag candidates, chunked streams, and large autocovariance sweeps, producing bit-for-bit identical output (`0.0` max diff) across 10-thread and 18-thread runs.
- **Offline single-command builds:** `cargo build --release` compiles the complete library and CLI with zero network access and zero system-library setup.

---

## Live Measured Benchmarks

All cross-engine timings below are reproduced directly from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: 2026-12-29T17:39:53Z`) and [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) (standalone Rust-vs-Python run on `b1`, `2026-12-29T17:38:39Z`). Dataset schemas, SHA-256 hashes, and source Parquets (real Binance Spot 1-minute klines for `BTCUSDT`, `BTCUSDC`, `BTCFDUSD`, 2025-08 to 2025-12, plus deterministic `seed = 42` synthetic panels) are documented in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

### Table 1 — Cross-Engine Fleet Benchmarks (`benchmarks/results.json`)

> **Honest status note (`b1` primary host):** In `benchmarks/results.json`, `rust_b1`, `rust_parity`, and `python_b1` are `null` because the `b1` fleet orchestration job timed out (`diagnostics.primary_rc = 124`), leaving the top-level `cross_arch`, `parity`, and `speedups` objects empty (`{}`). Same-host comparisons below are computed exclusively from the completed engines recorded in `benchmarks/results.json` (`m4_rc = 0`, `ms5_rc = 0`, `r_rc = 0`, `stata_rc = 0`).

#### `scale.csv` — 500 assets × 1,000 days (500,000 rows, 55.7 MB CSV, all 4 liquidity estimators)

| Host | Engine (version / threads) | I/O (ms) | Compute (ms) | Cold Compute (ms) | E2E (ms) | Compute Speedup (vs Rust same host) | E2E Speedup (vs Rust same host) |
|---|---|---:|---:|---:|---:|---:|---:|
| `m4` | **Rust `microstruct`** (10 threads) | 24.19 | **1.98** | 2.04 | **26.18** | 1.00× | 1.00× |
| `m4` | Python 3.12.13 (NumPy 2.6.0, pandas 3.1.2) | 56.22 | 41.08 | 41.43 | 97.30 | **20.70×** | **3.72×** |
| `m5` | **Rust `microstruct`** (10 threads) | 31.81 | **1.86** | 2.05 | **33.67** | 1.00× | 1.00× |
| `m5` | R 4.6.2 (`data.table` 1.18.6.1) | 19.00 | 107.00 | — | 126.00 | **57.51×** | **3.74×** |
| `mm4` | **Rust `microstruct`** (10 threads) | 33.20 | **2.58** | 2.69 | **35.78** | 1.00× | 1.00× |
| `mm4` | StataNow 19.5 SE | 924.00 | 169.00 | — | 1,093.00 | **65.62×** | **30.55×** |
| `ms5` | **Rust `microstruct`** (18 threads) | 15.02 | **0.90** | 1.00 | **15.91** | — (Rust-only host) | — |
| `b1` | `rust_b1`, `rust_parity`, `python_b1` | — | — | — | — | Timed out (`primary_rc = 124`, `null` in `results.json`) | — |

Notes:
- Rust compute figures are medians over 3 warm runs (`m4`: `[1.991333, 1.974417, 1.98475]` ms; `m5`: `[1.875958, 1.860541, 1.842375]` ms; `mm4`: `[2.60875, 2.575542, 2.574333]` ms; `ms5`: `[0.904333, 0.898708, 0.884708]` ms).
- Rust 1-thread vs. multi-thread scaling on `scale.csv`: `m4` `9.26 ms` → `1.98 ms` (**4.66×** at 10T), `m5` `9.81 ms` → `1.86 ms` (**5.27×** at 10T), `mm4` `9.41 ms` → `2.58 ms` (**3.65×** at 10T), `ms5` `8.72 ms` → `0.90 ms` (**9.70×** at 18T).
- R and StataNow compute figures are medians over 3 runs (`r_m5`: `[161.00, 107.00, 102.00]` ms; `stata_mm4`: `[170.00, 167.00, 169.00]` ms); their E2E column is `scale_io_ms + scale_ms_median`.
- `python_m4` compute runs on `scale.csv` were `[41.087291, 41.016292, 41.080375]` ms with `peak_rss_mb = 272.75` MB.

#### Additional Reference Engine Timings Recorded in `benchmarks/results.json`

| Dataset | Workload | `python_m4` I/O / Compute (ms) | `r_m5` I/O / Compute (ms) | `stata_mm4` I/O / Compute (ms) |
|---|---|---:|---:|---:|
| `parity.csv` | 50 × 250 liquidity + 125-start PIN + 3-venue VECM | 4.17 / 5,392.41 | 6.00 / 1,716.00 | 291.00 / 4,716.00 |
| `parity_hf.csv` | 10,000 real Binance `BTCUSDT` 1m bars (liq + vol + VPIN) | 2.36 / 4.30 | 8.00 / 56.00 | 42.00 / 17.00 |
| `parity_discovery.csv` | 5,000 real Binance 3-venue 1m bars (VECM discovery) | 1.01 / 7.82 | 7.00 / 12.00 | 15.00 / 34.00 |
| `scale_hf.csv` | 200,000 real Binance `BTCUSDT` 1m bars (liq + vol + VPIN) | 23.35 / 37.66 | — | — |
| `scale_pin.csv` | 100 assets × 250 days (125-start PIN MLE) | 2.50 / 10,694.74 | — | — |
| `scale_discovery.csv` | 40,000 real Binance 3-venue 1m bars (VECM discovery) | 6.20 / 52.62 | — | — |

### Table 2 — Standalone Multi-Workload Rust vs. Python on `b1` (`benchmarks/parity_summary.json`)

Separately from the timed-out `b1` fleet entry in `results.json`, [`benchmarks/parity_summary.json`](benchmarks/parity_summary.json) records a completed standalone `compare_parity.py` run on `b1` (16 threads, Rust binary `/tmp/rust-econ-fleet/target/release/microstruct` vs. Python 3.12.3 / NumPy 2.6.0 / pandas 3.1.2, tolerance `1e-8`, `all_passed: true`):

| Dataset | Rows / Assets | Rust I/O / Warm Compute / E2E (ms) | Rust 1T → 16T | Python I/O / Compute / E2E (ms) | Compute Speedup | E2E Speedup | Fields | `max_abs_diff` | `max_rel_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale.csv` | 500,000 / 500 | 85.70 / **3.24** / **88.94** | 27.09 → 3.24 ms (**8.37×**) | 71.62 / 85.16 / 156.78 | **26.32×** | **1.76×** | 25 | `6.94e-18` | `6.94e-18` |
| `scale_hf.csv` | 200,000 / 1 | 36.21 / **6.06** / **42.27** | 22.19 → 6.06 ms (**3.66×**) | 15.97 / 254.89 / 270.86 | **42.03×** | **6.41×** | 43 | `5.77e-14` | `7.48e-15` |
| `scale_pin.csv` | 25,000 / 100 | 2.04 / **140.55** / **142.59** | 1,072.29 → 140.55 ms (**7.63×**) | 3.16 / 62,344.49 / 62,347.65 | **443.57×** | **437.26×** | 10 | `2.80e-11` | `7.31e-14` |
| `scale_discovery.csv` | 40,000 / 1 | 5.37 / **5.60** / **10.98** | 24.81 → 5.60 ms (**4.43×**) | 6.86 / 293.92 / 300.78 | **52.44×** | **27.40×** | 34 | `8.70e-14` | `2.34e-14` |

Python peak RSS in `parity_summary.json` (and `benchmarks/python_results.json`) was `299.22` MB (`299.22265625` MB) across all four scale workloads.

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge cases, degrees-of-freedom conventions, and complexity bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md). Worked Monte Carlo coverage/power evidence and real-data empirical studies reside in [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).

### 1. Probability of Informed Trading (PIN) via MLE (`pin.rs`)

For daily buy/sell counts $(B_t, S_t)_{t=1}^T$ drawn from a three-state latent Poisson mixture with parameters $\theta = (\alpha, \delta, \mu, \varepsilon_b, \varepsilon_s)^\top$ (or symmetric $\varepsilon_b = \varepsilon_s = \varepsilon$):

$$
\text{PIN}(\theta) = \frac{\alpha \mu}{\alpha \mu + \varepsilon_b + \varepsilon_s} \in [0, 1].
$$

To eliminate `B_t!` overflow and underflow (Lin & Ke, 2011), let $\phi_b = \operatorname{ln1p}(\mu / \varepsilon_b)$, $\phi_s = \operatorname{ln1p}(\mu / \varepsilon_s)$, and define log-weighted state exponents $a_{t,0} = \ln(1 - \alpha) - B_t\phi_b - S_t\phi_s$, $a_{t,1} = \ln(\alpha\delta) - \mu - B_t\phi_b$, $a_{t,2} = \ln(\alpha(1-\delta)) - \mu - S_t\phi_s$ with $m_t = \max_k a_{t,k}$:

$$
\ln L_t(\theta) = -\varepsilon_b - \varepsilon_s + B_t \ln(\mu + \varepsilon_b) + S_t \ln(\mu + \varepsilon_s) - \ln\Gamma(B_t + 1) - \ln\Gamma(S_t + 1) + m_t + \ln\!\left(\sum_{k=0}^{2} e^{a_{t,k} - m_t}\right).
$$

- **Multi-start initialization:** Yan & Zhang (2012) $5 \times 5 \times 5 = 125$-point moment-matched grid over $(\alpha_0, \delta_0, \gamma_0) \in \{0.1, 0.3, 0.5, 0.7, 0.9\}^3$ with feasibility filtering.
- **Optimization & inference:** Unconstrained logit/log BFGS with Armijo backtracking and exact analytical gradients (Fisher's identity), parallelized across starts via `std::thread::scope`, followed by damped analytical Newton polish on interior winners. Asymptotic covariance $\widehat{\Sigma}_\theta = (-H(\hat{\theta}))^{-1}$ comes from Louis's (1982) exact missing-information Hessian, yielding delta-method $\operatorname{SE}(\widehat{\text{PIN}})$.

### 2. Volume-Synchronized Probability of Informed Trading — VPIN (`vpin.rs`)

Given bar price changes $\Delta P_i$ with sample standard deviation $\hat{\sigma}_{\Delta P}$ (divisor $N - 1$) and bar volume $V_i$, Bulk Volume Classification (Easley, López de Prado & O'Hara, 2012) partitions volume via either the Standard Normal CDF $\Phi$ or Student-*t* CDF $F_\nu$ ($\nu > 0$):

$$
V_i^B = V_i \cdot Z\!\left(\frac{\Delta P_i}{\hat{\sigma}_{\Delta P}}\right), \qquad V_i^S = V_i \cdot \left[1 - Z\!\left(\frac{\Delta P_i}{\hat{\sigma}_{\Delta P}}\right)\right].
$$

Bars split proportionally into equal-volume buckets of size $V$ (incomplete trailing volume discarded), and over rolling window $n$ buckets:

$$
\text{VPIN}_\tau = \frac{1}{n V} \sum_{j = \tau - n + 1}^{\tau} |V_j^B - V_j^S| \in [0, 1].
$$

Supports `TimeBar`, `VolumeBucket`, and `ExactSignedVolume` modes, plus full-sample and expanding empirical CDF ranks.

### 3. Effective Bid-Ask Spreads & Liquidity (`liquidity.rs`)

- **Roll (1984) & Harris (1990):** From log-returns $r_t = \ln(P_t / P_{t-1})$ and lag-1 autocovariance $\hat{\gamma}_1$ (default unbiased adjacent-pair sample covariance, divisor $n - 1$; optional biased plug-in):
  $$\hat{s}_{\text{Roll}} = 2\sqrt{\max(0, -\hat{\gamma}_1)}, \qquad \hat{s}_{\text{Harris}} = 2\operatorname{sgn}(-\hat{\gamma}_1)\sqrt{|\hat{\gamma}_1|}.$$
- **Corwin & Schultz (2012):** From adjacent daily $(H_{t-1}, L_{t-1}, C_{t-1})$ and $(H_t, L_t, C_t)$ (default additive overnight gap adjustment; also supports `None` and `Multiplicative`):
  $$\beta_t = \ln^2\!\left(\frac{H_{t-1}}{L_{t-1}}\right) + \ln^2\!\left(\frac{H_t}{L_t}\right), \qquad \gamma_t = \ln^2\!\left(\frac{H_{t-1,t}}{L_{t-1,t}}\right),$$
  $$\alpha_t = (\sqrt{2} + 1)\left(\sqrt{\beta_t} - \sqrt{\gamma_t}\right), \qquad \tilde{S}_t = \max\!\left(0,\; 2\tanh\!\left(\frac{\alpha_t}{2}\right)\right).$$
- **Abdi & Ranaldo (2017):** With $c_t = \ln C_t$, log mid-range $\eta_t = \frac{1}{2}(\ln H_t + \ln L_t)$, and variance proxy $v_t = 4(c_t - \eta_t)(c_t - \eta_{t+1})$:
  $$\hat{S}_{\text{AR,2day}} = \frac{1}{T - 1}\sum_{t=1}^{T-1}\sqrt{\max(0, v_t)}, \qquad \hat{S}_{\text{AR,pooled}} = \sqrt{\max\!\left(0,\; \frac{1}{T - 1}\sum_{t=1}^{T-1} v_t\right)}.$$
- **Amihud (2002):** Over positive dollar-volume days $\mathcal{D} = \{t : P_t V_t > 0\}$ ($D = |\mathcal{D}|$, default $\text{scale} = 10^6$):
  $$\text{ILLIQ} = \text{scale} \cdot \frac{1}{D}\sum_{t \in \mathcal{D}} \frac{|r_t|}{P_t V_t}.$$

### 4. Multi-Market Price Discovery (`discovery.rs`)

For $N \ge 2$ synchronous log-price series $p_t \in \mathbb{R}^N$ with Law-of-One-Price cointegrating matrix $\beta \in \mathbb{R}^{N \times (N-1)}$ ($\beta_\perp = \mathbf{1}_N$), estimate the VECM via Householder QR:

$$
\Delta p_t = c + \alpha \beta^\top p_{t-1} + \sum_{k=1}^{K} \Gamma_k \Delta p_{t-k} + \varepsilon_t, \qquad \varepsilon_t \sim (0, \Omega),
$$

with common-sample AIC/BIC/HQIC lag selection and finite-sample ($\text{dof} = T_{\text{eff}} - P$) or MLE covariance. Letting $\Gamma = I_N - \sum_{k=1}^K \hat{\Gamma}_k$ and unit-norm $\alpha_\perp$ satisfy $\hat{\alpha}^\top \alpha_\perp = 0$, the long-run VMA($\infty$) impact row is $\psi = \alpha_\perp / (\alpha_\perp^\top \Gamma \mathbf{1}_N)$:

- **Gonzalo & Granger (1995) Component Share:** $\text{CS}_i^{\text{GG}} = \psi_i / \sum_{j=1}^{N} \psi_j$ (unclamped).
- **Hasbrouck (1995) Information Shares:** For each ordering $\pi \in S_N$ with Cholesky factor $F^{(\pi)}(F^{(\pi)})^\top = P_\pi \hat{\Omega} P_\pi^\top$:
  $$\text{IS}_i^{(\pi)} = \frac{\left([(F^{(\pi)})^\top P_\pi \psi]_j\right)^2}{\psi^\top \hat{\Omega} \psi}, \qquad \text{IS}_i^{\text{lower}} = \min_{\pi} \text{IS}_i^{(\pi)}, \qquad \text{IS}_i^{\text{upper}} = \max_{\pi} \text{IS}_i^{(\pi)}.$$
- **Lien & Shrestha (2009) Modified IS:** Order-invariant share from the symmetric correlation matrix square root $F^* = D G \Lambda^{1/2} G^\top$.

### 5. Realized Kernel & Bipower Variation (`volatility.rs`)

Given intraday log-returns $r_1, \dots, r_n$ with realized autocovariances $\gamma_h = \sum_{j=h+1}^n r_j r_{j-h}$ ($\text{RV} = \gamma_0$):

$$
K(X) = \gamma_0 + 2 \sum_{h=1}^{H_{\max}} k\!\left(\frac{h}{H + 1}\right) \gamma_h, \qquad
k_{\text{Parzen}}(x) = \begin{cases} 1 - 6x^2 + 6|x|^3 & 0 \le |x| \le \tfrac{1}{2}, \\ 2(1 - |x|)^3 & \tfrac{1}{2} < |x| \le 1, \\ 0 & |x| > 1. \end{cases}
$$

The Parzen kernel is strictly positive semi-definite ($K_{\text{Parzen}}(X) \ge 0$ guaranteed for all $n, H$). Optimal plug-in bandwidth follows Barndorff-Nielsen et al. (2009):

$$
H^* = \left(\frac{80640}{151}\right)^{1/5} \hat{\xi}^{4/5} n^{3/5}, \qquad \hat{\xi}^2 = \frac{\hat{\omega}^2}{\widehat{\text{IV}}_{\text{sparse}}}.
$$

Also implements Bartlett, Cubic, and Tukey-Hanning$_2$ kernels, optional endpoint jittering, Bipower Variation $\text{BV} = \frac{\pi}{2} c_{\text{BV}} \sum_{j=2}^n |r_j||r_{j-1}|$, staggered (skip-1) BV, Tri-Power Quarticity $\text{TPQ} = n \mu_{4/3}^{-3} c_{\text{TPQ}} \sum_{j=3}^n |r_j|^{4/3}|r_{j-1}|^{4/3}|r_{j-2}|^{4/3}$, and BNS / Huang-Tauchen jump test statistics $Z_{\text{lin}}, Z_{\text{ratio}}, Z_{\text{log}}$ with $\vartheta = \frac{\pi^2}{4} + \pi - 5$.

### Key Academic References

- Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, Information, and Infrequently Traded Stocks. *The Journal of Finance*, 51(4), 1405–1436.
- Hasbrouck, J. (1995). One Security, Many Markets: Determining the Contributions to Price Discovery. *The Journal of Finance*, 50(4), 1175–1199.
- Corwin, S. A., & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *The Journal of Finance*, 67(2), 719–760.
- Abdi, F., & Ranaldo, A. (2017). A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low Prices. *The Review of Financial Studies*, 30(12), 4437–4480.
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2008). Designing Realized Kernels to Measure the ex post Variation of Equity Prices in the Presence of Noise. *Econometrica*, 76(6), 1481–1536.
- Additional foundational references implemented and cited in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md): Roll (1984, *JF*); Gonzalo & Granger (1995, *JBES*); Amihud (2002, *JFM*); Easley, Hvidkjaer & O'Hara (2002, *JF*); Barndorff-Nielsen & Shephard (2004, 2006, *JFEC*); Huang & Tauchen (2005, *JFEC*); Barndorff-Nielsen et al. (2009, *Econometrics J.*); Lien & Shrestha (2009, *JFM*); Lin & Ke (2011, *JFM*); Easley, López de Prado & O'Hara (2012, *RFS*); Yan & Zhang (2012, *JBF*); Louis (1982, *JRSS-B*).

---

## Quick Start

### Build from Source (Zero Dependencies)

```bash
cargo build --release
# Binary emitted at target/release/microstruct (or $CARGO_TARGET_DIR/release/microstruct)
```

### CLI Commands

```bash
# Self-contained synthetic demonstration across all 5 estimator families
./target/release/microstruct demo --threads 4

# Auto-detect CSV schema and run all applicable estimators
./target/release/microstruct estimate --input benchmarks/data/parity_hf.csv --output out.json

# Full-precision parity suite (outputs parity JSON fields)
./target/release/microstruct parity --input benchmarks/data/parity.csv --output parity_rust.json

# Cold + warm timing benchmark across N warm iterations
./target/release/microstruct bench --input benchmarks/data/scale.csv --runs 3 --threads 0

# Specialized subcommands
./target/release/microstruct pin        --input counts.csv    --threads 0
./target/release/microstruct vpin       --input ohlcv.csv     --bucket-volume 1000 --window 50 --df 0.25
./target/release/microstruct liquidity  --input daily.csv     --panel --overnight additive
./target/release/microstruct discovery  --input venues.csv    --bic 10
./target/release/microstruct volatility --input intraday.csv  --kernel parzen
```

### Rust Library API Example

Add `microstruct-core` as a path dependency (zero transitive crates):

```toml
[dependencies]
microstruct-core = { path = "crates/microstruct-core" }
```

```rust
use microstruct_core::discovery::{
    estimate_price_discovery, LagSelection, PriceDiscoveryConfig,
};
use microstruct_core::io::BuySellDay;
use microstruct_core::linalg::Matrix;
use microstruct_core::liquidity::{
    estimate_abdi_ranaldo, estimate_corwin_schultz, CorwinSchultzConfig,
};
use microstruct_core::pin::{estimate_pin, PinConfig};
use microstruct_core::volatility::{
    estimate_bipower_variation, estimate_realized_kernel_from_log_prices, BipowerConfig,
    RealizedKernelConfig,
};
use microstruct_core::Result;

fn run_pipeline(
    days: &[BuySellDay],
    highs: &[f64],
    lows: &[f64],
    closes: &[f64],
    venue_log_prices: Vec<f64>, // T x 3 row-major
    n_rows: usize,
    hf_log_prices: &[f64],
    hf_returns: &[f64],
) -> Result<()> {
    // 1. PIN MLE (Yan-Zhang 125-start grid, overflow-safe Lin-Ke log-sum-exp)
    let pin = estimate_pin(days, &PinConfig::default())?;
    println!("PIN = {:.6} (SE = {:?})", pin.pin, pin.se_pin);

    // 2. Corwin-Schultz (2012) & Abdi-Ranaldo (2017) spreads
    let cs = estimate_corwin_schultz(highs, lows, closes, &CorwinSchultzConfig::default())?;
    let ar = estimate_abdi_ranaldo(highs, lows, closes)?;
    println!(
        "CS = {:.6}, AR(2d/pool) = {:.6} / {:.6}",
        cs.mean_spread, ar.spread_two_day, ar.spread_pooled
    );

    // 3. Hasbrouck (1995) & Gonzalo-Granger (1995) 3-venue price discovery
    let prices = Matrix::from_row_major(n_rows, 3, venue_log_prices)?;
    let venues = vec!["BTCUSDT".into(), "BTCUSDC".into(), "BTCFDUSD".into()];
    let pd_cfg = PriceDiscoveryConfig {
        lag_selection: LagSelection::Bic { max_lags: 5 },
        ..PriceDiscoveryConfig::default()
    };
    let pd = estimate_price_discovery(&prices, Some(&venues), &pd_cfg)?;
    for s in &pd.shares {
        println!(
            "{}: IS=[{:.4}, {:.4}] GG={:.4} MIS={:.4}",
            s.venue_name, s.hasbrouck_lower, s.hasbrouck_upper, s.gonzalo_granger, s.modified_is
        );
    }

    // 4. Parzen Realized Kernel (BNHLS optimal bandwidth) & Bipower Variation
    let rk = estimate_realized_kernel_from_log_prices(hf_log_prices, &RealizedKernelConfig::default())?;
    let bv = estimate_bipower_variation(hf_returns, &BipowerConfig::default())?;
    println!(
        "Parzen RK = {:.6e} (H* = {:.2}), BV = {:.6e}, Z_ratio = {:?}",
        rk.realized_kernel, rk.bandwidth, bv.bipower_variation, bv.z_ratio
    );

    Ok(())
}
```

See also the self-contained Monte Carlo & DiD policy replication suite in [`examples/phd_replication.rs`](examples/phd_replication.rs) (`cargo run --release --example phd_replication`) and the public empirical pipeline in [`examples/real_data_analysis.py`](examples/real_data_analysis.py).

---

## Python, R & Stata Wrappers (Zero Extra Crates)

Researchers can call the compiled `microstruct` binary directly from Python, R, or Stata without adding PyO3, extendr, or any external Rust/SSC dependencies. All three wrappers automatically locate the compiled executable (`MICROSTRUCT_BIN` → `$CARGO_TARGET_DIR` → `target/release/microstruct` → `PATH`) and marshal tables via temporary CSV/JSON files.

### Python (`wrappers/python/microstruct_py.py`)

Requires only Python stdlib + `numpy` (optional `pandas.DataFrame` support via duck-typing). Returns structured dictionaries with `np.ndarray` (`float64`) fields (`params`, `se_params`, `spreads`, `matrix`, `hasbrouck_mid`, `gonzalo_granger`, `shares_matrix`, `variation_vector`, `summary_vector`):

```python
import sys
sys.path.insert(0, "wrappers/python")
import microstruct_py as ms

pin = ms.estimate_pin("benchmarks/data/scale_pin.csv", panel=True, threads=4)   # pin["pin"], pin["params"] (N x 5)
liq = ms.estimate_liquidity("benchmarks/data/parity.csv", panel=True)           # liq["matrix"] (N x 5)
pd  = ms.estimate_discovery("benchmarks/data/parity_discovery.csv", bic=5)      # pd["shares_matrix"] (V x 5)
vol = ms.estimate_volatility("benchmarks/data/parity_hf.csv", kernel="parzen")  # vol["variation_vector"]
vp  = ms.estimate_vpin("benchmarks/data/parity_hf.csv", bucket_volume=100, window=50)
```

### R (`wrappers/r/microstruct.R`)

Uses `data.table::fwrite` for fast CSV marshaling and a built-in pure base-R RFC-8259 JSON parser (with automatic `jsonlite` fast-path if installed). Returns tidy R lists and `data.frame`s:

```r
source("wrappers/r/microstruct.R")

pin <- microstruct_pin("benchmarks/data/scale_pin.csv", panel = TRUE, threads = 4L)
liq <- microstruct_liquidity(daily_dt, panel = TRUE, overnight = "additive")
pd  <- microstruct_discovery(venues_dt, bic = 5L)   # pd$shares is a tidy data.frame
vol <- microstruct_volatility(hf_dt, kernel = "parzen")
vp  <- microstruct_vpin(hf_dt, bucket_volume = 100, window = 50L)
```

### Stata (`wrappers/stata/microstruct.ado`)

Wraps `microstruct` via `export delimited` to a temporary CSV + `shell`, parses JSON natively in built-in Mata (zero SSC dependencies), posts estimation results to `e()` (including `e(b)`, `e(V)`, `e(shares)`, and `e(panel_results)`), and mirrors all numeric scalars into `r()`:

```stata
adopath ++ "wrappers/stata"

microstruct pin buys sells, threads(4)
display e(pin) " (SE = " r(se_pin) ")"

microstruct liquidity open high low close volume, panel(asset) date(date) saving(spreads.csv) replace
microstruct discovery lp_nyse lp_nasdaq lp_bats, bic(5)
matrix list e(shares)

microstruct volatility close, kernel(parzen)
display e(rk) " | Jump Z_ratio = " r(z_ratio)
```

---

## Numerical Parity & Verification

Every estimator targets a strict **`1e-8`** parity tolerance across independent Python (NumPy/SciPy/pandas), R 4.6.2 (`data.table`), and StataNow 19.5 SE implementations.

### Cross-Engine Parity (`benchmarks/results.json`)

| Dataset | Family | Comparison | Fields | `max_abs_diff` | `max_rel_diff` | Exceeding `1e-8` |
|---|---|---|---:|---:|---:|---:|
| `scale.csv` | `panel_liquidity` | `rust_m4` vs `rust_m5`/`rust_mm4`/`rust_ms5` | 25 | `0.000e+00` | `0.000e+00` | 0 |
| `scale.csv` | `panel_liquidity` | `rust_m4` vs `python_m4` | 25 | `6.939e-18` | `6.939e-18` | 0 |
| `scale.csv` | `panel_liquidity` | `rust_m4` vs `r_m5` (R 4.6.2) | 25 | `2.776e-17` | `2.776e-17` | 0 |
| `scale.csv` | `panel_liquidity` | `rust_m4` vs `stata_mm4` (StataNow 19.5 SE) | 25 | `6.939e-18` | `6.939e-18` | 0 |
| `parity.csv` | `panel_liquidity` | `python_m4` vs `r_m5` / `stata_mm4` | 575 | `1.874e-16` / `6.939e-18` | `1.874e-16` / `6.939e-18` | 0 |
| `parity.csv` | `panel_pin` | `python_m4` vs `r_m5` / `stata_mm4` | 810 | `1.304e-08` / `2.852e-09` | `2.104e-13` / `4.756e-13` | 0 |
| `parity.csv` | `discovery` | `python_m4` vs `r_m5` / `stata_mm4` | 52 | `8.771e-15` / `2.748e-15` | `8.771e-15` / `2.748e-15` | 0 |
| `parity_hf.csv` | liq + vol + VPIN | `python_m4` vs `r_m5` / `stata_mm4` | 51 | `6.787e-11` / `2.262e-11` | `1.737e-13` / `5.790e-14` | 0 |
| `parity_discovery.csv` | `discovery` | `python_m4` vs `r_m5` / `stata_mm4` | 52 | `1.080e-11` / `1.492e-13` | `1.033e-11` / `5.774e-14` | 0 |

### Rust vs. Python Full Parity Suite (`benchmarks/parity_summary.json`, tolerance `1e-8`)

All 3 parity datasets and all 4 scale datasets passed with **0 failures** (`all_passed: true`):

- `parity.csv` (1,437 fields: liquidity + PIN + 3-venue discovery): `max_abs_diff = 1.863e-09` (`panel_pin.assets[9].kernel_log_likelihood`), `max_rel_diff = 2.468e-13`.
- `parity_hf.csv` (51 fields: real Binance `BTCUSDT` liquidity + volatility + VPIN): `max_abs_diff = 2.262e-11` (`vpin.trailing_volume_discarded`), `max_rel_diff = 8.118e-14`.
- `parity_discovery.csv` (52 fields: real Binance 3-venue VECM discovery): `max_abs_diff = 6.417e-14` (`discovery.psi[1]`), `max_rel_diff = 5.815e-14`.

Note: On `panel_pin`, `~1e-8` / `~1e-9` absolute differences occur on `kernel_log_likelihood` and `aic` values of magnitude `~10^5–10^6`, corresponding to relative differences of `~10^-13` (both absolute and relative criteria are checked, failing only when both exceed `1e-8`).

### Running Local Verification

CI is 100% local (zero `.github/workflows/` files). Run the full gate suite:

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` executes four checks:
1. Verifies zero `.github/workflows` files exist.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` — 73 tests passing (`23` unit tests in `microstruct-core`, `5` parallel/determinism integration tests in `integration.rs`, `39` analytical/finite-difference/Monte Carlo/invariance/robustness/audit tests in `integration_tests.rs`, and `6` CLI end-to-end tests in `cli_tests.rs`).

To regenerate benchmark data and re-run the Python parity harness locally:

```bash
python3 benchmarks/generate_data.py
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. CSV I/O:** Rust delivers its largest speedups on compute-intensive optimization and matrix workloads—**443.57×** compute speedup (**437.26×** E2E) over Python/SciPy on 100-asset 125-start PIN MLE (`scale_pin.csv` in `parity_summary.json`), **52.44×** compute (**27.40×** E2E) on 40k-row VECM price discovery (`scale_discovery.csv`), **42.03×** compute (**6.41×** E2E) on 200k-bar high-frequency volatility + VPIN (`scale_hf.csv`), and **20.70×–65.62×** compute speedup across Python, R, and StataNow on the 500k-row daily liquidity panel (`scale.csv`). On wide 55.7 MB text CSV scans (`scale.csv`), zero-dependency UTF-8 `BufReader` CSV parsing (`15.02–33.20 ms` on Apple Silicon hosts, `85.70 ms` on `b1`) is slightly slower than C-accelerated `data.table::fread` (`19.00 ms` on `m5`) and `pandas.read_csv` on `b1` (`71.62 ms`), though Rust still wins end-to-end across every completed comparison (`1.76×–30.55×`). Researchers embedding `microstruct-core` in-memory eliminate CSV parsing entirely.
- **Single-core vs. multi-core scaling:** `std::thread::scope` scales effectively across independent panel assets, multi-start PIN optimization points, VECM lag candidates, chunked liquidity/bipower streams, and large autocovariance sweeps (`rust_ms5` at 18 threads reaches `0.90 ms` warm compute on 500k rows vs. `8.72 ms` at 1T, `9.70×` scaling; `rust_b1` at 16 threads reaches `3.24 ms` vs. `27.09 ms` at 1T, `8.37×` scaling). Inherently sequential passes—such as volume-clock bucket carry-over in VPIN—remain single-core memory-bandwidth bound.
- **Econometric & numerical edge cases:**
  - *PIN boundary solutions:* When $\hat{\alpha}$ or $\hat{\delta}$ converges within `boundary_tol` (`1e-6`) of `0` or `1` (or $\hat{\mu} \approx 0$), the 5D observed Hessian is singular; `se_pin` is returned as `None` with `at_boundary = true` rather than fabricating unstable standard errors.
  - *Hasbrouck permutation scaling:* Exhaustive `N!` Cholesky permutation bounds run for `N <= 7` (`7! = 5,040`). For `N > 7`, `microstruct-core` reports exact closed-form first- and last-position shares supplemented by deterministic Monte Carlo permutations (default `5,000`, `seed = 42`). Gonzalo-Granger Component Shares are intentionally unclamped because empirical opposite-sign adjustment speeds can legitimately produce shares outside `[0, 1]`.
  - *BNHLS (2009) constant rounding:* `BandwidthMode::OptimalBnhls` uses the exact analytical constant $(80640/151)^{1/5} \approx 3.51168077$, which differs by `~0.05%` from the 3-digit rounded `3.5134` printed in BNHLS (2009, p. C12).
  - *Fleet JSON completeness:* As noted above, `benchmarks/results.json` records `primary_rc = 124` (timeout) for the `b1` orchestration job (`rust_b1`, `rust_parity`, `python_b1` are `null`); completed `b1` Rust-vs-Python timings and full 1,437-field parity checks are documented separately from `benchmarks/parity_summary.json`.

---

## License

MIT License — see [LICENSE](LICENSE).
