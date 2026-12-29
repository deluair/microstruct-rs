# PhD Econometrics & Empirical Finance Guide — `microstruct-rs`

A self-contained technical reference for empirical market microstructure researchers using `microstruct-rs` (`microstruct-core` / `microstruct-cli`). Covers exact structural equations, identification assumptions, asymptotic inference, common empirical pitfalls, diagnostic interpretation, verified Monte Carlo size/power evidence from [`examples/phd_replication.rs`](../examples/phd_replication.rs), and step-by-step migration from Stata, R, and Python.

Complete numerical implementation notes and linear-algebra proofs reside in [`docs/MATH_SPEC.md`](MATH_SPEC.md); dataset provenance and SHA-256 hashes reside in [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

---

## 1. Reproducing the Worked Replication & Monte Carlo Suite

Build and run the zero-dependency replication harness directly from the repository root:

```bash
cargo run --release --example phd_replication
```

The script uses only `std` and `microstruct-core` (`#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()` calls, deterministic `Xoshiro256++` seeding via `microstruct_core::rng::Rng`), executes in **~3.0 s** on 16 cores in release mode, runs internal statistical sanity checks, and prints five copy-paste-ready `booktabs` + `threeparttable` LaTeX tables:

- **Table 1:** Monte Carlo finite-sample bias, RMSE, empirical SD vs. Louis (1982) analytical SE, 95% CI coverage, 5% Wald size, and 5% power for PIN MLE ($T \in \{60, 120, 250, 500\}$, $R = 200$).
- **Table 2:** Bipower Variation linear and log-transformed 95% CI coverage plus BNS / Huang–Tauchen jump test size ($\kappa = 0$) and power ($\kappa \in \{50, 80, 120\}$ bps) across $n \in \{78, 195, 390, 780\}$ ($R = 500$).
- **Table 3:** Monte Carlo accuracy for Roll / Corwin–Schultz / Abdi–Ranaldo spreads (Panel A), Parzen Realized Kernel vs. naive RV under microstructure noise (Panel B), and 2-venue VECM price discovery shares (Panel C).
- **Table 4:** Worked Difference-in-Differences (DiD) market-structure policy pilot (40 equities, Pre/Post 125 days, 3-venue fee-cap leadership shift, and intraday volatility/jump/VPIN regime shift; seed `20261229`).
- **Table 5:** Real-data empirical replication on Binance Spot BTC 1-minute klines (`benchmarks/data/parity_discovery.csv`, 5,000 bars; `benchmarks/data/parity_hf.csv`, 10,000 bars; automatically included when those CSVs are present).

---

## 2. Structural Equations, Identification Assumptions & Asymptotic Inference

### 2.1 Probability of Informed Trading (PIN) — `microstruct_core::pin`

**Model & Exact Estimator.** Daily buy and sell trade counts $(B_t, S_t)_{t=1}^T$ follow a three-state latent Poisson mixture with $\theta = (\alpha, \delta, \mu, \varepsilon_b, \varepsilon_s)^\top$ (default EHO 2002 / Yan & Zhang 2012; restrict $\varepsilon_b = \varepsilon_s = \varepsilon$ for EKOP 1996):

$$
P(B_t, S_t \mid \theta) = (1 - \alpha)\,\mathrm{Pois}(B_t; \varepsilon_b)\,\mathrm{Pois}(S_t; \varepsilon_s)
+ \alpha\delta\,\mathrm{Pois}(B_t; \varepsilon_b)\,\mathrm{Pois}(S_t; \mu + \varepsilon_s)
+ \alpha(1 - \delta)\,\mathrm{Pois}(B_t; \mu + \varepsilon_b)\,\mathrm{Pois}(S_t; \varepsilon_s),
$$

$$
\mathrm{PIN}(\theta) = \frac{\alpha\mu}{\alpha\mu + \varepsilon_b + \varepsilon_s} \in [0, 1].
$$

`microstruct-rs` evaluates the exact Lin & Ke (2011) log-sum-exp factorization (avoiding IEEE-754 `B_t!` overflow for $B_t > 170$ and EHO midpoint underflow for large $|B_t - S_t|$) over the 125-point Yan & Zhang (2012) moment-matched starting grid $(\alpha_0, \delta_0, \gamma_0) \in \{0.1, 0.3, 0.5, 0.7, 0.9\}^3$, optimizing in unconstrained logit/log coordinates via analytical-gradient BFGS with damped Newton polish.

**Identification Assumptions.**
1. *Conditional independence:* Given latent state $z_t \in \{0,1,2\}$, $B_t \perp S_t$ are independent Poisson with constant stationary arrival rates across $t = 1,\dots,T$.
2. *Serial i.i.d. information arrival:* Daily news indicators $z_t$ are i.i.d. draws; clustering of earnings/macro announcements violates i.i.d. likelihood independence.
3. *Non-degenerate informed flow:* $\alpha \in (0, 1)$, $\delta \in (0, 1)$, and $\mu > 0$. If $\mu = 0$, $(\alpha, \delta)$ are unidentified (Davies problem).
4. *Accurate trade classification:* $(B_t, S_t)$ reflect true initiator side (errors in Lee–Ready or quote-rule signing induce attenuation bias in $\hat{\mu}$ and $\widehat{\mathrm{PIN}}$).

**Asymptotic Inference.** For interior MLEs, `pin_observed_hessian` computes the exact observed Hessian $H(\hat{\theta}) = \nabla_\theta^2 \ell(\hat{\theta})$ via Louis's (1982) missing-information identity. The asymptotic covariance is $\widehat{\Sigma}_\theta = (-H(\hat{\theta}))^{-1}$, and with $D = \hat{\alpha}\hat{\mu} + \hat{\varepsilon}_b + \hat{\varepsilon}_s$:

$$
\operatorname{SE}(\widehat{\mathrm{PIN}}) = \sqrt{(\nabla_\theta \mathrm{PIN})^\top \widehat{\Sigma}_\theta (\nabla_\theta \mathrm{PIN})}, \qquad
\nabla_\theta \mathrm{PIN} = D^{-2}\bigl(\hat{\mu}(\hat{\varepsilon}_b + \hat{\varepsilon}_s),\; 0,\; \hat{\alpha}(\hat{\varepsilon}_b + \hat{\varepsilon}_s),\; -\hat{\alpha}\hat{\mu},\; -\hat{\alpha}\hat{\mu}\bigr)^\top.
$$

Two-sided $(1-\gamma)$ Wald CI: $\widehat{\mathrm{PIN}} \pm z_{1-\gamma/2}\,\operatorname{SE}(\widehat{\mathrm{PIN}})$. When $\hat{\alpha}$ or $\hat{\delta}$ lies within `boundary_tol` (`1e-6`) of $\{0,1\}$, `at_boundary = true` and `se_pin = None`.

---

### 2.2 Volume-Synchronized Probability of Informed Trading (VPIN) — `microstruct_core::vpin`

**Model & Exact Estimator.** For bar price changes $\Delta P_i$ with sample standard deviation $\hat{\sigma}_{\Delta P}$ (divisor $N-1$) and bar volume $V_i$, Bulk Volume Classification (Easley, López de Prado & O'Hara, 2012) sets:

$$
V_i^B = V_i \cdot Z\!\left(\frac{\Delta P_i}{\hat{\sigma}_{\Delta P}}\right), \qquad
V_i^S = V_i - V_i^B, \qquad
Z \in \{\Phi,\; F_\nu\;\text{with }\nu > 0\}.
$$

Volume is allocated proportionally into equal-volume buckets of size $V$ (incomplete tail discarded), and over rolling window $n$ buckets:

$$
\mathrm{VPIN}_\tau = \frac{1}{n V} \sum_{j=\tau-n+1}^{\tau} |V_j^B - V_j^S| \in [0, 1].
$$

`BvcMode::ExactSignedVolume` bypasses BVC when exchange-reported taker-buy volume is available.

**Identification Assumptions.**
1. *Monotone price-impact mapping:* Bar-level standardized price changes $\Delta P_i / \hat{\sigma}_{\Delta P}$ are positively correlated with net order imbalance within bar $i$.
2. *Scale stability:* $\hat{\sigma}_{\Delta P}$ is representative of the bar-level return dispersion over the sample (heavy tails favor Student-$t$ $F_\nu$ over Normal $\Phi$).
3. *Appropriate volume clock:* Bucket size $V$ (canonically $\mathrm{ADV}/50$) captures a comparable amount of trading activity across regimes; fixing $V$ across large structural volume shifts alters sampling frequency.

**Inference Note.** VPIN is an empirical flow-toxicity index, not a structural MLE with a parametric Hessian. Use the **expanding-window empirical CDF** (`cdf_expanding`) for real-time crash/warning evaluation and reserve `cdf_full_sample` strictly for ex-post descriptive summaries.

---

### 2.3 Low-Frequency Liquidity & Effective Spreads — `microstruct_core::liquidity`

**Equations.**
- **Roll (1984) & Harris (1990):** For returns $r_t = \ln(P_t/P_{t-1})$ and lag-1 autocovariance $\hat{\gamma}_1$ (default `SamplePair`, divisor $n-1$):
  $$\hat{s}_{\mathrm{Roll}} = 2\sqrt{\max(0, -\hat{\gamma}_1)}, \qquad \hat{s}_{\mathrm{Harris}} = 2\operatorname{sgn}(-\hat{\gamma}_1)\sqrt{|\hat{\gamma}_1|}.$$
- **Corwin & Schultz (2012):** Using adjacent daily $(H_{t-1}, L_{t-1}, C_{t-1})$ and $(H_t, L_t, C_t)$ (default `AdditiveTwoDay` overnight gap adjustment):
  $$\beta_t = \ln^2(H_{t-1}/L_{t-1}) + \ln^2(H_t/L_t), \quad \gamma_t = \ln^2(H_{t-1,t}/L_{t-1,t}),$$
  $$\alpha_t = (\sqrt{2}+1)(\sqrt{\beta_t}-\sqrt{\gamma_t}), \quad \bar{S}_{\mathrm{CS}} = \frac{1}{T-1}\sum_{t=2}^{T}\max\!\left(0,\; 2\tanh(\alpha_t/2)\right).$$
- **Abdi & Ranaldo (2017):** With $c_t = \ln C_t$, $\eta_t = \frac{1}{2}(\ln H_t + \ln L_t)$, and $v_t = 4(c_t - \eta_t)(c_t - \eta_{t+1})$:
  $$\hat{S}_{\mathrm{AR,2day}} = \frac{1}{T-1}\sum_{t=1}^{T-1}\sqrt{\max(0, v_t)}, \qquad \hat{S}_{\mathrm{AR,pooled}} = \sqrt{\max\!\left(0,\;\frac{1}{T-1}\sum_{t=1}^{T-1} v_t\right)}.$$
- **Amihud (2002):** Over positive dollar-volume days $\mathcal{D} = \{t : P_t V_t > 0\}$ ($D = |\mathcal{D}|$, default `scale = 1e6`):
  $$\mathrm{ILLIQ} = \mathrm{scale} \cdot \frac{1}{D}\sum_{t \in \mathcal{D}} \frac{|r_t|}{P_t V_t}.$$

**Identification Assumptions.**
1. *Efficient random-walk mid-price:* Log efficient price follows a martingale $m_t = m_{t-1} + u_t$ with zero serial correlation in $u_t$ (required for Roll, CS, and AR).
2. *Constant bid-ask bounce:* Trade signs $q_t \in \{-1, +1\}$ are i.i.d. with $\Pr(q_t = +1) = 1/2$, independent of $u_t$, with constant proportional effective spread $s$.
3. *Volatility proportionality (CS only):* Two-day return variance is twice one-day variance ($\sigma^2_{2d} = 2\sigma^2_{1d}$), continuous intraday price paths (no jumps), and no unadjusted overnight gaps.
4. *Close-midrange orthogonality (AR):* Overnight jumps affect $c_t - \eta_{t+1}$ symmetrically with zero conditional expectation, granting AR theoretical immunity to overnight gaps without ad-hoc shifting.
5. *Price-impact proportionality (Amihud):* $|r_t|/(P_t V_t)$ proxies Kyle's $\lambda$ price impact up to volatility scaling; cross-sectional comparisons require adjusting for tick size and market-cap/volume scale.

**Asymptotic Inference.** For cross-sectional/panel policy evaluations (such as Table 4), estimate asset-level spreads separately in Pre/Post windows (or monthly panels) and conduct inference across assets using heteroskedasticity-robust Welch/cluster-robust SEs — not naive daily i.i.d. SEs on overlapping two-day CS/AR pairs.

---

### 2.4 Multi-Market VECM Price Discovery — `microstruct_core::discovery`

**Model & Exact Estimator.** For $N \ge 2$ synchronous log-price series $p_t \in \mathbb{R}^N$ sharing one fundamental efficient price ($\beta_\perp = \mathbf{1}_N$, cointegrating rank $r = N-1$):

$$
\Delta p_t = c + \alpha \beta^\top p_{t-1} + \sum_{k=1}^{K}\Gamma_k \Delta p_{t-k} + \varepsilon_t, \qquad \varepsilon_t \sim (0, \Omega).
$$

Estimated via Householder QR with common-sample AIC/BIC/HQIC lag selection. With $\Gamma = I_N - \sum_{k=1}^K \hat{\Gamma}_k$ and unit-norm $\alpha_\perp \perp \hat{\alpha}$, the long-run VMA($\infty$) impact row is $\psi = \alpha_\perp / (\alpha_\perp^\top \Gamma \mathbf{1}_N)$:

- **Gonzalo & Granger (1995):** $\mathrm{CS}_i^{\mathrm{GG}} = \psi_i / \sum_{j=1}^N \psi_j$ (sum to 1; intentionally unclamped).
- **Hasbrouck (1995):** Across all $N!$ Cholesky orderings $\pi$ ($N \le 7$; closed-form first/last plus Monte Carlo for $N > 7$):
  $$\mathrm{IS}_i^{(\pi)} = \frac{([(F^{(\pi)})^\top P_\pi \psi]_j)^2}{\psi^\top \hat{\Omega} \psi}, \qquad \mathrm{IS}_i^{\mathrm{mid}} = \frac{1}{2}\bigl(\min_\pi \mathrm{IS}_i^{(\pi)} + \max_\pi \mathrm{IS}_i^{(\pi)}\bigr).$$
- **Lien & Shrestha (2009):** Order-invariant $\mathrm{MIS}_i = ([\psi^\top F^*]_i)^2 / (\psi^\top \hat{\Omega} \psi)$ using symmetric correlation square root $F^* = D G \Lambda^{1/2} G^\top$.

**Identification Assumptions.**
1. *Exact cointegration of rank $N - 1$:* All $N$ series are $I(1)$ and satisfy the Law of One Price up to constant basis/fee offsets ($c$). Non-zero time-varying fees or de-pegged stablecoins violate $\beta^\top p_t \sim I(0)$.
2. *Strict timestamp synchronization:* Quotes/trades must align to a common clock; staleness or timestamp jitter creates spurious lead-lag bias toward the slower clock.
3. *Adequate lag order $K$:* Residuals $\hat{\varepsilon}_t$ must be serially uncorrelated so $\hat{\Omega}$ captures purely contemporaneous cross-venue innovation correlation.
4. *Identification of Hasbrouck shares:* Only the **interval** $[\mathrm{IS}_i^{\mathrm{lower}}, \mathrm{IS}_i^{\mathrm{upper}}]$ is point-identified when $\Omega$ is non-diagonal; narrower intervals require higher sampling frequency (reducing contemporaneous correlation $\rho$).

---

### 2.5 Realized Kernel & Bipower Variation — `microstruct_core::volatility`

**Equations.** Given intraday log-returns $r_1, \dots, r_n$ with realized autocovariances $\gamma_h = \sum_{j=h+1}^n r_j r_{j-h}$ ($\mathrm{RV} = \gamma_0$):

- **Non-negative Parzen Realized Kernel (BNHLS 2008, 2009):**
  $$K(X) = \gamma_0 + 2\sum_{h=1}^{H_{\max}} k_{\mathrm{Parzen}}\!\left(\frac{h}{H+1}\right)\gamma_h, \qquad H^* = \left(\frac{80640}{151}\right)^{1/5}\hat{\xi}^{4/5} n^{3/5}, \quad \hat{\xi}^2 = \frac{\hat{\omega}^2}{\widehat{\mathrm{IV}}_{\mathrm{sparse}}}.$$
  Note: `OptimalBnhls` uses the exact analytical constant $(80640/151)^{1/5} \approx 3.51168077$, differing by ~0.05% from the 3-digit rounded `3.5134` printed in BNHLS (2009, p. C12).
- **Bipower Variation & Tri-Power Quarticity (BNS 2004, 2006; Huang & Tauchen 2005):**
  $$\mathrm{BV} = \frac{\pi}{2}\, c_{\mathrm{BV}} \sum_{j=2}^{n} |r_j||r_{j-1}|, \qquad \mathrm{TPQ} = n \mu_{4/3}^{-3}\, c_{\mathrm{TPQ}} \sum_{j=3}^{n} |r_j|^{4/3}|r_{j-1}|^{4/3}|r_{j-2}|^{4/3}.$$
- **Jump Tests ($\vartheta_{\mathrm{jump}} = \frac{\pi^2}{4} + \pi - 5 \approx 0.60899$):**
  $$Z_{\mathrm{lin}} = \frac{\mathrm{RV}-\mathrm{BV}}{\sqrt{\frac{\vartheta_{\mathrm{jump}}}{n}\mathrm{TPQ}}}, \quad Z_{\mathrm{ratio}} = \frac{(\mathrm{RV}-\mathrm{BV})/\mathrm{RV}}{\sqrt{\frac{\vartheta_{\mathrm{jump}}}{n}\max(1,\mathrm{TPQ}/\mathrm{BV}^2)}}, \quad Z_{\mathrm{log}} = \frac{\ln\mathrm{RV}-\ln\mathrm{BV}}{\sqrt{\frac{\vartheta_{\mathrm{jump}}}{n}\max(1,\mathrm{TPQ}/\mathrm{BV}^2)}}.$$

**Identification Assumptions.**
1. *Itô semimartingale log-price:* Efficient log-price satisfies $dp_t = \mu_t dt + \sigma_t dW_t + J_t dN_t$ with finite-activity jumps $N_t$.
2. *Microstructure noise (RK):* Observed price $p_t^{\mathrm{obs}} = p_t + u_t$ with weakly dependent/i.i.d. noise $u_t$ orthogonal to $p_t$; endogeneity or extreme autocorrelation requires adjusting `noise_subgrid_q` and `jitter_endpoints`.
3. *No noise in standard BV/jump tests:* Unadjusted BV and $Z_{\mathrm{ratio}}/Z_{\mathrm{log}}$ assume noise-free returns (typically 5-minute sampling for liquid equities, or `staggered_bipower_variation` when tick noise persists).

**Asymptotic 95% CIs for $\mathrm{IV}$ via BV.** Using $\vartheta_{\mathrm{BV}} = \frac{\pi^2}{4} + \pi - 3 \approx 2.60899$ (BNS 2004, Theorem 3):
- *Linear:* $\mathrm{BV} \pm z_{0.975}\sqrt{\frac{\vartheta_{\mathrm{BV}}}{n}\mathrm{TPQ}}$.
- *Log-transformed (positive-definite, better small-$n$ coverage):* $\exp\!\left(\ln\mathrm{BV} \pm z_{0.975}\sqrt{\frac{\vartheta_{\mathrm{BV}}}{n}\frac{\mathrm{TPQ}}{\mathrm{BV}^2}}\right)$.

---

## 3. Common Empirical Pitfalls & Diagnostic Interpretation Cookbook

| Symptom / Pitfall | Root Cause | Diagnostic to Check | Fix in `microstruct-rs` |
|---|---|---|---|
| **PIN MLE returns `NaN` or wrong local optimum** | Overflow of $B_t!$ for $B_t > 170$ or single-start optimizer trapped in local max | `n_starts_feasible`, `n_starts_converged`, `log_likelihood` | Already solved by default: Lin–Ke (2011) log-sum-exp + 125-start Yan–Zhang grid |
| **PIN `se_pin` is `None`** | $\hat{\alpha}$ or $\hat{\delta}$ hit $\{0,1\}$ boundary (singular 5D Hessian) | `at_boundary == true` | Do **not** fabricate SEs; pool longer window $T$ or test `SymmetricUninformed` |
| **Roll spread equals `0.0`** | Finite-sample positive lag-1 return autocovariance ($\hat{\gamma}_1 \ge 0$) | `is_positive_cov == true` | Report truncation rate; use `harris_signed_spread` in regressions or prefer AR Pooled |
| **CS / AR 2-day spread below true spread** | Zero-truncation of negative two-day spreads + Jensen's inequality | `fraction_negative` (often 20–40%) | Use `spread_pooled` (`AbdiRanaldoResult`) when pooling across $T \ge 120$ days (see Table 3A) |
| **CS spikes relative to AR around earnings** | Large overnight jumps break CS two-day variance ratio | Compare `OvernightAdjustment::None` vs `AdditiveTwoDay` vs AR | Default to `AdditiveTwoDay` for CS and cross-check with overnight-immune AR |
| **Hasbrouck $[\mathrm{IS}^{\mathrm{lo}}, \mathrm{IS}^{\mathrm{hi}}]$ too wide** | High contemporaneous residual correlation $\rho$ across venues | `hasbrouck_upper - hasbrouck_lower` (e.g., 0.32 at $\rho = 0.40$) | Sample at finer synchronous clock; report full interval + order-invariant `modified_is` |
| **GG Component Shares $< 0$ or $> 1$** | Opposite-sign/collinear adjustment coefficients $\hat{\alpha}$ across venues | `gonzalo_granger` (sums to 1.0 even outside $[0,1]$; see Table 5A) | Do **not** clamp GG; report alongside bounded Hasbrouck IS and Lien–Shrestha MIS |
| **Naive RV blows up at 1s/1m sampling** | Microstructure bounce adds $+2n\omega^2$ bias to $\mathrm{RV}$ | Compare `realized_variance` vs `realized_kernel` as $n$ grows | Use `KernelType::Parzen` with `OptimalBnhls` (guaranteed $K(X) \ge 0$) and optional `jitter_endpoints` |
| **BNS jump test over-rejects under noise** | Bid-ask bounce distorts $\mathrm{RV} - \mathrm{BV}$ differently from $\mathrm{TPQ}$ | Compare `bipower_variation` vs `staggered_bipower_variation` | Use sparser bars (e.g. 5-min), `include_staggered: true`, and `z_log_ratio` at small $n$ |
| **VPIN crashes/triggers look "predictive" in-sample** | Look-ahead bias from full-sample CDF ranking or raw volatility confound | Compare `cdf_full_sample` vs `cdf_expanding`; regress VPIN on $\sqrt{\mathrm{BV}}$ | Always use `cdf_expanding` in backtests and control for realized volatility (Andersen & Bondarenko, 2014) |

---

## 4. Worked Monte Carlo Power Study & Policy Replication Results

All numbers below are reproduced verbatim from `cargo run --release --example phd_replication` (`2.97 s` elapsed, all sanity checks passed, deterministic seeds).

### 4.1 Finite-Sample Properties (Tables 1–3)

- **PIN MLE (Table 1; $\text{PIN}^* = 0.083665$, $R = 200$):** Mean analytical Louis-identity SE closely tracks empirical SD across every sample size, eliminating boundary failures (`0/200` at every $T$).

| $T$ | Bias | RMSE | Emp. SD | Mean SE | 95% Cov. | 5% Size | 5% Power ($-2.0$ pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | $-0.00021$ | $0.01473$ | $0.01477$ | $0.01406$ | $91.0\%$ | $9.0\%$ | $26.5\%$ |
| 120 | $-0.00027$ | $0.01017$ | $0.01019$ | $0.01003$ | $93.0\%$ | $7.0\%$ | $52.5\%$ |
| 250 | $+0.00005$ | $0.00689$ | $0.00691$ | $0.00694$ | $95.0\%$ | $5.0\%$ | $84.0\%$ |
| 500 | $+0.00037$ | $0.00499$ | $0.00499$ | $0.00493$ | $94.5\%$ | $5.5\%$ | $99.0\%$ |

  *Takeaway:* Standard 1-year daily panels ($T \approx 250$) achieve exact nominal 95% CI coverage (`95.0%`) and 84% power against a 2.0 pp shift; quarterly panels ($T = 60$) show mild anti-conservatism (`9.0%` size) and low power (`26.5%`), so quarterly PIN estimates should be pooled or analyzed cross-sectionally.

- **Bipower Variation & Jump Tests (Table 2; $\text{IV}^* = 4.0\times 10^{-4}$, $R = 500$):** Both linear and log CIs hit ~95% coverage (`93.4%–95.6%`), with the log CI slightly better calibrated at $n=78$ (`95.6%` vs `94.0%`). At 5% nominal level, `Z_ratio` size converges to `4.0%–4.6%` for $n \ge 195$, while power against an 80 bps jump rises from `19.6%` ($n=78$) to `95.2%` ($n=780$), and against a 120 bps jump reaches `99.2%` at $n=390$ and `100.0%` at $n=780$ (smallest 50 bps jump: `10.0%/11.6%` at $n=78$ to `41.6%/43.2%` at $n=780$).

- **Spreads (Table 3A; $s^* = 150$ bps, $R = 120$):** Roll suffers high variance (`RMSE = 70.5 bps`, `10.0%` zero-truncation at $T=60$, falling to `21.3 bps` at $T=500$). Both CS and AR 2-day show persistent downward truncation bias (`-26.7` and `-28.1 bps` at $T=500$). **AR Pooled** dominates at every $T \ge 120$, reaching `Bias = -2.5 bps` and `RMSE = 7.8 bps` at $T=500$ (**2.7×** lower RMSE than Roll, **3.5×** lower than CS/AR 2-day).

- **Parzen RK vs. Naive RV (Table 3B; $\text{IV}^* = 4.0\times 10^{-4}$, $\omega = 3.0$ bps, $R = 120$):** As sampling frequency increases from $n = 390$ to $n = 4{,}680$, naive RV diverges upward (`Bias: +0.72 -> +2.80 -> +8.43`, `RMSE: 0.79 -> 2.81 -> 8.43`). Parzen RK with optimal plug-in $H^*$ (`9.72 -> 14.35 -> 21.82`) stays near-unbiased (`-0.067 -> -0.002 -> +0.122`) and cuts RMSE from `0.756` to **`0.321`** — **26.3× lower RMSE** than naive RV at $n = 4{,}680$.

- **2-Venue VECM Price Discovery (Table 3C; $\rho = 0.40$, $R = 150$):** Analytical Venue 1 truth is $\mathrm{CS}_1^{\mathrm{GG}} = 0.7500$, Hasbrouck $[0.6097, 0.9323]$ (midpoint `0.7710`, width `0.3226`), and $\mathrm{MIS}_1 = 0.7957$. RMSE shrinks cleanly as $T^{-1/2}$ from `0.1053` ($T=250$) to `0.0316` ($T=2{,}500$) for GG (`0.0977 -> 0.0294` for $\mathrm{IS}_{\mathrm{mid}}$; `0.1047 -> 0.0313` for MIS), while mean Hasbrouck width remains anchored at `0.3115–0.3223`.

### 4.2 Worked Policy Pilot & Real Binance BTC Replication (Tables 4–5)

- **Controlled DiD Policy Pilot (Table 4, seed `20261229`):** With a common macro shift ($+10\%$ vol, $+5$ bps spread, $+3\%$ uninformed flow) plus treated shocks ($+35$ bps spread, $-15\%$ volume, PIN $+5.04$ pp true ATT), Welch DiD recovers:
  - CS: **`+29.95 bps`** (`SE = 3.58`, `t = 8.36`, `p < 0.001`),
  - AR 2-Day: **`+25.95 bps`** (`SE = 3.43`, `t = 7.57`, `p < 0.001`),
  - AR Pooled: **`+46.48 bps`** (`SE = 7.30`, `t = 6.37`, `p < 0.001`),
  - Roll: **`+68.32 bps`** (`SE = 26.34`, `t = 2.59`, `p = 0.014` — illustrating Roll's ~7× larger SE!),
  - Amihud: **`+2.47 bps/$M`** (`SE = 0.44`, `t = 5.61`, `p < 0.001`),
  - PIN MLE: **`+5.12 pp`** (`SE = 0.47`, `t = 10.93`, `p < 0.001`, vs. true `+5.04 pp`).
  Panel B shows 3-venue fee-cap leadership migrating from `InvertedFee` (`IS_mid = 0.622`, `GG = 0.646`, `MIS = 0.619`) to `PrimaryLit` (`IS_mid = 0.831`, `GG = 0.873`, `MIS = 0.855`). Panel C separates the calm day (`Jump% = -0.4%`, `Z_ratio = -0.19`, `p = 0.577`, Normal VPIN `0.144`) from the shock + 90 bps jump day (`Jump% = 11.5%`, `Z_ratio = 5.81`, `p < 0.001`, Normal VPIN `0.186`).

- **Real Binance Spot BTC 1-Minute Replication (Table 5, 2025-12):**
  - Across 5,000 synchronous 1-minute bars (`BIC` lag $K=6$), `venue_btcfdusd` leads (`IS_mid = 0.5388`, `MIS = 0.6756`) ahead of `venue_btcusdc` (`0.4328`, `0.1715`) and `venue_btcusdt` (`0.4177`, `0.1529`). Notably, empirical opposite-sign adjustment speeds produce **unclamped GG shares outside $[0, 1]$** (`-0.6891, -1.0768, 2.7659`, sum = `1.0000`), illustrating why empirical papers should never interpret GG in isolation.
  - Across 10,000 `BTCUSDT` 1-minute bars, `RV = 16.1620`, `Parzen RK = 18.6797 (H* = 15.32)`, `BV = 14.9069`, `BV_stag = 14.4299`, jump share = **`7.77%`**, `Z_ratio = 4.483 (p < 0.0001)`. Mean VPIN compares Normal BVC (`0.1938`), Student-$t_{0.25}$ BVC (`0.0894`), and exact exchange `taker_buy_volume` (`0.1564`) on 200 equal-volume buckets ($n=50$).

---

## 5. Migrating Existing Stata, R, and Python Code to `microstruct-rs`

Build the CLI binary once (`cargo build --release` → `target/release/microstruct`). All three wrappers auto-discover the binary with zero extra crates, zero PyO3/extendr, and zero SSC packages.

### 5.1 Stata (`wrappers/stata/microstruct.ado`)

```stata
* Before: manual Mata/SSC loops (pin, roll, cs, vecm, rk)
* After: drop-in zero-SSC wrapper posting e() and mirroring r()
adopath ++ "wrappers/stata"

* 1. PIN MLE (overflow-safe Lin-Ke + 125-start Yan-Zhang)
microstruct pin buys sells, threads(4)
display e(pin) " (SE = " r(se_pin) ")"

* 2. Panel Liquidity (Roll, CS, AR 2-day/pooled, Amihud)
microstruct liquidity open high low close volume, panel(asset) date(date) ///
    overnight(additive) saving(spreads.csv) replace

* 3. Multi-Venue VECM Price Discovery (Hasbrouck IS, GG, MIS)
microstruct discovery lp_nyse lp_nasdaq lp_bats, bic(5)
matrix list e(shares)

* 4. Parzen Realized Kernel, BV & BNS Jump Tests
microstruct volatility close, kernel(parzen)
display "RK = " e(rk) " | Z_ratio = " r(z_ratio) " (p = " r(p_ratio) ")"

* 5. VPIN (Normal or Student-t BVC; optional exact takerbuy)
microstruct vpin open high low close volume, bucketvol(1000) window(50) df(0.25)
```

### 5.2 R (`wrappers/r/microstruct.R`)

```r
# Before: slow pure-R optim() / roll / highfrequency loops
# After: data.table::fwrite + compiled Rust binary
source("wrappers/r/microstruct.R")

pin <- microstruct_pin(buys = df$buys, sells = df$sells, threads = 4L)
liq <- microstruct_liquidity(daily_dt, panel = TRUE, overnight = "additive")
pd  <- microstruct_discovery(venues_dt, bic = 5L)   # pd$shares is a tidy data.frame
vol <- microstruct_volatility(hf_dt, kernel = "parzen")
vp  <- microstruct_vpin(hf_dt, bucket_volume = 1000, window = 50L, df = 0.25)
```

### 5.3 Python (`wrappers/python/microstruct_py.py`)

```python
# Before: scipy.optimize.minimize(L-BFGS-B) + pandas groupby loops
# After: NumPy-returning wrapper (127.73x compute speedup on 100-asset PIN MLE)
import sys
sys.path.insert(0, "wrappers/python")
import microstruct_py as ms

pin = ms.estimate_pin("benchmarks/data/scale_pin.csv", panel=True, threads=4)
liq = ms.estimate_liquidity("benchmarks/data/parity.csv", panel=True, overnight="additive")
pd  = ms.estimate_discovery("benchmarks/data/parity_discovery.csv", bic=5)
vol = ms.estimate_volatility("benchmarks/data/parity_hf.csv", kernel="parzen")
vp  = ms.estimate_vpin("benchmarks/data/parity_hf.csv", bucket_volume=1000.0, window=50, df=0.25)
```

### 5.4 Direct CLI & Zero-Dependency Rust Embedding

```bash
./target/release/microstruct pin        --input counts.csv    --threads 0
./target/release/microstruct liquidity  --input daily.csv     --panel --overnight additive
./target/release/microstruct discovery  --input venues.csv    --bic 5
./target/release/microstruct volatility --input intraday.csv  --kernel parzen
./target/release/microstruct vpin       --input ohlcv.csv     --bucket-volume 1000 --window 50 --df 0.25
```

For maximum throughput on large panels without CSV serialization overhead, add `microstruct-core = { path = "crates/microstruct-core" }` to your `Cargo.toml` and call `estimate_pin_panel`, `estimate_panel_liquidity`, `estimate_price_discovery`, `estimate_realized_kernel_from_log_prices`, `estimate_bipower_variation`, and `estimate_vpin` directly in memory (see [`examples/phd_replication.rs`](../examples/phd_replication.rs) for complete idiomatic usage).

---

## 6. Cross-Language Conventions & Parity Checklist

When reconciling replication outputs against legacy Stata, R, or Python scripts, verify these exact conventions (all parity-tested to `<= 1e-8` via `benchmarks/compare_parity.py`):

1. **Variance & covariance divisors:** Sample standard deviation $\hat{\sigma}_{\Delta P}$ (VPIN) and Roll lag-1 pair covariance (`RollCovMode::SamplePair`) use unbiased divisor $N - 1$. VECM innovation covariance $\hat{\Omega}$ defaults to finite-sample `T_eff - P` (switchable via `--mle-dof` / `mle_dof = TRUE` / `DofCorrection::Mle`).
2. **Return definitions:** Roll defaults to log returns $\ln(P_t/P_{t-1})$; Amihud defaults to simple returns $(C_t - C_{t-1})/C_{t-1}$ with `scale = 1e6` (multiply by `1e4` for `bps/$M` as in Table 4).
3. **Corwin–Schultz overnight handling:** Default is `AdditiveTwoDay` (matching Corwin & Schultz 2012 SAS code). Single-day ranges inside $\beta_t$ remain unadjusted.
4. **BNHLS (2009) optimal bandwidth constant:** Exact $(80640/151)^{1/5} \approx 3.51168077$ (not rounded `3.5134`).
5. **PIN log-likelihood reporting:** Both `log_likelihood` (including $-\sum_t [\ln\Gamma(B_t+1)+\ln\Gamma(S_t+1)]$) and `kernel_log_likelihood` (dropping factorial constants) are emitted; compare like-for-like against legacy scripts that omit factorial constants.
6. **Multi-core determinism:** `std::thread::scope` executes over disjoint slices, yielding bit-for-bit identical results (`0.0` max diff) across thread counts.
7. **Local verification command:** Run `bash scripts/verify.sh` after any custom modifications (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --release`, zero `.github/workflows/` files).
