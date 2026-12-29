# Mathematical Specification — `microstruct-rs`

This document provides the complete mathematical specification for every estimator, numerical solver, degrees-of-freedom correction, edge case, and complexity bound implemented in `microstruct-core` (pure base Rust, IEEE-754 `f64`, zero external dependencies).

---

## 0. Numerical Foundations & Special Functions

All computations operate in strict IEEE-754 double precision (`f64`, machine epsilon $\epsilon_{\text{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$). Because `microstruct-core` uses only Rust `std`, all transcendental special functions and linear algebra primitives are implemented natively to full `f64` accuracy (parity tolerance target $\le 10^{-8}$, internal primitive accuracy $\le 10^{-14}$).

### 0.1 Log-Sum-Exp Primitive

For a nonempty finite vector $a = (a_1, \dots, a_m) \in (\mathbb{R} \cup \{-\infty\})^m$:

$$
\operatorname{LSE}(a) = \begin{cases}
-\infty & \text{if } M = \max_k a_k = -\infty, \\
M + \ln\!\left(\sum_{k=1}^{m} \exp(a_k - M)\right) & \text{otherwise.}
\end{cases}
$$

When $m = 2$ with $a_1 \ge a_2 > -\infty$, $\operatorname{LSE}(a_1, a_2) = a_1 + \operatorname{ln1p}(\exp(a_2 - a_1))$ preserves precision when $a_2 \ll a_1$.

### 0.2 Compensated Summation & Welford Moments

- **Neumaier-Kahan compensated summation** is used for long inner products, realized autocovariances over $n \ge 10^5$ bars, and panel aggregations to avoid $O(n \epsilon_{\text{mach}})$ catastrophic drift.
- **Welford online mean/variance** computes sample variance with exact divisor $N - 1$ (unbiased) or $N$ (MLE) without catastrophic cancellation from $\sum x_i^2 - N\bar{x}^2$.

### 0.3 Special Functions (`special.rs`)

1. **Log-Gamma $\ln \Gamma(x)$ ($x > 0$):** Lanczos rational approximation ($g = 7$, 9 double-precision Godfrey coefficients) with reflection formula for $x < 0.5$:
   $$
   \ln \Gamma(z) = \left(z - \frac{1}{2}\right)\ln\!\left(z + g - \frac{1}{2}\right) - \left(z + g - \frac{1}{2}\right) + \frac{1}{2}\ln(2\pi) + \ln\!\left(c_0 + \sum_{k=1}^{8}\frac{c_k}{z + k - 1}\right).
   $$
   Relative error $< 10^{-15}$ for all $x > 0$. Used for exact Poisson factorial constants $\ln(k!) = \ln \Gamma(k + 1)$ and Beta/Student-$t$ normalizing constants.
2. **Error Function $\operatorname{erf}(x)$, $\operatorname{erfc}(x)$, and Standard Normal CDF $\Phi(z)$:**
   Cody's (1969) piecewise rational Chebyshev approximation over $|x| \le 0.46875$, $0.46875 < |x| \le 4.0$, and $|x| > 4.0$, achieving $\le 2\text{ ulp}$ across all finite `f64`:
   $$
   \Phi(z) = \frac{1}{2}\operatorname{erfc}\!\left(-\frac{z}{\sqrt{2}}\right).
   $$
   Evaluating via $\operatorname{erfc}(-z/\sqrt{2})/2$ prevents underflow-to-zero loss of precision in the left tail ($z < -6$).
3. **Regularized Incomplete Beta $I_x(a, b)$ and Student-$t$ CDF $F_\nu(t)$:**
   Evaluated via Lentz's modified continued fraction after applying the symmetry transformation $I_x(a, b) = 1 - I_{1-x}(b, a)$ whenever $x > (a + 1)/(a + b + 2)$:
   $$
   F_\nu(t) = \begin{cases}
   \frac{1}{2} + \operatorname{sgn}(t)\, \frac{1}{2}\, I_{\frac{r^2}{1 + r^2}}\!\left(\frac{1}{2},\, \frac{\nu}{2}\right) & r^2 \le \frac{1.5}{\nu/2 + 1}, \\
   1 - \frac{1}{2}\, I_{\frac{1}{1 + r^2}}\!\left(\frac{\nu}{2},\, \frac{1}{2}\right) & t > 0,\; r^2 > \frac{1.5}{\nu/2 + 1}, \\
   \frac{1}{2}\, I_{\frac{1}{1 + r^2}}\!\left(\frac{\nu}{2},\, \frac{1}{2}\right) & t < 0,\; r^2 > \frac{1.5}{\nu/2 + 1},
   \end{cases}
   $$
   where $r = |t| / \sqrt{\nu}$. Working directly in $y = r^2 / (1 + r^2)$ for small/moderate $|t|$ avoids $1 - x$ catastrophic cancellation down to $|t| \sim 10^{-300}$, and working in $x = (1/r^2)/(1 + 1/r^2)$ for large $|t|$ prevents overflow. Valid for all real degrees of freedom $\nu > 0$ (including fractional $\nu = 0.25$ used in Easley, López de Prado, and O'Hara 2012).

### 0.4 Dense Linear Algebra (`linalg.rs`)

- **Householder QR decomposition** $A = QR$ ($A \in \mathbb{R}^{m \times p}$, $m \ge p$): solves ordinary least squares $\min_B \|XB - Y\|_F$ without forming $X^\top X$, halving the condition number from $\kappa(X)^2$ to $\kappa(X)$.
- **LU decomposition with partial pivoting** $PA = LU$ ($A \in \mathbb{R}^{n \times n}$): linear solves, matrix inversion, and log-determinants.
- **Cholesky decomposition** $\Omega = F F^\top$ ($\Omega \in \mathbb{R}^{n \times n}$ symmetric positive definite): $F$ lower triangular with $F_{ii} > 0$; detects non-SPD matrices cleanly without panicking.
- **Cyclic Jacobi symmetric eigendecomposition** $A = V \Lambda V^\top$ ($A \in \mathbb{R}^{n \times n}$ symmetric): converges quadratically to off-diagonal norm $< 10^{-14} \|A\|_F$; provides matrix square roots, SVD/null-space vectors (via $A^\top A$ or Golub-Reinsch QR), and Lien-Shrestha (2009) Modified Information Shares.

---

## 1. Probability of Informed Trading (PIN) via Maximum Likelihood

**Primary Citations:**
- Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, Information, and Infrequently Traded Stocks. *The Journal of Finance*, 51(4), 1405–1436.
- Easley, D., Hvidkjaer, S., & O'Hara, M. (2002). Is Information Risk a Determinant of Asset Returns? *The Journal of Finance*, 57(5), 2185–2221.
- Lin, H. W. W., & Ke, W. C. (2011). A Computing Bias in Estimating the Probability of Informed Trading. *Journal of Financial Markets*, 14(4), 625–640.
- Yan, Y., & Zhang, S. (2012). An Improved Estimation Method and Empirical Properties of the Probability of Informed Trading. *Journal of Banking & Finance*, 36(2), 454–467.

### 1.1 Structural Model

Across trading days $t = 1, \dots, T$, let $(B_t, S_t) \in \mathbb{R}_{\ge 0}^2$ denote the observed daily counts of buyer-initiated and seller-initiated trades. On each day $t$, nature independently draws a latent state $z_t \in \{0, 1, 2\}$:

| State $z_t$ | Event | Prior Weight $w_k$ | Buy Arrival Rate | Sell Arrival Rate |
|---|---|---|---|---|
| $0$ | No information event | $1 - \alpha$ | $\varepsilon_b$ | $\varepsilon_s$ |
| $1$ | Bad-news event | $\alpha \delta$ | $\varepsilon_b$ | $\mu + \varepsilon_s$ |
| $2$ | Good-news event | $\alpha (1 - \delta)$ | $\mu + \varepsilon_b$ | $\varepsilon_s$ |

Conditional on $z_t$, buy and sell counts are independent Poisson random variables. The 5-parameter EHO/Yan-Zhang parameter vector is:

$$
\theta = (\alpha, \delta, \mu, \varepsilon_b, \varepsilon_s)^\top \in [0, 1] \times [0, 1] \times [0, \infty) \times (0, \infty)^2.
$$

The original 4-parameter EKOP (1996) specification restricts $\varepsilon_b = \varepsilon_s = \varepsilon$ (supported via `PinModelVariant::SymmetricUninformed`; the 5-parameter asymmetric model `PinModelVariant::AsymmetricUninformed` is the default).

The implied Probability of Informed Trading is:

$$
\text{PIN}(\theta) = \frac{\alpha \mu}{\alpha \mu + \varepsilon_b + \varepsilon_s} \in [0, 1].
$$

### 1.2 Overflow-Safe Log-Likelihood Factorization (Lin & Ke 2011 + Log-Sum-Exp)

Naive evaluation of $\varepsilon_b^{B_t}/B_t!$ overflows IEEE-754 `f64` whenever $B_t > 170$ or $\varepsilon_b^{B_t} > 1.8 \times 10^{308}$, while Easley-Hvidkjaer-O'Hara's (2010) midpoint factorization still suffers floating-point underflow when $|B_t - S_t|$ is large (Lin & Ke 2011).

We implement the exact Lin & Ke (2011) factorization combined with full log-sum-exp stabilization over all three weighted mixture terms. For each day $t$:

$$
\begin{aligned}
\phi_{b} &= \ln\!\left(1 + \frac{\mu}{\varepsilon_b}\right) = \operatorname{ln1p}\!\left(\frac{\mu}{\varepsilon_b}\right), &
\phi_{s} &= \ln\!\left(1 + \frac{\mu}{\varepsilon_s}\right) = \operatorname{ln1p}\!\left(\frac{\mu}{\varepsilon_s}\right), \\
e_{t,1} &= -\mu - B_t \phi_b, &
e_{t,2} &= -\mu - S_t \phi_s, &
e_{t,3} &= -B_t \phi_b - S_t \phi_s.
\end{aligned}
$$

Define the log-weighted state exponents (with $\ln 0 = -\infty$):

$$
a_{t,0} = \ln(1 - \alpha) + e_{t,3}, \qquad
a_{t,1} = \ln \alpha + \ln \delta + e_{t,1}, \qquad
a_{t,2} = \ln \alpha + \ln(1 - \delta) + e_{t,2}.
$$

Let $m_t = \max(a_{t,0}, a_{t,1}, a_{t,2})$. Then the exact daily log-likelihood is:

$$
\ln L_t(\theta) = -\varepsilon_b - \varepsilon_s + B_t \ln(\mu + \varepsilon_b) + S_t \ln(\mu + \varepsilon_s) - \ln\Gamma(B_t + 1) - \ln\Gamma(S_t + 1) + m_t + \ln\!\left(\sum_{k=0}^{2}\exp(a_{t,k} - m_t)\right).
$$

The sample log-likelihood is $\ell(\theta) = \sum_{t=1}^{T} \ln L_t(\theta)$. Both the full log-likelihood (including $-\sum_t [\ln\Gamma(B_t+1) + \ln\Gamma(S_t+1)]$) and the kernel log-likelihood (dropping the data-only factorial constant) are reported. When $\mu = 0$, $\phi_b = \phi_s = 0$ and the expression reduces smoothly to the independent Poisson log-likelihood without division by zero.

### 1.3 Unconstrained Reparameterization, Exact Gradient, and Observed Hessian

Let posterior state responsibilities for day $t$ be:

$$
\gamma_{t,k} = \frac{\exp(a_{t,k} - m_t)}{\sum_{j=0}^{2} \exp(a_{t,j} - m_t)}, \qquad k \in \{0, 1, 2\}, \qquad \sum_{k=0}^{2}\gamma_{t,k} = 1.
$$

#### Analytical Gradient in Structural Coordinates $\theta$

By Fisher's identity $\nabla_\theta \ln L_t(\theta) = \sum_{k=0}^{2} \gamma_{t,k} \nabla_\theta q_{t,k}(\theta)$, where $q_{t,k}(\theta) = \ln P(B_t, S_t, z_t = k \mid \theta)$:

$$
\begin{aligned}
\frac{\partial \ell}{\partial \alpha} &= \sum_{t=1}^{T}\!\left(\frac{\gamma_{t,1} + \gamma_{t,2}}{\alpha} - \frac{\gamma_{t,0}}{1 - \alpha}\right), \\
\frac{\partial \ell}{\partial \delta} &= \sum_{t=1}^{T}\!\left(\frac{\gamma_{t,1}}{\delta} - \frac{\gamma_{t,2}}{1 - \delta}\right), \\
\frac{\partial \ell}{\partial \mu} &= \sum_{t=1}^{T}\!\left[\gamma_{t,1}\!\left(\frac{S_t}{\mu + \varepsilon_s} - 1\right) + \gamma_{t,2}\!\left(\frac{B_t}{\mu + \varepsilon_b} - 1\right)\right], \\
\frac{\partial \ell}{\partial \varepsilon_b} &= \sum_{t=1}^{T}\!\left[(\gamma_{t,0} + \gamma_{t,1})\!\left(\frac{B_t}{\varepsilon_b} - 1\right) + \gamma_{t,2}\!\left(\frac{B_t}{\mu + \varepsilon_b} - 1\right)\right], \\
\frac{\partial \ell}{\partial \varepsilon_s} &= \sum_{t=1}^{T}\!\left[(\gamma_{t,0} + \gamma_{t,2})\!\left(\frac{S_t}{\varepsilon_s} - 1\right) + \gamma_{t,1}\!\left(\frac{S_t}{\mu + \varepsilon_s} - 1\right)\right].
\end{aligned}
$$

#### Singularity-Free Unconstrained Optimization Coordinates $u \in \mathbb{R}^5$

For unconstrained BFGS optimization we map $u \mapsto \theta$ via:

$$
\alpha = \sigma(u_1) = \frac{1}{1 + e^{-u_1}}, \quad
\delta = \sigma(u_2) = \frac{1}{1 + e^{-u_2}}, \quad
\mu = e^{u_3}, \quad
\varepsilon_b = e^{u_4}, \quad
\varepsilon_s = e^{u_5}.
$$

Applying the chain rule eliminates all $1/\alpha$, $1/(1-\alpha)$, $1/\delta$, $1/(1-\delta)$, $1/\varepsilon_b$, and $1/\varepsilon_s$ singularities:

$$
\begin{aligned}
\frac{\partial \ell}{\partial u_1} &= \sum_{t=1}^{T} (\gamma_{t,1} + \gamma_{t,2} - \alpha), \\
\frac{\partial \ell}{\partial u_2} &= \sum_{t=1}^{T} \left[(1 - \delta)\gamma_{t,1} - \delta \gamma_{t,2}\right], \\
\frac{\partial \ell}{\partial u_3} &= \sum_{t=1}^{T} \left[\gamma_{t,1}\!\left(\frac{\mu}{\mu + \varepsilon_s} S_t - \mu\right) + \gamma_{t,2}\!\left(\frac{\mu}{\mu + \varepsilon_b} B_t - \mu\right)\right], \\
\frac{\partial \ell}{\partial u_4} &= \sum_{t=1}^{T} \left[(\gamma_{t,0} + \gamma_{t,1})(B_t - \varepsilon_b) + \gamma_{t,2}\!\left(\frac{\varepsilon_b}{\mu + \varepsilon_b} B_t - \varepsilon_b\right)\right], \\
\frac{\partial \ell}{\partial u_5} &= \sum_{t=1}^{T} \left[(\gamma_{t,0} + \gamma_{t,2})(S_t - \varepsilon_s) + \gamma_{t,1}\!\left(\frac{\varepsilon_s}{\mu + \varepsilon_s} S_t - \varepsilon_s\right)\right].
\end{aligned}
$$

For the 4-parameter symmetric model ($\varepsilon_b = \varepsilon_s = \varepsilon = e^{u_4}$), $\partial \ell / \partial u_4$ is the sum of the two uninformed components above.

#### Exact Observed Hessian via Louis's Identity & Delta-Method Standard Error

For interior optima ($\hat{\alpha}, \hat{\delta} \in (0, 1)$, $\hat{\mu}, \hat{\varepsilon}_b, \hat{\varepsilon}_s > 0$), Louis's (1982) missing-information identity gives the exact observed Hessian $H(\theta) = \nabla^2_\theta \ell(\theta) \in \mathbb{R}^{5 \times 5}$:

$$
\nabla^2_\theta \ln L_t(\theta) = \sum_{k=0}^{2}\gamma_{t,k} \nabla^2_\theta q_{t,k}(\theta) + \sum_{k=0}^{2}\gamma_{t,k} g_{t,k} g_{t,k}^\top - \bar{g}_t \bar{g}_t^\top,
$$

where $g_{t,k} = \nabla_\theta q_{t,k}(\theta)$, $\bar{g}_t = \sum_{k=0}^{2}\gamma_{t,k} g_{t,k}$, and the only nonzero entries of $\nabla^2_\theta q_{t,k}$ are:

$$
\begin{aligned}
\frac{\partial^2 q_{t,0}}{\partial \alpha^2} &= -\frac{1}{(1-\alpha)^2}, &
\frac{\partial^2 q_{t,1}}{\partial \alpha^2} &= \frac{\partial^2 q_{t,2}}{\partial \alpha^2} = -\frac{1}{\alpha^2}, \\
\frac{\partial^2 q_{t,1}}{\partial \delta^2} &= -\frac{1}{\delta^2}, &
\frac{\partial^2 q_{t,2}}{\partial \delta^2} &= -\frac{1}{(1-\delta)^2}, \\
\frac{\partial^2 q_{t,0}}{\partial \varepsilon_b^2} &= \frac{\partial^2 q_{t,1}}{\partial \varepsilon_b^2} = -\frac{B_t}{\varepsilon_b^2}, &
\frac{\partial^2 q_{t,0}}{\partial \varepsilon_s^2} &= \frac{\partial^2 q_{t,2}}{\partial \varepsilon_s^2} = -\frac{S_t}{\varepsilon_s^2}, \\
\frac{\partial^2 q_{t,1}}{\partial \mu^2} &= \frac{\partial^2 q_{t,1}}{\partial \varepsilon_s^2} = \frac{\partial^2 q_{t,1}}{\partial \mu \partial \varepsilon_s} = -\frac{S_t}{(\mu + \varepsilon_s)^2}, &
\frac{\partial^2 q_{t,2}}{\partial \mu^2} &= \frac{\partial^2 q_{t,2}}{\partial \varepsilon_b^2} = \frac{\partial^2 q_{t,2}}{\partial \mu \partial \varepsilon_b} = -\frac{B_t}{(\mu + \varepsilon_b)^2}.
\end{aligned}
$$

The observed information matrix is $\mathcal{I}(\hat{\theta}) = -H(\hat{\theta})$, yielding asymptotic covariance $\widehat{\Sigma}_\theta = \mathcal{I}(\hat{\theta})^{-1}$ (when positive definite). Letting $D = \hat{\alpha}\hat{\mu} + \hat{\varepsilon}_b + \hat{\varepsilon}_s$, the delta-method gradient and standard error of $\widehat{\text{PIN}}$ are:

$$
\nabla_\theta \text{PIN} = \frac{1}{D^2} \begin{pmatrix} \hat{\mu}(\hat{\varepsilon}_b + \hat{\varepsilon}_s) \\ 0 \\ \hat{\alpha}(\hat{\varepsilon}_b + \hat{\varepsilon}_s) \\ -\hat{\alpha}\hat{\mu} \\ -\hat{\alpha}\hat{\mu} \end{pmatrix}, \qquad
\operatorname{SE}(\widehat{\text{PIN}}) = \sqrt{(\nabla_\theta \text{PIN})^\top \widehat{\Sigma}_\theta (\nabla_\theta \text{PIN})}.
$$

### 1.4 Yan & Zhang (2012) 125-Point Multi-Start Grid & Optimization Protocol

Let $\bar{B} = \frac{1}{T}\sum_{t=1}^{T} B_t$ and $\bar{S} = \frac{1}{T}\sum_{t=1}^{T} S_t$. Following Yan & Zhang (2012, Section 2.2), we form the $5 \times 5 \times 5 = 125$ grid over:

$$
(\alpha_0, \delta_0, \gamma_0) \in \{0.1, 0.3, 0.5, 0.7, 0.9\}^3,
$$

and solve the unconditional first-moment equations $\mathbb{E}[B_t] = \varepsilon_b + \alpha(1-\delta)\mu$ and $\mathbb{E}[S_t] = \varepsilon_s + \alpha\delta\mu$:

$$
\varepsilon_{b,0} = \gamma_0 \bar{B}, \qquad
\mu_0 = \frac{\bar{B} - \varepsilon_{b,0}}{\alpha_0 (1 - \delta_0)}, \qquad
\varepsilon_{s,0} = \bar{S} - \alpha_0 \delta_0 \mu_0.
$$

**Feasibility filter:** Discard any starting tuple with $\varepsilon_{s,0} \le 0$ or $\mu_0 > \max_t \max(B_t, S_t)$ (when this filter eliminates all points in an extreme one-sided sample, retain points with $\varepsilon_{s,0} > 0$ clamped to a small positive floor and add moment-matched fallback starts). Each feasible starting point is optimized independently via BFGS with Armijo sufficient-decrease backtracking line search (with steepest-descent fallback and positive-curvature safeguard $s^\top y > 10^{-14}\|s\|\|y\|$) in unconstrained $u$-space using the Poisson-deviance (Stirling-centered) objective (parallelized across CPU cores via `std::thread::scope`). We select the global maximizer $\hat{\theta} = \arg\max_j \ell(\hat{\theta}^{(j)})$ across all starts, apply damped exact analytical Newton polish in $u$-space on interior winners ($\|\nabla_u \ell\|_\infty \le 10^{-11}$), reconstruct the full log-likelihood using the cancellation-free per-day Stirling residual $(k\ln k - k) - \ln\Gamma(k + 1)$, and flag boundary solutions ($\hat{\alpha} \in \{0, 1\}$, $\hat{\delta} \in \{0, 1\}$, or $\hat{\mu} \approx 0$ within tolerance $10^{-6}$).

**Edge cases & complexity:**
- Requires $T \ge 2$, finite $B_t, S_t \ge 0$, and $\sum_t (B_t + S_t) > 0$.
- Boundary solutions ($\hat{\alpha} \approx 0$ or $\hat{\delta} \in \{0, 1\}$) yield a singular 5D observed Hessian; `se_pin` is returned as `None` with `at_boundary = true` rather than fabricating invalid standard errors.
- Complexity: $O(G \cdot I \cdot T)$ serial, $O(G \cdot I \cdot T / P)$ across $P$ threads, where $G \le 125$ feasible starts and $I \approx 20\text{--}80$ BFGS iterations.

---

## 2. Volume-Synchronized Probability of Informed Trading (VPIN)

**Primary Citation:**
- Easley, D., López de Prado, M. M., & O'Hara, M. (2012). Flow Toxicity and Liquidity in a High-Frequency World. *The Review of Financial Studies*, 25(5), 1457–1493.

### 2.1 Bulk Volume Classification (BVC)

Given time-ordered intraday bars $i = 1, \dots, M$ with prices $P_i > 0$ and volumes $V_i \ge 0$, define the bar-level price change $\Delta P_i = P_i - P_{i-1}$ for $i = 2, \dots, M$ (with optional intraday mode $\Delta P_i = C_i - O_i$ for $i = 1, \dots, M$). Estimate the price-change scale $\hat{\sigma}_{\Delta P}$ with exact sample degrees of freedom $N - 1$:

$$
\hat{\sigma}_{\Delta P} = \sqrt{\frac{1}{N - 1}\sum_{i=1}^{N}(\Delta P_i - \overline{\Delta P})^2}.
$$

Each bar's volume is partitioned into estimated buyer-initiated volume $V_i^B$ and seller-initiated volume $V_i^S$:

$$
V_i^B = V_i \cdot Z\!\left(\frac{\Delta P_i}{\hat{\sigma}_{\Delta P}}\right), \qquad
V_i^S = V_i \cdot \left[1 - Z\!\left(\frac{\Delta P_i}{\hat{\sigma}_{\Delta P}}\right)\right],
$$

where $Z(\cdot)$ is either:
1. **Standard Normal CDF** $Z(z) = \Phi(z)$ (ELO 2012 baseline), or
2. **Student-$t$ CDF** $Z(z) = F_\nu(z)$ with degrees of freedom $\nu > 0$ (ELO 2012 Section 3.2, e.g. $\nu = 0.25$ or $\nu = 5$).

When trade-aggressor volumes $(V_i^B, V_i^S)$ are directly observed (e.g., exchange taker-buy volume), `BvcMode::ExactSignedVolume` bypasses BVC and feeds exact $(V_i^B, V_i^S)$ into volume bucketing.

### 2.2 Volume-Clock Bucketing & Rolling VPIN

Fix volume bucket size $V > 0$ (canonical ELO 2012 choice: $V = \text{ADV} / n$, typically $n = 50$ buckets per trading day) and rolling window length $n \ge 1$ buckets.

**Proportional bar-splitting rule (`BvcMode::TimeBar`, ELO 2012 Eq. 2):**
Stream bars $i = 1, \dots, M$ sequentially into active bucket $\tau$ with remaining capacity $r = V - v_{\text{curr}}$:
- If $V_i \le r$, add $(V_i^B, V_i^S)$ to bucket $\tau$.
- If $V_i > r$, assign fraction $\lambda = r / V_i$ of bar $i$ to complete bucket $\tau$, emit bucket $\tau$ with exact total volume $V_\tau^B + V_\tau^S = V$, and carry the residual $(1 - \lambda) V_i$ into bucket $\tau + 1$ (looping until the bar's volume is exhausted, so a single large bar may complete multiple buckets).
- Any incomplete trailing bucket with volume $< V$ is excluded from the completed bucket sequence $\tau = 1, \dots, K$.

In optional `BvcMode::VolumeBucket` mode, bars are first grouped into volume buckets of size $V$ (recording each bucket's closing price $P_\tau$), and BVC is applied once per bucket using $\Delta P_\tau = P_\tau - P_{\tau-1}$ and $\hat{\sigma}_{\Delta P_\tau}$.

For each complete bucket $\tau \in \{1, \dots, K\}$, the order imbalance is:

$$
\text{OI}_\tau = |V_\tau^B - V_\tau^S| = |2 V_\tau^B - V| \in [0, V].
$$

For $\tau = n, n + 1, \dots, K$, the rolling VPIN estimator is:

$$
\text{VPIN}_\tau = \frac{1}{n V} \sum_{j = \tau - n + 1}^{\tau} |V_j^B - V_j^S| \in [0, 1].
$$

We also compute the full-sample empirical CDF $\widehat{F}(\text{VPIN}_\tau) = \frac{1}{K - n + 1} \sum_{s=n}^{K} \mathbf{1}\{\text{VPIN}_s \le \text{VPIN}_\tau\}$ and expanding-window real-time CDF $\widehat{F}_{\le \tau}(\text{VPIN}_\tau)$ for toxicity monitoring.

**Edge cases & complexity:**
- If $\hat{\sigma}_{\Delta P} = 0$ (constant prices across all bars), return `MicrostructError::DegenerateData`.
- If total volume $\sum_i V_i < n V$, fewer than $n$ buckets complete; return `MicrostructError::InsufficientObservations`.
- Rolling sum is refreshed with compensated summation to prevent floating-point drift over $200{,}000+$ bars.
- Complexity: $O(M + K \log K)$ time (where $K = \lfloor (\sum_i V_i)/V \rfloor$, $\log K$ only for sorted empirical CDF), $O(K)$ memory.

---

## 3. Liquidity & Effective Bid-Ask Spread Estimators

**Primary Citations:**
- Roll, R. (1984). A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market. *The Journal of Finance*, 39(4), 1127–1139.
- Amihud, Y. (2002). Illiquidity and Stock Returns: Cross-Section and Time-Series Effects. *Journal of Financial Markets*, 5(1), 31–56.
- Corwin, S. A., & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *The Journal of Finance*, 67(2), 719–760.
- Abdi, F., & Ranaldo, A. (2017). A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low Prices. *The Review of Financial Studies*, 30(12), 4437–4480.

### 3.1 Roll (1984) Effective Spread

Given closing prices $P_0, P_1, \dots, P_T > 0$, form returns $r_t = \ln(P_t / P_{t-1})$ for $t = 1, \dots, T$ (also supporting simple returns $(P_t - P_{t-1})/P_{t-1}$ and dollar price changes $P_t - P_{t-1}$).

Under the Roll model $p_t = m_t + \frac{s}{2} q_t$ with random-walk efficient log-price $m_t$ and independent symmetric trade signs $q_t \in \{-1, +1\}$, $\operatorname{Cov}(r_t, r_{t-1}) = -s^2 / 4$. Let $n = T - 1$ be the number of adjacent pairs $(r_t, r_{t-1})$ for $t = 2, \dots, T$.

- **Unbiased pair sample covariance (default, `RollCovMode::SamplePair`):**
  $$
  \bar{r}_1 = \frac{1}{n}\sum_{t=2}^{T} r_t, \qquad \bar{r}_0 = \frac{1}{n}\sum_{t=2}^{T} r_{t-1}, \qquad
  \hat{\gamma}_1 = \frac{1}{n - 1}\sum_{t=2}^{T}(r_t - \bar{r}_1)(r_{t-1} - \bar{r}_0).
  $$
- **Biased time-series autocovariance (`RollCovMode::BiasedAutocov`):**
  $$
  \bar{r} = \frac{1}{T}\sum_{t=1}^{T} r_t, \qquad
  \hat{\gamma}_1 = \frac{1}{T}\sum_{t=2}^{T}(r_t - \bar{r})(r_{t-1} - \bar{r}).
  $$

The truncated Roll spread and Harris (1990) signed spread are:

$$
\hat{s}_{\text{Roll}} = \begin{cases} 2\sqrt{-\hat{\gamma}_1} & \text{if } \hat{\gamma}_1 < 0, \\ 0 & \text{if } \hat{\gamma}_1 \ge 0, \end{cases}
\qquad
\hat{s}_{\text{Harris}} = 2 \operatorname{sgn}(-\hat{\gamma}_1)\sqrt{|\hat{\gamma}_1|}.
$$

Requires $T \ge 3$ returns (at least 4 closing prices for `SamplePair`, yielding $n \ge 2$ return pairs and divisor $n - 1 \ge 1$; or at least 3 closing prices for `BiasedAutocov`). Complexity: $O(T)$ time, $O(1)$ extra space.

### 3.2 Corwin & Schultz (2012) High-Low Spread

Given daily $(H_t, L_t, C_t)$ for $t = 1, \dots, T$ with $H_t \ge L_t > 0$ and $C_t > 0$:

1. **Overnight return adjustment (CS 2012, Section I.B):**
   For each adjacent pair $(t-1, t)$ ($t = 2, \dots, T$):
   - **`OvernightAdjustment::None`:** $H_t^* = H_t$, $L_t^* = L_t$.
   - **`OvernightAdjustment::AdditiveTwoDay` (CS 2012 SAS default):**
     - If $L_t > C_{t-1}$: $H_t^* = H_t - (L_t - C_{t-1})$, $L_t^* = C_{t-1}$.
     - If $H_t < C_{t-1}$: $H_t^* = C_{t-1}$, $L_t^* = L_t + (C_{t-1} - H_t)$.
     - Otherwise: $H_t^* = H_t$, $L_t^* = L_t$.
     Single-day ranges in $\beta_t$ remain unadjusted $(H_{t-1}, L_{t-1})$ and $(H_t, L_t)$; the 2-day composite range uses $H_{t-1,t} = \max(H_{t-1}, H_t^*)$ and $L_{t-1,t} = \min(L_{t-1}, L_t^*)$.
   - **`OvernightAdjustment::Multiplicative`:** scales $(H_t, L_t)$ by $C_{t-1}/L_t$ (if $L_t > C_{t-1}$) or $C_{t-1}/H_t$ (if $H_t < C_{t-1}$), preserving $\ln(H_t^*/L_t^*) = \ln(H_t/L_t)$.

2. **Two-day range statistics (CS 2012, Eqs. 14–18):**
   $$
   \beta_t = \left[\ln\!\left(\frac{H_{t-1}}{L_{t-1}}\right)\right]^2 + \left[\ln\!\left(\frac{H_t}{L_t}\right)\right]^2, \qquad
   \gamma_t = \left[\ln\!\left(\frac{H_{t-1,t}}{L_{t-1,t}}\right)\right]^2.
   $$
   $$
   \alpha_t = \frac{\sqrt{2\beta_t} - \sqrt{\beta_t}}{3 - 2\sqrt{2}} - \sqrt{\frac{\gamma_t}{3 - 2\sqrt{2}}} \equiv (\sqrt{2} + 1)\left(\sqrt{\beta_t} - \sqrt{\gamma_t}\right).
   $$
   The algebraic identity follows from $3 - 2\sqrt{2} = (\sqrt{2} - 1)^2$ and $(\sqrt{2} - 1)^{-1} = \sqrt{2} + 1$, eliminating division by $3 - 2\sqrt{2} \approx 0.1716$ and avoiding cancellation.

3. **Percentage effective spread and implied high-low volatility:**
   $$
   S_t = \frac{2(e^{\alpha_t} - 1)}{1 + e^{\alpha_t}} \equiv 2\tanh\!\left(\frac{\alpha_t}{2}\right), \qquad
   \tilde{S}_t = \max(0, S_t), \qquad
   \bar{S}_{\text{CS}} = \frac{1}{T - 1}\sum_{t=2}^{T}\tilde{S}_t.
   $$
   $$
   \hat{\sigma}_{HL,t} = \max\!\left(0,\; \frac{(\sqrt{2} + 1)\left(\sqrt{2\gamma_t} - \sqrt{\beta_t}\right)}{\sqrt{8 \ln 2}}\right).
   $$
   Evaluating $S_t$ via $2\tanh(\alpha_t / 2)$ prevents overflow for large $\alpha_t$ and avoids cancellation near $\alpha_t = 0$.

Requires $T \ge 2$ days with $H_t \ge L_t > 0$. Complexity: $O(T)$ time.

### 3.3 Abdi & Ranaldo (2017) Close-High-Low Spread

Let $c_t = \ln C_t$ and daily log mid-range $\eta_t = \frac{1}{2}(\ln H_t + \ln L_t)$ for $t = 1, \dots, T$. Because efficient Brownian increments on $[t-1, t]$ and $[t, t+1]$ (including overnight jumps between $t$ and $t+1$) are independent and zero-mean, $\mathbb{E}[(c_t - \eta_t)(c_t - \eta_{t+1})] = s^2 / 4$ without requiring overnight gap adjustments.

Define the $N = T - 1$ per-pair variance proxies $v_t = 4(c_t - \eta_t)(c_t - \eta_{t+1})$ for $t = 1, \dots, T - 1$:

- **Two-day corrected estimator (Abdi & Ranaldo 2017, Eq. 12 — preferred over short windows):**
  $$
  \hat{s}_{t,\text{AR}} = \sqrt{\max(0, v_t)}, \qquad
  \hat{S}_{\text{AR,2day}} = \frac{1}{T - 1}\sum_{t=1}^{T-1}\hat{s}_{t,\text{AR}}.
  $$
- **Asymptotic pooled estimator (Abdi & Ranaldo 2017, Eq. 11):**
  $$
  \bar{v}_{\text{AR}} = \frac{1}{T - 1}\sum_{t=1}^{T-1} v_t, \qquad
  \hat{S}_{\text{AR,pooled}} = \sqrt{\max(0, \bar{v}_{\text{AR}})}.
  $$

Requires $T \ge 2$ days with $H_t \ge L_t > 0$, $C_t > 0$. Complexity: $O(T)$ time.

### 3.4 Amihud (2002) Illiquidity Ratio

Given returns $r_t$ (simple return $(C_t - C_{t-1})/C_{t-1}$ by default, or log return $\ln(C_t / C_{t-1})$) and dollar trading volumes $\text{DVOL}_t = P_t \cdot V_t \ge 0$ over $t = 1, \dots, T$, let $\mathcal{D} = \{t : \text{DVOL}_t > 0\}$ with $D = |\mathcal{D}| \ge 1$:

$$
\text{ILLIQ}_{\text{raw}} = \frac{1}{D}\sum_{t \in \mathcal{D}} \frac{|r_t|}{\text{DVOL}_t}, \qquad
\text{ILLIQ} = \text{scale} \cdot \text{ILLIQ}_{\text{raw}} \quad (\text{default } \text{scale} = 10^6).
$$

We also report the sample median of $\text{scale} \cdot |r_t|/\text{DVOL}_t$, the count of valid positive-volume days $D$, and the count of skipped zero-volume days. Panel estimation across $N$ assets (e.g., $500 \times 1{,}000$ daily panel) fans out across threads via `std::thread::scope` in $O(NT/P)$ time.

---

## 4. Multi-Market Price Discovery: Hasbrouck (1995) Information Shares & Gonzalo-Granger (1995) Permanent-Transitory VECM

**Primary Citations:**
- Hasbrouck, J. (1995). One Security, Many Markets: Determining the Contributions to Price Discovery. *The Journal of Finance*, 50(4), 1175–1199.
- Gonzalo, J., & Granger, C. (1995). Estimation of Common Long-Memory Components in Cointegrated Systems. *Journal of Business & Economic Statistics*, 13(1), 27–35.
- Baillie, R. T., Booth, G. G., Tse, Y., & Zabotina, T. (2002). Price Discovery and Common Factor Models. *Journal of Financial Markets*, 5(3), 309–321.
- Lien, D., & Shrestha, K. (2009). A New Information Share Measure. *Journal of Futures Markets*, 29(4), 377–395.

### 4.1 Cointegrated VECM Specification

Let $p_t = (p_{1,t}, \dots, p_{N,t})^\top \in \mathbb{R}^N$ ($N \ge 2$, $t = 0, 1, \dots, T-1$) be synchronous log-prices (or prices) for the same asset across $N$ markets. Under the Law of One Price, $p_t$ is $I(1)$ with known cointegrating rank $r = N - 1$ and known cointegrating matrix $\beta \in \mathbb{R}^{N \times (N-1)}$:

$$
\beta = \begin{pmatrix}
1 & 1 & \cdots & 1 \\
-1 & 0 & \cdots & 0 \\
0 & -1 & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & -1
\end{pmatrix}, \qquad
z_{t-1} = \beta^\top p_{t-1} = \begin{pmatrix} p_{1,t-1} - p_{2,t-1} \\ \vdots \\ p_{1,t-1} - p_{N,t-1} \end{pmatrix} \in \mathbb{R}^{N-1}.
$$

The orthogonal complement of $\beta$ is $\beta_\perp = \mathbf{1}_N = (1, \dots, 1)^\top \in \mathbb{R}^{N \times 1}$, satisfying $\beta^\top \beta_\perp = 0$.

The Vector Error Correction Model of lag order $K \ge 0$ (corresponding to a $\text{VAR}(K + 1)$ in levels) is:

$$
\Delta p_t = c + \alpha \beta^\top p_{t-1} + \sum_{k=1}^{K} \Gamma_k \Delta p_{t-k} + \varepsilon_t, \qquad \varepsilon_t \sim (0, \Omega),
$$

for $t = K + 1, \dots, T - 1$, yielding $T_{\text{eff}} = T - K - 1$ effective observations. Dimensions:
- $\alpha \in \mathbb{R}^{N \times (N-1)}$: error-correction (speed-of-adjustment) matrix,
- $\Gamma_k \in \mathbb{R}^{N \times N}$ ($k = 1, \dots, K$): short-run dynamics matrices,
- $c \in \mathbb{R}^N$: optional intercept vector (enabled by default to allow constant venue fee/basis spreads),
- $\Omega \in \mathbb{R}^{N \times N}$: symmetric positive-definite innovation covariance matrix.

### 4.2 Estimation & Exact Lag Selection

Stack regressors $x_t = (z_{t-1}^\top, \Delta p_{t-1}^\top, \dots, \Delta p_{t-K}^\top, [1])^\top \in \mathbb{R}^P$ with $P = (N - 1) + K N + \mathbf{1}_{\text{intercept}}$ into $X \in \mathbb{R}^{T_{\text{eff}} \times P}$ and dependent rows $\Delta p_t^\top$ into $Y \in \mathbb{R}^{T_{\text{eff}} \times N}$. Because all $N$ equations share identical regressors and $\beta$ is known, equation-by-equation OLS coincides with Gaussian MLE:

$$
\hat{B} = \arg\min_{B \in \mathbb{R}^{P \times N}} \|X B - Y\|_F \quad (\text{solved via Householder QR of } X),
$$

with residual matrix $\hat{E} = Y - X \hat{B} \in \mathbb{R}^{T_{\text{eff}} \times N}$ and covariance estimator:

$$
\hat{\Omega} = \frac{1}{\text{dof}} \hat{E}^\top \hat{E}, \qquad
\text{dof} = \begin{cases} T_{\text{eff}} - P & \text{(finite-sample unbiased, default)}, \\ T_{\text{eff}} & \text{(MLE)}. \end{cases}
$$

When automatic lag selection over $K \in \{0, \dots, K_{\max}\}$ is enabled, every candidate model is fitted on the identical effective sample $T_{\text{common}} = T - K_{\max} - 1$ ($t = K_{\max}+1, \dots, T-1$), and evaluated via:

$$
\text{AIC}(K) = \ln\det(\hat{\Omega}_{\text{MLE}}(K)) + \frac{2 N P(K)}{T_{\text{common}}}, \qquad
\text{BIC}(K) = \ln\det(\hat{\Omega}_{\text{MLE}}(K)) + \frac{N P(K) \ln T_{\text{common}}}{T_{\text{common}}},
$$
$$
\text{HQIC}(K) = \ln\det(\hat{\Omega}_{\text{MLE}}(K)) + \frac{2 N P(K) \ln\ln T_{\text{common}}}{T_{\text{common}}}.
$$

### 4.3 Granger Representation Theorem & Long-Run Impact Vector $\psi$

Let $\Gamma = I_N - \sum_{k=1}^{K} \hat{\Gamma}_k \in \mathbb{R}^{N \times N}$, and let $\alpha_\perp \in \mathbb{R}^{N \times 1}$ be a unit-norm left null vector of $\hat{\alpha}$, i.e. $\hat{\alpha}^\top \alpha_\perp = 0$ and $\|\alpha_\perp\|_2 = 1$ (computed via exact cofactor $(\hat{\alpha}_2, -\hat{\alpha}_1)^\top$ for $N = 2$, or scaled Householder QR orthogonal complement $q_N$ for $N \ge 3$ to preserve $\kappa(\hat{\alpha})$ without squaring via $\hat{\alpha}\hat{\alpha}^\top$ and to certify full column rank $N - 1$).

By Johansen's (1991) Granger Representation Theorem, the long-run VMA($\infty$) impact matrix $\Psi(1) = \sum_{j=0}^{\infty} \Psi_j \in \mathbb{R}^{N \times N}$ has rank $1$ with identical rows:

$$
\Psi(1) = \beta_\perp \left(\alpha_\perp^\top \Gamma \beta_\perp\right)^{-1} \alpha_\perp^\top = \mathbf{1}_N \psi^\top, \qquad
\psi = \frac{\alpha_\perp}{\alpha_\perp^\top \Gamma \mathbf{1}_N} \in \mathbb{R}^N.
$$

Note that $\psi$ is invariant to any nonzero scalar rescaling or sign flip of $\alpha_\perp$.

### 4.4 Gonzalo-Granger (1995) Permanent-Transitory Component Shares

The Gonzalo-Granger permanent common factor $f_t = \alpha_\perp^\top p_t$ defines market $i$'s Component Share (Permanent-Transitory weight):

$$
\text{CS}_i^{\text{GG}} = \frac{\alpha_{\perp,i}}{\sum_{j=1}^{N} \alpha_{\perp,j}} = \frac{\psi_i}{\sum_{j=1}^{N} \psi_j}, \qquad i = 1, \dots, N, \qquad \sum_{i=1}^{N} \text{CS}_i^{\text{GG}} = 1.
$$

For $N = 2$ with $\alpha = (\alpha_1, \alpha_2)^\top$, $\text{CS}_1^{\text{GG}} = \alpha_2 / (\alpha_2 - \alpha_1)$ and $\text{CS}_2^{\text{GG}} = -\alpha_1 / (\alpha_2 - \alpha_1)$. Component shares are NOT clamped to $[0, 1]$ since empirical opposite-sign adjustment speeds can legitimately produce values outside $[0, 1]$.

### 4.5 Hasbrouck (1995) Upper, Lower & Midpoint Information Shares

The variance of the permanent efficient-price innovation $\psi^\top \varepsilon_t$ is $\sigma_{\text{perm}}^2 = \psi^\top \hat{\Omega} \psi > 0$.

For any market ordering permutation $\pi \in S_N$ with permutation matrix $P_\pi$, form $\hat{\Omega}^{(\pi)} = P_\pi \hat{\Omega} P_\pi^\top$ and $\psi^{(\pi)} = P_\pi \psi$, and compute the lower-triangular Cholesky factor $F^{(\pi)}$ satisfying $F^{(\pi)} (F^{(\pi)})^\top = \hat{\Omega}^{(\pi)}$. Letting $g^{(\pi)} = (F^{(\pi)})^\top \psi^{(\pi)} \in \mathbb{R}^N$, the Information Share of market $i = \pi(j)$ under ordering $\pi$ is:

$$
\text{IS}_{i}^{(\pi)} = \frac{\left(g_j^{(\pi)}\right)^2}{\psi^\top \hat{\Omega} \psi} \in [0, 1], \qquad \sum_{i=1}^{N} \text{IS}_i^{(\pi)} = 1.
$$

The exact Hasbrouck bounds and midpoint across permutations are:

$$
\text{IS}_i^{\text{upper}} = \max_{\pi \in S_N} \text{IS}_i^{(\pi)}, \qquad
\text{IS}_i^{\text{lower}} = \min_{\pi \in S_N} \text{IS}_i^{(\pi)}, \qquad
\text{IS}_i^{\text{mid}} = \frac{\text{IS}_i^{\text{upper}} + \text{IS}_i^{\text{lower}}}{2}.
$$

We never assume "placed first = upper, placed last = lower", because negative residual correlations or opposite-signed $\psi$ entries can invert ordering monotonicity; we evaluate all $N!$ permutations explicitly via Heap's algorithm for $N \le 7$ ($7! = 5{,}040$), and for $N > 7$ report exact closed-form first-position $\frac{[(\hat{\Omega}\psi)_i]^2}{\hat{\Omega}_{ii}(\psi^\top \hat{\Omega} \psi)}$ and last-position $\frac{\psi_i^2}{(\hat{\Omega}^{-1})_{ii}(\psi^\top \hat{\Omega} \psi)}$ shares supplemented by deterministic random permutations.

### 4.6 Lien & Shrestha (2009) Order-Invariant Modified Information Share (MIS)

Factor the innovation correlation matrix $R = D^{-1}\hat{\Omega} D^{-1}$ (where $D = \operatorname{diag}(\sqrt{\hat{\Omega}_{11}}, \dots, \sqrt{\hat{\Omega}_{NN}})$) via symmetric Jacobi eigendecomposition $R = G \Lambda G^\top$, and form the unique order-invariant factor $F^* = D G \Lambda^{1/2} G^\top$ satisfying $F^* (F^*)^\top = \hat{\Omega}$:

$$
\text{MIS}_i = \frac{\left(\left[\psi^\top F^*\right]_i\right)^2}{\psi^\top \hat{\Omega} \psi} \in [0, 1], \qquad \sum_{i=1}^{N} \text{MIS}_i = 1.
$$

**Edge cases & complexity:**
- Requires $T_{\text{eff}} > P$, full-rank $X$, positive-definite $\hat{\Omega}$, nonzero $\alpha_\perp^\top \Gamma \mathbf{1}_N$, and $\psi^\top \hat{\Omega} \psi > 0$.
- Complexity: VECM QR estimation is $O(T_{\text{eff}} P^2 + P^2 N)$; exact Hasbrouck bounds are $O(N! \cdot N^3)$ for $N \le 7$ ($O(N^3)$ for $N = 2, 3$ — sub-millisecond).

---

## 5. High-Frequency Realized Kernel & Bipower Variation

**Primary Citations:**
- Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. *Journal of Financial Econometrics*, 2(1), 1–37.
- Huang, X., & Tauchen, G. (2005). The Relative Contribution of Jumps to Total Price Variance. *Journal of Financial Econometrics*, 3(4), 456–499.
- Barndorff-Nielsen, O. E., & Shephard, N. (2006). Econometrics of Testing for Jumps in Financial Economics Using Bipower Variation. *Journal of Financial Econometrics*, 4(1), 1–30.
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2008). Designing Realized Kernels to Measure the ex post Variation of Equity Prices in the Presence of Noise. *Econometrica*, 76(6), 1481–1536.
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2009). Realized Kernels in Practice: Trades and Quotes. *The Econometrics Journal*, 12(3), C1–C32.

### 5.1 Realized Variance & Realized Autocovariances

Given intraday log-returns $r_1, \dots, r_n$ (from log-prices $p_0, p_1, \dots, p_n$ with $r_j = p_j - p_{j-1}$):

$$
\text{RV} = \gamma_0 = \sum_{j=1}^{n} r_j^2, \qquad
\gamma_h = \sum_{j = h + 1}^{n} r_j r_{j - h}, \qquad h = 1, \dots, n - 1.
$$

Optional endpoint jittering (BNHLS 2009, Section 2.2) averages the first $m$ and last $m$ log-prices ($\tilde{p}_0 = \frac{1}{m}\sum_{j=0}^{m-1} p_j$, $\tilde{p}_{n'} = \frac{1}{m}\sum_{j=n-m+1}^{n} p_j$) prior to differencing when `jitter_m >= 2` is specified.

### 5.2 Non-Negative Parzen Realized Kernel

For bandwidth $H \ge 0$ and symmetric weight function $k(\cdot)$ with $k(0) = 1$, $k(x) = 0$ for $|x| \ge 1$ (BNHLS 2009, Eq. 1):

$$
K(X) = \gamma_0 + 2 \sum_{h=1}^{H_{\max}} k\!\left(\frac{h}{H + 1}\right) \gamma_h, \qquad H_{\max} = \min\!\left(n - 1,\; \lceil H + 1 \rceil - 1\right).
$$

**Parzen kernel (primary, guaranteed non-negative $K(X) \ge 0$ for all $n, H$):**

$$
k_{\text{Parzen}}(x) = \begin{cases}
1 - 6x^2 + 6|x|^3 & 0 \le |x| \le \frac{1}{2}, \\
2(1 - |x|)^3 & \frac{1}{2} < |x| \le 1, \\
0 & |x| > 1.
\end{cases}
$$

Because its Fourier transform $\widehat{k}_{\text{Parzen}}(\lambda) = \frac{3}{4}\left(\frac{\sin(\lambda/4)}{\lambda/4}\right)^4 \ge 0$, the quadratic form $r^\top T_k r$ is positive semi-definite for every $n$ and $H$, guaranteeing $K_{\text{Parzen}}(X) \ge 0$.

Additional supported kernel choices:
- **Bartlett:** $k_{\text{Bartlett}}(x) = \max(0, 1 - |x|)$ (also positive semi-definite),
- **Cubic:** $k_{\text{Cubic}}(x) = 1 - 3x^2 + 2|x|^3$ for $|x| \le 1$,
- **Tukey-Hanning$_2$:** $k_{\text{TH2}}(x) = \sin^2\!\left(\frac{\pi}{2}(1 - |x|)^2\right)$ for $|x| \le 1$.

### 5.3 Optimal Plug-In Bandwidth Selection (BNHLS 2009, Section 3.2–3.4)

Minimizing the asymptotic MSE of the non-negative Parzen realized kernel,

$$
\text{AMSE}(H) = k''(0)^2 \frac{n^2 \omega^4}{H^4} + 4 k_\bullet^{0,0} \frac{H}{n} \text{IQ},
$$

with $k''(0) = -12$ and $k_\bullet^{0,0} = \int_0^1 k_{\text{Parzen}}(x)^2\,dx = \frac{151}{560} \approx 0.2696428571$, yields the exact optimal bandwidth:

$$
H^* = c^* \cdot \hat{\xi}^{4/5} \cdot n^{3/5}, \qquad
c^* = \left(\frac{k''(0)^2}{k_\bullet^{0,0}}\right)^{1/5} = \left(\frac{80640}{151}\right)^{1/5} \approx 3.51168077
$$

(note: BNHLS 2009 p. C12 prints $3.5134$ from 3-digit rounding $k_\bullet^{0,0} \approx 0.269$; we use the exact analytical $(80640/151)^{1/5}$ constant and document the $0.05\%$ rounding difference. `BandwidthMode::OptimalBnhls` implements this BNHLS 2009 plug-in formula specifically designed for the primary non-negative Parzen kernel).

The plug-in noise-to-signal ratio $\hat{\xi}^2 = \hat{\omega}^2 / \widehat{\text{IV}}$ is estimated via BNHLS (2009, Section 3.3–3.4):
1. **Noise variance $\hat{\omega}^2$:** average over $q$ dense subgrids (default $q = 1$, $\hat{\omega}^2 = \text{RV}/(2n)$, or configurable $q$-tick subsampling $\hat{\omega}^2 = \frac{1}{q}\sum_{j=0}^{q-1} \text{RV}_{\text{dense}}^{(j)} / (2 n_j)$).
2. **Preliminary integrated variance $\widehat{\text{IV}}$:** average sparse subsampled realized variance across all starting offsets $s \in \{0, \dots, S - 1\}$ at sparse step $S$ (default $S = \max(1, \min(20, n / 20))$ when not explicitly set):
   $$
   \widehat{\text{IV}}_{\text{sparse}} = \frac{1}{S}\sum_{s=0}^{S-1} \sum_{j} \left(p_{s + (j+1)S} - p_{s + j S}\right)^2.
   $$
3. Clamp $H^*$ to $[0, \min(H_{\text{cap}}, n - 1)]$ (default $H_{\text{cap}} = n / 2$ to prevent degenerate ultra-wide bandwidths in short series).

### 5.4 Bipower Variation, Tri-Power Quarticity & BNS Jump Tests

Let $\mu_p = \mathbb{E}[|Z|^p] = 2^{p/2} \frac{\Gamma((p+1)/2)}{\Gamma(1/2)}$ for $Z \sim \mathcal{N}(0, 1)$, so $\mu_1 = \sqrt{2/\pi}$, $\mu_1^{-2} = \pi / 2$, and $\mu_{4/3} = 2^{2/3} \Gamma(7/6) / \sqrt{\pi}$.

1. **Realized Bipower Variation (BV)** (with Huang & Tauchen 2005 finite-sample scaling $c_{\text{BV}} = n / (n - 1)$ when `finite_sample_adj = true`, else $1$):
   $$
   \text{BV} = \frac{\pi}{2} \cdot c_{\text{BV}} \sum_{j=2}^{n} |r_j| |r_{j-1}|.
   $$
2. **Staggered (skip-1) Bipower Variation** (noise-robust alternative, $c_{\text{stag}} = n / (n - 2)$):
   $$
   \text{BV}_{\text{stag}} = \frac{\pi}{2} \cdot c_{\text{stag}} \sum_{j=3}^{n} |r_j| |r_{j-2}|.
   $$
3. **Realized Tri-Power Quarticity (TPQ)** ($c_{\text{TPQ}} = n / (n - 2)$ when `finite_sample_adj = true`, else $1$):
   $$
   \text{TPQ} = n \cdot \mu_{4/3}^{-3} \cdot c_{\text{TPQ}} \sum_{j=3}^{n} |r_j|^{4/3} |r_{j-1}|^{4/3} |r_{j-2}|^{4/3}.
   $$
4. **BNS / Huang-Tauchen Jump Test Statistics:**
   With exact asymptotic variance constant $\vartheta = \frac{\pi^2}{4} + \pi - 5 \approx 0.60899375$:
   $$
   Z_{\text{lin}} = \frac{\text{RV} - \text{BV}}{\sqrt{\frac{\vartheta}{n} \text{TPQ}}}, \qquad
   Z_{\text{ratio}} = \frac{(\text{RV} - \text{BV}) / \text{RV}}{\sqrt{\frac{\vartheta}{n} \max\!\left(1,\, \frac{\text{TPQ}}{\text{BV}^2}\right)}}, \qquad
   Z_{\text{log}} = \frac{\ln \text{RV} - \ln \text{BV}}{\sqrt{\frac{\vartheta}{n} \max\!\left(1,\, \frac{\text{TPQ}}{\text{BV}^2}\right)}}.
   $$
   Under the continuous-path null hypothesis (no jumps), $Z_{\text{lin}}, Z_{\text{ratio}}, Z_{\text{log}} \xrightarrow{d} \mathcal{N}(0, 1)$. One-sided jump $p$-value is $p = 1 - \Phi(Z_{\text{ratio}})$; estimated jump variation is $\hat{J} = \max(0, \text{RV} - \text{BV})$ and continuous variation is $\hat{C} = \text{RV} - \hat{J}$.

**Edge cases & complexity:**
- Requires $n \ge 3$ returns for full BV/TPQ/jump tests ($n \ge 1$ for RV/RK).
- If $\text{RV} = 0$ or $\text{BV} = 0$ or $\text{TPQ} = 0$, jump $z$-statistics are returned cleanly as `None` (no NaN/Inf propagation).
- Realized Kernel complexity: $O(n \cdot H_{\max})$ time, $O(1)$ extra space (using compensated inner products per lag); for $n = 200{,}000$ bars with $H \approx 100$, evaluates in milliseconds and can be partitioned across days/assets in parallel via `std::thread::scope`.

---

## 6. Parity & Verification Targets

All estimators are validated against independent Python/NumPy/SciPy reference implementations to a strict relative/absolute tolerance of $\mathbf{10^{-8}}$ across:
1. **PIN MLE:** log-likelihood, analytical gradient, Yan & Zhang (2012) grid global optimum $(\hat{\alpha}, \hat{\delta}, \hat{\mu}, \hat{\varepsilon}_b, \hat{\varepsilon}_s)$, $\widehat{\text{PIN}}$, and delta-method $\operatorname{SE}(\widehat{\text{PIN}})$.
2. **VPIN:** Normal and Student-$t$ BVC bucket volumes $(V_\tau^B, V_\tau^S)$, rolling $\text{VPIN}_\tau$, and empirical CDF.
3. **Spreads & Liquidity:** Roll (1984), Corwin-Schultz (2012) with and without overnight adjustment, Abdi-Ranaldo (2017) two-day and pooled spreads, and Amihud (2002) illiquidity on both synthetic panels and real empirical OHLCV datasets.
4. **Price Discovery:** VECM coefficients $(\hat{\alpha}, \hat{\Gamma}_k, \hat{\Omega})$, AIC/BIC lag selection, $\psi$, Gonzalo-Granger Component Shares, Hasbrouck Upper/Lower/Midpoint Information Shares across all $N!$ permutations, and Lien-Shrestha MIS.
5. **High-Frequency Volatility:** RV, Parzen/Bartlett/Cubic/TH2 Realized Kernel (fixed and BNHLS optimal bandwidth), Bipower Variation, Tri-Power Quarticity, and BNS jump $z$-statistics.

---

## 7. Complete Academic References

1. Abdi, F., & Ranaldo, A. (2017). A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low Prices. *The Review of Financial Studies*, 30(12), 4437–4480.
2. Amihud, Y. (2002). Illiquidity and Stock Returns: Cross-Section and Time-Series Effects. *Journal of Financial Markets*, 5(1), 31–56.
3. Baillie, R. T., Booth, G. G., Tse, Y., & Zabotina, T. (2002). Price Discovery and Common Factor Models. *Journal of Financial Markets*, 5(3), 309–321.
4. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and Bipower Variation with Stochastic Volatility and Jumps. *Journal of Financial Econometrics*, 2(1), 1–37.
5. Barndorff-Nielsen, O. E., & Shephard, N. (2006). Econometrics of Testing for Jumps in Financial Economics Using Bipower Variation. *Journal of Financial Econometrics*, 4(1), 1–30.
6. Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2008). Designing Realized Kernels to Measure the ex post Variation of Equity Prices in the Presence of Noise. *Econometrica*, 76(6), 1481–1536.
7. Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2009). Realized Kernels in Practice: Trades and Quotes. *The Econometrics Journal*, 12(3), C1–C32.
8. Cody, W. J. (1969). Rational Chebyshev Approximations for the Error Function. *Mathematics of Computation*, 23(107), 631–637.
9. Corwin, S. A., & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *The Journal of Finance*, 67(2), 719–760.
10. Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, Information, and Infrequently Traded Stocks. *The Journal of Finance*, 51(4), 1405–1436.
11. Easley, D., Hvidkjaer, S., & O'Hara, M. (2002). Is Information Risk a Determinant of Asset Returns? *The Journal of Finance*, 57(5), 2185–2221.
12. Easley, D., Hvidkjaer, S., & O'Hara, M. (2010). Factoring Information into Returns. *Journal of Financial and Quantitative Analysis*, 45(2), 293–309.
13. Easley, D., López de Prado, M. M., & O'Hara, M. (2012). Flow Toxicity and Liquidity in a High-Frequency World. *The Review of Financial Studies*, 25(5), 1457–1493.
14. Gonzalo, J., & Granger, C. (1995). Estimation of Common Long-Memory Components in Cointegrated Systems. *Journal of Business & Economic Statistics*, 13(1), 27–35.
15. Harris, L. (1990). Statistical Properties of the Roll Serial Covariance Bid/Ask Spread Estimator. *The Journal of Finance*, 45(2), 579–590.
16. Hasbrouck, J. (1995). One Security, Many Markets: Determining the Contributions to Price Discovery. *The Journal of Finance*, 50(4), 1175–1199.
17. Huang, X., & Tauchen, G. (2005). The Relative Contribution of Jumps to Total Price Variance. *Journal of Financial Econometrics*, 3(4), 456–499.
18. Johansen, S. (1991). Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models. *Econometrica*, 59(6), 1551–1580.
19. Lien, D., & Shrestha, K. (2009). A New Information Share Measure. *Journal of Futures Markets*, 29(4), 377–395.
20. Lin, H. W. W., & Ke, W. C. (2011). A Computing Bias in Estimating the Probability of Informed Trading. *Journal of Financial Markets*, 14(4), 625–640.
21. Louis, T. A. (1982). Finding the Observed Information Matrix when Using the EM Algorithm. *Journal of the Royal Statistical Society: Series B*, 44(2), 226–233.
22. Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. *The Journal of Business*, 53(1), 61–65.
23. Roll, R. (1984). A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market. *The Journal of Finance*, 39(4), 1127–1139.
24. Yan, Y., & Zhang, S. (2012). An Improved Estimation Method and Empirical Properties of the Probability of Informed Trading. *Journal of Banking & Finance*, 36(2), 454–467.
