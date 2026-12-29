# Empirical Public-Data Replication & Provenance — `microstruct-rs`

All estimates in this document were produced directly by executing the compiled pure-Rust `microstruct 0.1.0` CLI binary (`crate: microstruct-cli`, zero external crates, zero `unsafe`) on real public financial-market datasets via `python3 examples/real_data_analysis.py`. Zero numbers are simulated, hard-coded, or hand-transcribed.

## 1. Dataset Provenance & Inventory

| Agency / Publisher                          | File                                                                 | Dataset / Vintage                                                | Sample Span                                  |    Rows | SHA-256 (prefix)      |
| ------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------- | ------: | --------------------- |
| Cboe Global Markets, Inc.                   | `$REAL_DATA_DIR/cboe_vix_real.csv`                                   | Daily CBOE Volatility Index Family (`VIX`, `VIX9D`, `VVIX`)      | 2003-12-11 to 2026-12-14                     |  15,000 | `662ac0434099918c...` |
| Robert J. Shiller / Yale University         | `$REAL_DATA_DIR/shiller_ie_real.csv`                                 | Irrational Exuberance S&P 500 Monthly Long-Run Series            | 1871-01-01 to 2026-07-01                     |   1,867 | `8af3892fd5a5cd10...` |
| Binance Public Data (`data.binance.vision`) | `scale_hf.csv` (from `b1/finobservatory/data/binance_klines`)        | Spot `BTCUSDT` 1-Minute OHLCV + Exact Taker-Buy Volume           | 2025-08-15T02:40:00Z to 2025-12-31T23:59:00Z | 200,000 | `51fad1e1e0c19a02...` |
| Binance Public Data (`data.binance.vision`) | `scale_discovery.csv` (from `b1/finobservatory/data/binance_klines`) | Synchronous 1-Minute `BTCUSDT`, `BTCUSDC`, `BTCFDUSD` Log-Closes | 2025-12-04T05:20:00Z to 2025-12-31T23:59:00Z |  40,000 | `a1d3026350df17ae...` |

- **Execution Environment:** `microstruct 0.1.0` (`microstruct`), generated on `2026-12-29T17:12:17Z`, total end-to-end script wall-clock `1.25 s`.
- **Local Staging & Git Hygiene:** Large benchmark CSVs remain under gitignored `benchmarks/data/*.csv`; primary agency CSVs are read directly from `$REAL_DATA_DIR` without copying into the repository.
- **Data Audit Note (`cboe_vix_real.csv`):** 3 historical Cboe records contain corrupted open prints outside `[low, high]` (`VIX 2004-10-26` (O=19.54, H=16.87, L=15.97, C=16.39), `VIX 2004-11-08` (O=2.58, H=14.48, L=13.68, C=13.8), `VIX 2006-02-08` (O=41.6, H=13.61, L=12.76, C=12.83)) while satisfying `high >= close >= low > 0`. Roll, Corwin–Schultz, Abdi–Ranaldo, Parzen RK, and BNS BV use only `(high, low, close)` and match the raw `microstruct parity --input cboe_vix_real.csv` run (`4.78 ms`) to `< 1e-12`.

## 2. Study 1 — Cboe Global Markets Volatility Index Family (`cboe_vix_real.csv`)

### 2.1 Full-Sample Microstructure Friction, Realized Kernel & Jump Tests

Cboe volatility indices are published index levels without share volume; accordingly, Amihud ILLIQ is not defined on index levels, while Roll (1984), Corwin–Schultz (2012), Abdi–Ranaldo (2017), BNHLS (2008/2009) Parzen Realized Kernel, and BNS (2004) / Huang–Tauchen (2005) Bipower Variation quantify mean-reversion bounce, intraday range dispersion, and discontinuous volatility jumps.

| Index   |  Days | Window                   |       Mean (Min–Max) |  Roll | CS (2012) | AR 2-Day |    RV | Parzen RK (RK/RV) | Rel. Jump |     HT Z_ratio (p) |
| ------- | ----: | ------------------------ | -------------------: | ----: | --------: | -------: | ----: | ----------------: | --------: | -----------------: |
| `VIX`   | 5,823 | 2003-12-11 .. 2026-12-14 |   18.96 (9.14–82.69) | 4.56% |     2.32% |    3.07% | 32.74 |     16.29 (0.50×) |     5.71% |   3.59*** (0.0002) |
| `VIX9D` | 4,010 | 2011-01-04 .. 2026-12-14 |  17.50 (7.10–106.66) | 9.50% |     3.08% |    5.06% | 65.11 |     24.72 (0.38×) |     4.85% |   2.81*** (0.0025) |
| `VVIX`  | 5,167 | 2006-03-06 .. 2026-12-14 | 93.53 (15.71–207.59) | 4.41% |         — |        — | 18.26 |      6.35 (0.35×) |    12.77% | 8.43*** (1.71e-17) |

**Key Empirical Findings (Table 2.1):** (1) All three CBOE volatility indices exhibit statistically significant discontinuous jumps at the 1% level (**`VVIX` relative jump = `12.77%`, `Z_ratio = 8.43`, `p = 1.71e-17`** — more than double `VIX` at `5.71%` and `VIX9D` at `4.85%`). (2) Short-horizon `VIX9D` displays sharper negative serial correlation and wider effective bounce than 30-day `VIX` (Roll `9.50%` vs `4.56%`; Abdi–Ranaldo 2-day `5.06%` vs `3.07%`; Parzen `RK/RV` ratio `0.38×` vs `0.50×`), reflecting rapid mean reversion of 9-day event-risk spikes.

### 2.2 Mutually Exclusive Historical Regime Decomposition of `VIX` (5,823 Trading Days)

| Regime                  | Dates                    |  Days |  Mean |  Peak |  Roll |    CS | AR 2-Day |    RV | Parzen RK (RK/RV) | Rel. Jump |   HT Z_ratio (p) |
| ----------------------- | ------------------------ | ----: | ----: | ----: | ----: | ----: | -------: | ----: | ----------------: | --------: | ---------------: |
| Pre-GFC                 | 2003-12-11 .. 2007-12-31 | 1,021 | 14.69 | 31.09 | 4.48% | 1.77% |    2.53% |  3.91 |      1.74 (0.44×) |     6.46% |  2.01** (0.0222) |
| Global Financial Crisis | 2008-01-02 .. 2009-12-31 |   505 | 32.09 | 80.86 | 5.58% | 1.90% |    2.74% |  2.33 |      1.21 (0.52×) |    11.57% | 2.72*** (0.0033) |
| Post-GFC Expansion      | 2010-01-04 .. 2019-12-31 | 2,516 | 16.86 | 48.00 | 4.00% | 2.35% |    3.10% | 15.07 |      7.88 (0.52×) |     5.81% | 2.39*** (0.0084) |
| COVID-19 Shock          | 2020-01-02 .. 2020-12-31 |   253 | 29.25 | 82.69 | 7.06% | 3.32% |    3.61% |  1.96 |      1.91 (0.97×) |     8.00% |    0.94 (0.1738) |
| Post-COVID Reopening    | 2021-01-04 .. 2021-12-31 |   252 | 19.66 | 37.21 | 6.48% | 3.41% |    3.97% |  2.02 |      0.88 (0.44×) |    -1.14% |   -0.17 (0.5687) |
| Tightening & 0DTE Era   | 2022-01-03 .. 2026-12-14 | 1,276 | 19.13 | 52.33 | 4.07% | 2.46% |    3.31% |  7.40 |      3.92 (0.53×) |     4.43% |   1.29* (0.0980) |

**Key Empirical Findings (Table 2.2):** Across all 5,823 trading days (6 MECE regimes summing exactly to 5,823), implied-volatility microstructure friction surges during systemic stress: `COVID-19 Shock` records the highest peak VIX (`82.69`) and highest Roll spread (`7.06%`), alongside a `0.97×` Parzen `RK/RV` ratio indicating persistent regime shift rather than single-day bounce; intraday high-low range spreads peak in `Post-COVID Reopening` (Corwin–Schultz `3.41%`, Abdi–Ranaldo 2-day `3.97%`). Meanwhile, `Global Financial Crisis` exhibits the highest discontinuous jump share (`11.57%`, `Z_ratio = 2.72`, `p = 0.0033`).

### 2.3 Multi-Horizon Volatility Price Discovery: `VIX` (30-Day) vs. `VIX9D` (9-Day)

Across **4,010 synchronous trading days** (`2011-01-04` to `2026-12-14`), the log term-structure spread `ln(VIX) - ln(VIX9D)` is stationary and mean-reverting (mean `+0.0601` reflecting average contango, SD `0.1017`, range `[-0.4638, +0.4166]`, daily AR(1) `0.8231`), supporting a cointegrated VECM with `(1, -1)` cointegrating vector and BIC lag selection (`--bic 10`).

| Sample Window         |  Days | BIC K | VIX IS [lo, hi] | VIX IS_mid | VIX MIS | VIX GG | VIX9D IS_mid | VIX9D MIS | VIX9D GG |
| --------------------- | ----: | ----: | :-------------: | ---------: | ------: | -----: | -----------: | --------: | -------: |
| Full Common Sample    | 4,010 |     5 |  [0.478, 0.844] |      0.661 |   0.960 | +1.572 |        0.339 |     0.040 |   -0.572 |
| Pre-COVID             | 2,263 |     0 |  [0.495, 0.838] |      0.666 |   0.965 | +1.564 |        0.334 |     0.035 |   -0.564 |
| COVID & Reopening     |   505 |     0 |  [0.471, 0.820] |      0.645 |   0.965 | +1.623 |        0.355 |     0.035 |   -0.623 |
| 0DTE / Tightening Era | 1,242 |     5 |  [0.490, 0.838] |      0.664 |   0.964 | +1.608 |        0.336 |     0.036 |   -0.608 |

**Key Empirical Findings (Table 2.3):** Benchmark 30-day `VIX` dominates permanent volatility price discovery across every historical era—including the 2022–2026 short-dated/0DTE SPX option boom—accounting for **`64.5%–66.6%`** of Hasbrouck midpoint information share and **`96.0%–96.5%`** of order-invariant Lien–Shrestha Modified IS. Because `VIX9D` overshoots `VIX` on news shocks and rapidly reverts toward the 30-day anchor, Gonzalo–Granger component shares exhibit classic opposite-sign overshooting (`VIX > 1`, `VIX9D < 0`, summing exactly to `1.000`).

## 3. Study 2 — Yale / Shiller S&P 500 Long-Run Monthly Series (`shiller_ie_real.csv`)

Over **1,867 monthly observations** (`1871-01-01` to `2026-07-01`, 155.5 years), Shiller's S&P 500 series provides a sharp econometric contrast to mean-reverting daily implied volatility: because monthly prices are averages of daily closes, Working (1960) time-averaging induces *positive* first-order return autocorrelation.

| Series                        | Months | Lag-1 Cov |  Roll | Harris Signed |     RV | Parzen RK (RK/RV) |     BV | Rel. Jump |   HT Z_ratio (p) |
| ----------------------------- | -----: | --------: | ----: | ------------: | -----: | ----------------: | -----: | --------: | ---------------: |
| S&P 500 Nominal Price         |  1,867 | +0.000451 | 0.00% |        -4.25% | 3.0798 |    4.9475 (1.61×) | 2.9013 |     5.80% |  1.98** (0.0239) |
| S&P 500 Real Price (CPI-Adj.) |  1,867 | +0.000435 | 0.00% |        -4.17% | 3.0975 |    4.8823 (1.58×) | 2.8892 |     6.72% | 2.35*** (0.0094) |
| S&P 500 Real Total Return     |  1,867 | +0.000426 | 0.00% |        -4.13% | 3.1250 |    5.1180 (1.64×) | 2.9832 |     4.54% |   1.61* (0.0540) |

**Key Empirical Findings (Table 3):** In exact agreement with Working (1960), positive lag-1 autocovariance (`+0.000451` nominal) causes Roll's effective spread to truncate cleanly at `0.00%` (Harris signed spread `-4.25%`) and inflates the BNHLS Parzen Realized Kernel to **`1.61×` naive RV** (`4.9475` vs `3.0798`)—the exact mirror image of mean-reverting daily `VIX` (`RK/RV = 0.50×`). BNS Bipower Variation still detects statistically significant multi-crisis crash jumps at the 5% level (`Rel. Jump = 5.80%`, `Z_ratio = 1.98`, `p = 0.0239`).

## 4. Study 3 — Binance Public Data High-Frequency Spot BTC 1-Minute Markets

Staged from the SHA-256-verified FinObservatory local archive (`b1/finobservatory/data/binance_klines`, originally published under MIT license at `data.binance.vision`), this high-frequency slice spans **200,000 contiguous 1-minute `BTCUSDT` bars** (`2025-08-15T02:40:00Z` to `2025-12-31T23:59:00Z`, `138.89` days; close moved from `$118,888.00` to `$87,648.22`; cumulative volume `2,624,292.2 BTC`, exact taker-buy share `47.90%`), exercising **all five** estimator families in `microstruct-rs`.

### 4.1 Bar-Level Liquidity, Realized Kernel & Jump Diagnostics (`BTCUSDT`, 1-Minute)

| Estimator / Metric                          |       Real Estimate | Diagnostic / Timing                              |
| ------------------------------------------- | ------------------: | ------------------------------------------------ |
| Roll (1984) Effective Spread                |            0.88 bps | Autocov = `-1.915e-09`                           |
| Corwin–Schultz (2012) High-Low Spread       |            1.17 bps | Implied 1-min vol = `0.000405`                   |
| Abdi–Ranaldo (2017) Spread (2-Day / Pooled) |     1.70 / 0.00 bps | Pooled = 0 when mid-range cov > 0                |
| Amihud (2002) Illiquidity (`scale = 1e6`)   |            0.000470 | Median = `0.000299` (`18.73 ms`)                 |
| Realized Variance (`RV`)                    |            0.070291 | Annualized vol = `42.98%`                        |
| Parzen Realized Kernel (`BNHLS 2009`)       |            0.069216 | `H* = 30.73` (31 lags), ann. vol = `42.65%`      |
| Bipower Variation (`BV` / Staggered `BV`)   | 0.066336 / 0.065420 | Continuous share = `94.37%`                      |
| Jump Variation & Huang–Tauchen Test         |    0.003954 (5.63%) | `Z_ratio = 7.500***` (`p = 3.20e-14`, `8.95 ms`) |

### 4.2 ELO (2012) VPIN Order-Flow Toxicity (500 Buckets, `V = 5,248.58 BTC`, Window `n = 50`)

| BVC Classification Method | Buckets | Mean VPIN |    Std |    Min |    Max | Rust Time |
| ------------------------- | ------: | --------: | -----: | -----: | -----: | --------: |
| Normal BVC (time-bar)     |     499 |    0.0861 | 0.0135 | 0.0623 | 0.1245 |   5.34 ms |
| Student-t (df=0.25) BVC   |     499 |    0.0406 | 0.0076 | 0.0287 | 0.0634 |   7.60 ms |
| Exact Exchange Taker-Buy  |     500 |    0.0792 | 0.0081 | 0.0550 | 0.0948 |   6.04 ms |

**BVC Validation Against Ground-Truth Exchange Flags:** Normal BVC (`mean VPIN = 0.0861`) tracks exact exchange-signed taker-buy VPIN (`0.0792`) within `0.69 pp`, whereas ultra-heavy-tailed Student-*t* (`df = 0.25`, `0.0406`) compresses order-imbalance classifications toward 50/50.

### 4.3 EKOP (1996) / Yan–Zhang (2012) Daily PIN MLE (138 Complete UTC Days, `2025-08-16` to `2025-12-31`)

Aggregating exact taker-buy vs. taker-sell volume across the 138 complete 1,440-minute UTC days in integer 1-BTC arrival units (mean daily buys `9,068.9 BTC`, sells `9,858.0 BTC` — counts well above IEEE-754 factorial overflow threshold `170!`, testing Lin & Ke 2011 log-sum-exp stability):

| Specification                          |    PIN |        SE(PIN) |  alpha |  delta |       mu |   eps_b |   eps_s |       logL | Boundary? | Rust Time |
| -------------------------------------- | -----: | -------------: | -----: | -----: | -------: | ------: | ------: | ---------: | :-------: | --------: |
| Unrestricted EKOP (5-param)            | 0.1452 | N/A (boundary) | 0.2899 | 1.0000 |  9,478.6 | 9,068.9 | 7,110.6 | -270,113.4 |    Yes    |   3.74 ms |
| Symmetric Uninformed (`eps_b = eps_s`) | 0.1055 |        0.01708 | 0.1812 | 0.8400 | 11,025.0 | 8,464.8 | 8,464.8 | -275,013.9 |     No    |   3.44 ms |

**Econometric Boundary Diagnostic:** During this BTC sample (`$118,888 -> $87,648`), large-count daily arrival rates exhibit strong Poisson overdispersion relative to `sqrt(lambda)` and directional stress asymmetry (`delta = 1.0000`), pushing the unrestricted MLE to a parameter boundary (`at_boundary = true`). Consistent with best practice, `microstruct-rs` suppresses singular observed-Hessian standard errors rather than fabricating invalid SEs.

### 4.4 Multi-Venue High-Frequency Price Discovery (`scale_discovery.csv`, `T = 40,000` 1-Min Bars, BIC Lag `K = 10`)

| Quote Market     | Hasbrouck IS Lower | Hasbrouck IS Upper | Hasbrouck IS Mid | Lien–Shrestha MIS | Gonzalo–Granger CS |
| ---------------- | -----------------: | -----------------: | ---------------: | ----------------: | -----------------: |
| `venue_btcusdt`  |             0.0109 |             0.8817 |           0.4463 |            0.5457 |            +3.8749 |
| `venue_btcusdc`  |             0.0234 |             0.8253 |           0.4244 |            0.0583 |            -4.5383 |
| `venue_btcfdusd` |             0.0004 |             0.8712 |           0.4358 |            0.3960 |            +1.6634 |

**Key Empirical Findings (Table 4.4, `88.46 ms` for `39,989` effective VECM rows):** At 1-minute sampling across identical-underlying BTC stablecoin order books, contemporaneous return correlations are very high, producing wide Hasbrouck Cholesky bounds (`[0.011, 0.882]` for `venue_btcusdt`). The order-invariant Lien–Shrestha Modified Information Share cleanly separates market leadership: **`venue_btcusdt` (`54.57%`)** leads price discovery, followed by **`venue_btcfdusd` (`39.60%`)**, with **`venue_btcusdc` (`5.83%`)** acting primarily as a price follower.

## 5. Reproducibility Command

```bash
cargo build --release
python3 examples/real_data_analysis.py
bash scripts/verify.sh
```
