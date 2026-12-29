# Data Provenance — `microstruct-rs`

All benchmark CSV files live under `benchmarks/data/` and are gitignored (`benchmarks/data/*.csv`) to keep the repository lightweight. Reproduce them deterministically via:

```bash
"$BENCH_PY" benchmarks/generate_data.py
```

## 1. Real Empirical Datasets (Binance Spot 1-Minute Klines)

- **Agency / Publisher:** [Binance Public Data](https://data.binance.vision) (S3 bucket `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision`, MIT license per `github.com/binance/binance-public-data`).
- **Local Staging Note:** `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`) did not contain `binance_klines_hf.csv` on this host. The verified FinObservatory local archive at `/home/dulal/finobservatory/data/binance_klines/interval=1m/` (Zstandard Parquet, SHA-256 verified against upstream `.CHECKSUM` files per `SOURCE.md`, unique `(symbol, open_time)` keys) was used directly.
- **Contiguity Note:** `year=2026` on disk had gaps (`month=05` and `month=07` absent), so strictly contiguous months `year=2025/month=08` through `year=2025/month=12` were selected and asserted gap-free (`diff == 1 minute` across every adjacent row).

| File | Symbol(s) | Window (UTC) | Rows | Bytes | SHA-256 | Source Parquets |
|---|---|---|---|---|---|---|
| `parity_hf.csv` | `BTCUSDT` | `2025-12-25T01:20:00Z` to `2025-12-31T23:59:00Z` | 10,000 | 1,246,530 | `824de620d6bd9c7ad05edb0f5bb94c2c4869141d204572b28ba6743b6946521c` | `year=2025/month=08..12/data.parquet` |
| `scale_hf.csv` | `BTCUSDT` | `2025-08-15T02:40:00Z` to `2025-12-31T23:59:00Z` | 200,000 | 22,258,354 | `51fad1e1e0c19a02a2269e91fd8443f2642dea1f27a16a0a49890a68ef427547` | `year=2025/month=08..12/data.parquet` |
| `parity_discovery.csv` | `BTCUSDT`, `BTCUSDC`, `BTCFDUSD` | `2025-12-28T12:40:00Z` to `2025-12-31T23:59:00Z` | 5,000 | 388,400 | `ce8c302c3e59ae39236536f10edb98e877c10deea42f1874eee920ac5e12eb99` | `year=2025/month=12/data.parquet` |
| `scale_discovery.csv` | `BTCUSDT`, `BTCUSDC`, `BTCFDUSD` | `2025-12-04T05:20:00Z` to `2025-12-31T23:59:00Z` | 40,000 | 3,106,915 | `a1d3026350df17ae6d1f73c476cd4fa6b3f842d4baff23a4895f6be5fb758bef` | `year=2025/month=12/data.parquet` |

### Column Mapping & Cleaning

- Single-asset OHLCV (`parity_hf.csv`, `scale_hf.csv`): `timestamp` (`open_time`, UTC ISO-8601), `open`, `high`, `low`, `close`, `volume`, `taker_buy_volume` (`taker_buy_base`). Rows filtered to finite strictly positive prices and `volume >= 0`; `high = max(high, open, close)`, `low = min(low, open, close)`, and `taker_buy_volume = clip(taker_buy_base, 0, volume)`. All numeric values serialized with full IEEE-754 double round-trip precision (`%.17g`).
- Multi-venue price discovery (`parity_discovery.csv`, `scale_discovery.csv`): `timestamp`, `venue_btcusdt`, `venue_btcusdc`, `venue_btcfdusd` as synchronous `ln(close)` values inner-joined on `open_time` with positive closes across all three quote markets.

## 2. Deterministic Synthetic Datasets (`seed = 42`, `numpy.random.default_rng(42)`)

| File | Schema | Dimensions | Rows | Bytes | SHA-256 |
|---|---|---|---|---|---|
| `parity.csv` | `asset,date,open,high,low,close,volume,buys,sells,log_price_nyse,log_price_nasdaq,log_price_bats` | 50 assets x 250 days | 12,500 | 2,206,246 | `0f28c7cb729a1c94128f8814c1554b572efbfda915e71ce1018eeb71833db20b` |
| `scale.csv` | `asset,date,open,high,low,close,volume` | 500 assets x 1,000 days | 500,000 | 55,722,608 | `1f561690c130b9e9ef4f0fcec1aadb594dedfc1e36bf17164cffa077e6648c35` |
| `scale_pin.csv` | `asset,date,buys,sells` | 100 assets x 250 days | 25,000 | 633,302 | `bf85263133a2b91064c6cc32d59b42a1e42b5b1b32123c390419771638037334` |

### Data-Generating Processes

- **Daily OHLCV panels (`parity.csv`, `scale.csv`):** 16 intraday sub-steps per day of latent Gaussian random-walk log mid-price (`daily_vol ~ U(0.008, 0.028)`) plus i.i.d. symmetric bid-ask bounce `±s/2` (`s ~ U(0.002, 0.025)`), `init_price ~ U(15, 250)`, and log-normal volume. In `parity.csv`, asset `EQ006` sets two days (indices 10 and 15) to zero volume to verify Amihud zero-volume day exclusion.
- **PIN trade-count panels (`parity.csv`, `scale_pin.csv`):** EKOP (1996) / EHO (2002) three-state Poisson mixture with `alpha ~ U(0.20, 0.55)`, `delta ~ U(0.25, 0.75)`. Every third asset (`i % 3 == 0`) uses high-volume arrival rates (`eps_b ~ U(1800, 4200)`) where naive `B_t!` overflows IEEE-754 `f64`, testing Lin & Ke (2011) log-sum-exp stability; remaining assets use `eps_b ~ U(60, 220)`.
- **Synthetic 3-venue cointegrated log-prices (`parity.csv`, asset `EQ001`):** Correlated Gaussian innovations (`Omega` strictly SPD) with asymmetric error-correction adjustment and short-run lagged differences.
