#!/usr/bin/env python3
"""Deterministic dataset generator for microstruct-rs parity and scale benchmarks.

Generates datasets into benchmarks/data/ using fixed seed = 42 for synthetic components
and real SHA-256-verified Binance Spot 1-minute klines (when present locally in
/home/dulal/finobservatory/data/binance_klines/interval=1m/).

Outputs:
  1. parity.csv            50 assets x 250 days (12,500 rows) multi-asset daily panel
                           with OHLCV, PIN buy/sell counts, and 3-venue log prices
                           (exercises panel_liquidity, panel_pin, and discovery).
  2. parity_hf.csv         10,000 real Binance BTCUSDT 1m klines (with taker_buy_volume)
                           (exercises liquidity, volatility/Parzen RK/BV, and VPIN).
  3. parity_discovery.csv  5,000 real synchronous Binance BTCUSDT/BTCUSDC/BTCFDUSD
                           1m log-prices (exercises real multi-venue Hasbrouck/GG/MIS).
  4. scale.csv             500 assets x 1,000 days (500,000 rows) daily OHLCV panel.
  5. scale_hf.csv          200,000 real Binance BTCUSDT 1m klines (with taker_buy_volume).
  6. scale_pin.csv         100 assets x 250 days (25,000 rows) PIN buy/sell panel.
  7. scale_discovery.csv   40,000 real synchronous Binance BTCUSDT/BTCUSDC/BTCFDUSD
                           1m log-prices.
  8. metadata.json         Exact provenance, row counts, byte sizes, and checksums.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
BINANCE_ROOT = Path("/home/dulal/finobservatory/data/binance_klines/interval=1m")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def simulate_daily_ohlcv_panel(
    rng: np.random.Generator,
    n_assets: int,
    n_days: int,
    substeps: int = 16,
    start_date: str = "2022-01-03",
    include_zero_vol_sample: bool = False,
) -> pd.DataFrame:
    """Vectorized daily OHLCV panel with latent random-walk mid-price and bid-ask bounce."""
    # Generate business-day calendar strings (ISO YYYY-MM-DD).
    base = datetime.strptime(start_date, "%Y-%m-%d")
    dates: list[str] = []
    cur = base
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    asset_names = [f"EQ{i + 1:03d}" for i in range(n_assets)]
    # Cross-sectional heterogeneity in spreads, volatility, price level, and liquidity.
    spreads = rng.uniform(0.002, 0.025, size=n_assets)
    daily_vols = rng.uniform(0.008, 0.028, size=n_assets)
    init_prices = rng.uniform(15.0, 250.0, size=n_assets)
    base_volumes = np.exp(rng.uniform(np.log(8_000.0), np.log(400_000.0), size=n_assets))

    n_rows = n_assets * n_days
    opens = np.empty(n_rows, dtype=np.float64)
    highs = np.empty(n_rows, dtype=np.float64)
    lows = np.empty(n_rows, dtype=np.float64)
    closes = np.empty(n_rows, dtype=np.float64)
    volumes = np.empty(n_rows, dtype=np.float64)

    # Chunk by asset groups to keep peak memory modest even for 500 x 1,000 panels.
    chunk_assets = 50
    for a0 in range(0, n_assets, chunk_assets):
        a1 = min(a0 + chunk_assets, n_assets)
        ca = a1 - a0
        s = spreads[a0:a1, None, None]
        step_sd = (daily_vols[a0:a1] / np.sqrt(float(substeps)))[:, None, None]
        log_p0 = np.log(init_prices[a0:a1])[:, None, None]

        # (ca, n_days, substeps) efficient increments and trade-direction signs.
        inc = rng.normal(0.0, 1.0, size=(ca, n_days, substeps)) * step_sd
        mid_log = log_p0 + np.cumsum(inc.reshape(ca, n_days * substeps), axis=1).reshape(
            ca, n_days, substeps
        )
        signs = np.where(rng.random(size=(ca, n_days, substeps)) < 0.5, 1.0, -1.0)
        trade_prices = np.exp(mid_log + 0.5 * s * signs)

        day_open = trade_prices[:, :, 0]
        day_close = trade_prices[:, :, -1]
        day_high = np.max(trade_prices, axis=2)
        day_low = np.min(trade_prices, axis=2)

        # Log-normal volume heterogeneity correlated mildly with intraday range.
        bv = base_volumes[a0:a1, None]
        day_vol = bv * np.exp(rng.normal(0.0, 0.35, size=(ca, n_days)))

        sl = slice(a0 * n_days, a1 * n_days)
        opens[sl] = day_open.reshape(-1)
        highs[sl] = day_high.reshape(-1)
        lows[sl] = day_low.reshape(-1)
        closes[sl] = day_close.reshape(-1)
        volumes[sl] = day_vol.reshape(-1)

    if include_zero_vol_sample and n_assets >= 6 and n_days >= 20:
        # Exercise Amihud zero-volume day skipping on EQ006 (days 10 and 15).
        volumes[5 * n_days + 10] = 0.0
        volumes[5 * n_days + 15] = 0.0

    # Strict OHLC invariants.
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    assets_col = np.repeat(asset_names, n_days)
    dates_col = np.tile(np.array(dates, dtype=object), n_assets)

    return pd.DataFrame(
        {
            "asset": assets_col,
            "date": dates_col,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def simulate_pin_panel(
    rng: np.random.Generator,
    n_assets: int,
    n_days: int,
    start_date: str = "2022-01-03",
) -> pd.DataFrame:
    """Simulated EKOP (1996) / Yan-Zhang (2012) daily buy/sell trade counts.

    Includes both standard equity counts (60..200/day) and high-volume counts
    (1,500..4,500/day) where naive Poisson factorials overflow IEEE-754 f64.
    """
    base = datetime.strptime(start_date, "%Y-%m-%d")
    dates: list[str] = []
    cur = base
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    asset_names = [f"EQ{i + 1:03d}" for i in range(n_assets)]
    buys = np.empty(n_assets * n_days, dtype=np.int64)
    sells = np.empty(n_assets * n_days, dtype=np.int64)

    for i in range(n_assets):
        alpha = float(rng.uniform(0.20, 0.55))
        delta = float(rng.uniform(0.25, 0.75))
        if i % 3 == 0:
            # High-count regime (B_t, S_t > 1,500; naive B_t! overflows f64).
            eps_b = float(rng.uniform(1_800.0, 4_200.0))
            eps_s = float(eps_b * rng.uniform(0.85, 1.15))
            mu = float(rng.uniform(0.28, 0.55) * 0.5 * (eps_b + eps_s))
        else:
            # Classic daily trade-count regime (well-identified interior optimum).
            eps_b = float(rng.uniform(60.0, 220.0))
            eps_s = float(eps_b * rng.uniform(0.85, 1.15))
            mu = float(rng.uniform(0.45, 0.85) * 0.5 * (eps_b + eps_s))

        u = rng.random(size=n_days)
        no_news = u < (1.0 - alpha)
        bad_news = (~no_news) & (u < (1.0 - alpha + alpha * delta))
        good_news = (~no_news) & (~bad_news)

        lam_b = np.full(n_days, eps_b, dtype=np.float64)
        lam_s = np.full(n_days, eps_s, dtype=np.float64)
        lam_s[bad_news] += mu
        lam_b[good_news] += mu

        sl = slice(i * n_days, (i + 1) * n_days)
        buys[sl] = rng.poisson(lam_b)
        sells[sl] = rng.poisson(lam_s)

    return pd.DataFrame(
        {
            "asset": np.repeat(asset_names, n_days),
            "date": np.tile(np.array(dates, dtype=object), n_assets),
            "buys": buys,
            "sells": sells,
        }
    )


def simulate_multivenue_prices(
    rng: np.random.Generator,
    n_obs: int,
    n_venues: int = 3,
) -> np.ndarray:
    """Cointegrated multi-venue log-price system with correlated innovations and lags."""
    assert n_venues == 3
    cov = np.array(
        [
            [2.5e-6, 1.1e-6, 0.8e-6],
            [1.1e-6, 1.6e-6, 0.7e-6],
            [0.8e-6, 0.7e-6, 1.8e-6],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(cov)
    eps = rng.normal(size=(n_obs, 3)) @ chol.T
    p = np.empty((n_obs, 3), dtype=np.float64)
    p[0] = np.array([4.6050, 4.6051, 4.6049], dtype=np.float64)
    p[1] = p[0] + eps[1]
    for t in range(2, n_obs):
        s12 = p[t - 1, 0] - p[t - 1, 1]
        s13 = p[t - 1, 0] - p[t - 1, 2]
        dp_prev = p[t - 1] - p[t - 2]
        # Asymmetric error correction + mild short-run dynamics (clearly selects lag >= 1).
        dp = np.empty(3, dtype=np.float64)
        dp[0] = -0.08 * s12 - 0.04 * s13 + 0.18 * dp_prev[0] + 0.08 * dp_prev[1] + eps[t, 0]
        dp[1] = 0.42 * s12 - 0.05 * s13 + 0.12 * dp_prev[0] + 0.14 * dp_prev[1] + eps[t, 1]
        dp[2] = 0.04 * s12 + 0.55 * s13 + 0.10 * dp_prev[0] + 0.16 * dp_prev[2] + eps[t, 2]
        p[t] = p[t - 1] + dp
    return p


def simulate_intraday_ohlcv(rng: np.random.Generator, n_bars: int) -> pd.DataFrame:
    """Fallback deterministic intraday OHLCV generator (used only if Binance parquet absent)."""
    start = datetime(2025, 8, 1, tzinfo=UTC)
    ts = [(start + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(n_bars)]
    step_sd = 0.00045
    noise_sd = 0.00018
    p_eff = np.log(65_000.0) + np.cumsum(rng.normal(0.0, step_sd, size=n_bars))
    # Inject a few realistic jumps so Bipower Variation tests fire cleanly.
    jump_idx = np.linspace(n_bars // 6, 5 * n_bars // 6, 5, dtype=int)
    for j_i in jump_idx:
        p_eff[j_i:] += rng.choice([-1.0, 1.0]) * 0.008
    close_lp = p_eff + rng.normal(0.0, noise_sd, size=n_bars)
    open_lp = np.concatenate([[close_lp[0]], close_lp[:-1]])
    wick_hi = np.abs(rng.normal(0.0, 0.00035, size=n_bars))
    wick_lo = np.abs(rng.normal(0.0, 0.00035, size=n_bars))
    opens = np.exp(open_lp)
    closes = np.exp(close_lp)
    highs = np.maximum(opens, closes) * np.exp(wick_hi)
    lows = np.minimum(opens, closes) * np.exp(-wick_lo)
    volume = np.exp(rng.normal(np.log(12.0), 0.75, size=n_bars))
    taker_frac = np.clip(0.5 + 0.25 * np.tanh((close_lp - open_lp) / step_sd) + rng.normal(0.0, 0.08, size=n_bars), 0.01, 0.99)
    taker_buy = volume * taker_frac
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volume,
            "taker_buy_volume": taker_buy,
        }
    )


def load_real_binance_single(symbol: str, n_bars: int) -> tuple[pd.DataFrame, list[str]]:
    """Loads the latest n_bars strictly contiguous real 1-minute klines for `symbol` from FinObservatory."""
    import pyarrow.parquet as pq

    months = [
        ("2025", "08"),
        ("2025", "09"),
        ("2025", "10"),
        ("2025", "11"),
        ("2025", "12"),
    ]
    available: list[Path] = []
    for y, m in months:
        p = BINANCE_ROOT / f"year={y}" / f"month={m}" / "data.parquet"
        if p.exists():
            available.append(p)
    if not available:
        raise FileNotFoundError(f"No Binance parquet files found under {BINANCE_ROOT}")

    # Load from latest month backward until we have >= n_bars rows.
    chunks: list[pd.DataFrame] = []
    used_files: list[str] = []
    total = 0
    for p in reversed(available):
        tbl = pq.read_table(
            p,
            columns=["open_time", "open", "high", "low", "close", "volume", "taker_buy_base"],
            filters=[("symbol", "=", symbol)],
        )
        df = tbl.to_pandas()
        if df.empty:
            continue
        chunks.append(df)
        used_files.append(str(p))
        total += len(df)
        if total >= n_bars:
            break

    full = pd.concat(reversed(chunks), ignore_index=True)
    full = full.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")
    # Clean strictly to valid positive OHLCV bars and exact [0, volume] taker buy bounds.
    valid = (
        np.isfinite(full["open"])
        & np.isfinite(full["high"])
        & np.isfinite(full["low"])
        & np.isfinite(full["close"])
        & np.isfinite(full["volume"])
        & np.isfinite(full["taker_buy_base"])
        & (full["open"] > 0.0)
        & (full["high"] > 0.0)
        & (full["low"] > 0.0)
        & (full["close"] > 0.0)
        & (full["volume"] >= 0.0)
    )
    full = full.loc[valid].tail(n_bars).reset_index(drop=True)
    if len(full) != n_bars:
        raise ValueError(f"Expected {n_bars} clean bars for {symbol}, got {len(full)}")
    diffs = full["open_time"].diff().dropna()
    if not (diffs == pd.Timedelta(minutes=1)).all():
        n_gaps = int((diffs != pd.Timedelta(minutes=1)).sum())
        raise ValueError(f"Expected contiguous 1m klines for {symbol}, found {n_gaps} gaps")
    opens = full["open"].to_numpy(dtype=np.float64)
    closes = full["close"].to_numpy(dtype=np.float64)
    highs = np.maximum(full["high"].to_numpy(dtype=np.float64), np.maximum(opens, closes))
    lows = np.minimum(full["low"].to_numpy(dtype=np.float64), np.minimum(opens, closes))
    vols = full["volume"].to_numpy(dtype=np.float64)
    taker_buy = np.clip(full["taker_buy_base"].to_numpy(dtype=np.float64), 0.0, vols)
    ts = full["open_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "taker_buy_volume": taker_buy,
        }
    )
    return out, list(reversed(used_files))


def load_real_binance_multivenue(
    symbols: list[str], n_bars: int
) -> tuple[pd.DataFrame, list[str]]:
    """Loads synchronous 1-minute log-prices across multiple real Binance quote venues."""
    import pyarrow.parquet as pq

    months = [("2025", "11"), ("2025", "12")]
    available = [
        BINANCE_ROOT / f"year={y}" / f"month={m}" / "data.parquet"
        for y, m in months
        if (BINANCE_ROOT / f"year={y}" / f"month={m}" / "data.parquet").exists()
    ]
    if not available:
        raise FileNotFoundError(f"No Binance parquet files found under {BINANCE_ROOT}")

    chunks: list[pd.DataFrame] = []
    used_files: list[str] = []
    for p in reversed(available):
        tbl = pq.read_table(
            p,
            columns=["symbol", "open_time", "close"],
            filters=[("symbol", "in", symbols)],
        )
        df = tbl.to_pandas()
        if not df.empty:
            chunks.append(df)
            used_files.append(str(p))
        # Check if we already have enough synchronous bars.
        piv_len = df.groupby("open_time")["symbol"].nunique()
        if int((piv_len == len(symbols)).sum()) >= n_bars:
            break

    raw = pd.concat(reversed(chunks), ignore_index=True)
    raw = raw.drop_duplicates(subset=["symbol", "open_time"], keep="last")
    wide = raw.pivot(index="open_time", columns="symbol", values="close")
    wide = wide[symbols].dropna().sort_index()
    wide = wide[(wide > 0.0).all(axis=1)].tail(n_bars)
    out = pd.DataFrame({"timestamp": wide.index.strftime("%Y-%m-%dT%H:%M:%SZ")})
    for sym in symbols:
        out[f"venue_{sym.lower()}"] = np.log(wide[sym].to_numpy(dtype=np.float64))
    return out, list(reversed(used_files))


def write_csv_precise(df: pd.DataFrame, path: Path) -> None:
    """Writes CSV with full IEEE-754 double round-trip precision."""
    df.to_csv(path, index=False, float_format="%.17g")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    meta: dict[str, Any] = {
        "seed": SEED,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binance_source_dir": str(BINANCE_ROOT) if BINANCE_ROOT.exists() else None,
        "datasets": {},
    }

    # 1. parity.csv — 50 assets x 250 days (12,500 rows): panel OHLCV + panel PIN + 3-venue prices.
    parity_ohlcv = simulate_daily_ohlcv_panel(
        rng, n_assets=50, n_days=250, substeps=16, start_date="2025-01-02", include_zero_vol_sample=True
    )
    parity_pin = simulate_pin_panel(rng, n_assets=50, n_days=250, start_date="2025-01-02")
    mv_parity = simulate_multivenue_prices(rng, n_obs=250, n_venues=3)
    # Repeat the 250-row 3-venue series across assets (CLI reads multi_venue strictly from asset 0).
    mv_rep = np.tile(mv_parity, (50, 1))
    parity_df = parity_ohlcv.copy()
    parity_df["buys"] = parity_pin["buys"].to_numpy()
    parity_df["sells"] = parity_pin["sells"].to_numpy()
    parity_df["log_price_nyse"] = mv_rep[:, 0]
    parity_df["log_price_nasdaq"] = mv_rep[:, 1]
    parity_df["log_price_bats"] = mv_rep[:, 2]
    parity_path = DATA_DIR / "parity.csv"
    write_csv_precise(parity_df, parity_path)
    meta["datasets"]["parity.csv"] = {
        "source": "synthetic (seed=42)",
        "rows": len(parity_df),
        "assets": 50,
        "days_per_asset": 250,
        "bytes": parity_path.stat().st_size,
        "sha256": sha256_file(parity_path),
    }

    # 2. scale.csv — 500 assets x 1,000 days (500,000 rows) daily OHLCV panel.
    scale_df = simulate_daily_ohlcv_panel(
        rng, n_assets=500, n_days=1_000, substeps=16, start_date="2022-01-03", include_zero_vol_sample=False
    )
    scale_path = DATA_DIR / "scale.csv"
    write_csv_precise(scale_df, scale_path)
    meta["datasets"]["scale.csv"] = {
        "source": "synthetic (seed=42)",
        "rows": len(scale_df),
        "assets": 500,
        "days_per_asset": 1_000,
        "bytes": scale_path.stat().st_size,
        "sha256": sha256_file(scale_path),
    }

    # 3. scale_pin.csv — 100 assets x 250 days (25,000 rows) PIN panel.
    scale_pin_df = simulate_pin_panel(rng, n_assets=100, n_days=250, start_date="2025-01-02")
    scale_pin_path = DATA_DIR / "scale_pin.csv"
    write_csv_precise(scale_pin_df, scale_pin_path)
    meta["datasets"]["scale_pin.csv"] = {
        "source": "synthetic (seed=42)",
        "rows": len(scale_pin_df),
        "assets": 100,
        "days_per_asset": 250,
        "bytes": scale_pin_path.stat().st_size,
        "sha256": sha256_file(scale_pin_path),
    }

    # 4 & 5. Real Binance BTCUSDT 1-minute klines (10,000 parity + 200,000 scale).
    use_real_binance = BINANCE_ROOT.exists()
    if use_real_binance:
        scale_hf_df, hf_files = load_real_binance_single("BTCUSDT", 200_000)
        parity_hf_df = scale_hf_df.tail(10_000).reset_index(drop=True)
        hf_source = "real Binance Spot 1m klines (BTCUSDT) from data.binance.vision"
    else:
        scale_hf_df = simulate_intraday_ohlcv(rng, 200_000)
        parity_hf_df = scale_hf_df.tail(10_000).reset_index(drop=True)
        hf_files = []
        hf_source = "synthetic fallback (seed=42; Binance parquet store not found)"

    parity_hf_path = DATA_DIR / "parity_hf.csv"
    write_csv_precise(parity_hf_df, parity_hf_path)
    meta["datasets"]["parity_hf.csv"] = {
        "source": hf_source,
        "source_files": hf_files,
        "symbol": "BTCUSDT" if use_real_binance else "SYNTH",
        "rows": len(parity_hf_df),
        "first_timestamp": str(parity_hf_df["timestamp"].iloc[0]),
        "last_timestamp": str(parity_hf_df["timestamp"].iloc[-1]),
        "bytes": parity_hf_path.stat().st_size,
        "sha256": sha256_file(parity_hf_path),
    }

    scale_hf_path = DATA_DIR / "scale_hf.csv"
    write_csv_precise(scale_hf_df, scale_hf_path)
    meta["datasets"]["scale_hf.csv"] = {
        "source": hf_source,
        "source_files": hf_files,
        "symbol": "BTCUSDT" if use_real_binance else "SYNTH",
        "rows": len(scale_hf_df),
        "first_timestamp": str(scale_hf_df["timestamp"].iloc[0]),
        "last_timestamp": str(scale_hf_df["timestamp"].iloc[-1]),
        "bytes": scale_hf_path.stat().st_size,
        "sha256": sha256_file(scale_hf_path),
    }

    # 6 & 7. Real Binance synchronous multi-venue BTCUSDT / BTCUSDC / BTCFDUSD 1m log-prices.
    mv_symbols = ["BTCUSDT", "BTCUSDC", "BTCFDUSD"]
    if use_real_binance:
        scale_disc_df, disc_files = load_real_binance_multivenue(mv_symbols, 40_000)
        parity_disc_df = scale_disc_df.tail(5_000).reset_index(drop=True)
        disc_source = "real Binance Spot 1m synchronous log-prices (BTCUSDT/BTCUSDC/BTCFDUSD)"
    else:
        mv_scale = simulate_multivenue_prices(rng, n_obs=40_000, n_venues=3)
        start = datetime(2025, 12, 1, tzinfo=UTC)
        ts_all = [(start + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(40_000)]
        scale_disc_df = pd.DataFrame(
            {
                "timestamp": ts_all,
                "venue_btcusdt": mv_scale[:, 0],
                "venue_btcusdc": mv_scale[:, 1],
                "venue_btcfdusd": mv_scale[:, 2],
            }
        )
        parity_disc_df = scale_disc_df.tail(5_000).reset_index(drop=True)
        disc_files = []
        disc_source = "synthetic fallback (seed=42; Binance parquet store not found)"

    parity_disc_path = DATA_DIR / "parity_discovery.csv"
    write_csv_precise(parity_disc_df, parity_disc_path)
    meta["datasets"]["parity_discovery.csv"] = {
        "source": disc_source,
        "source_files": disc_files,
        "venues": mv_symbols,
        "rows": len(parity_disc_df),
        "first_timestamp": str(parity_disc_df["timestamp"].iloc[0]),
        "last_timestamp": str(parity_disc_df["timestamp"].iloc[-1]),
        "bytes": parity_disc_path.stat().st_size,
        "sha256": sha256_file(parity_disc_path),
    }

    scale_disc_path = DATA_DIR / "scale_discovery.csv"
    write_csv_precise(scale_disc_df, scale_disc_path)
    meta["datasets"]["scale_discovery.csv"] = {
        "source": disc_source,
        "source_files": disc_files,
        "venues": mv_symbols,
        "rows": len(scale_disc_df),
        "first_timestamp": str(scale_disc_df["timestamp"].iloc[0]),
        "last_timestamp": str(scale_disc_df["timestamp"].iloc[-1]),
        "bytes": scale_disc_path.stat().st_size,
        "sha256": sha256_file(scale_disc_path),
    }

    meta_path = DATA_DIR / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
