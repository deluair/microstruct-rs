#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference & benchmark oracle for microstruct-rs.

Implements all five estimator families independently from the Rust crate using
idiomatic NumPy, SciPy, and Pandas:
  1. EKOP (1996) / Yan & Zhang (2012) PIN MLE with Lin & Ke (2011) log-sum-exp
     factorization, 125-point moment-matched grid, analytical gradient, and
     Louis (1982) observed Hessian delta-method standard errors.
  2. ELO (2012) VPIN bulk-volume classification (Normal, Student-t df=0.25, and
     exact exchange taker-buy volume) with proportional volume bucketing.
  3. Roll (1984), Corwin & Schultz (2012), Abdi & Ranaldo (2017), and
     Amihud (2002) liquidity estimators (single-asset and multi-asset panel).
  4. Hasbrouck (1995) upper/lower/mid/mean Information Shares, Gonzalo & Granger
     (1995) Permanent-Transitory Component Shares, and Lien & Shrestha (2009)
     Modified Information Shares via cointegrated VECM with BIC lag selection.
  5. BNHLS (2008/2009) Parzen/Bartlett Realized Kernel (optimal plug-in & fixed
     bandwidth) and BNS (2004/2006) Bipower Variation / Tri-Power Quarticity /
     Huang-Tauchen (2005) jump tests.

Writes JSON results to benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "python_results.json"

SQRT2_PLUS_1 = math.sqrt(2.0) + 1.0
CS_VOL_DENOM = math.sqrt(8.0 * math.log(2.0))
C_STAR_PARZEN = (80_640.0 / 151.0) ** 0.2
BNS_THETA = (math.pi * math.pi) / 4.0 + math.pi - 5.0
MU_4_3 = (2.0 ** (2.0 / 3.0)) * math.exp(float(special.gammaln(7.0 / 6.0))) / math.sqrt(math.pi)
YZ_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)


def peak_rss_mb() -> float:
    """Returns process peak RSS in MiB (Linux ru_maxrss is KiB; macOS is bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def summary_stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# 1. Liquidity & Spreads: Roll, Corwin-Schultz, Abdi-Ranaldo, Amihud
# ---------------------------------------------------------------------------


def estimate_roll(closes: np.ndarray, biased: bool = False) -> dict[str, float]:
    returns = np.diff(np.log(closes))
    t_ret = returns.size
    n_pairs = t_ret - 1
    if not biased:
        m1 = float(np.mean(returns[1:]))
        m0 = float(np.mean(returns[:-1]))
        cov = float(np.dot(returns[1:] - m1, returns[:-1] - m0) / (n_pairs - 1))
    else:
        m = float(np.mean(returns))
        cov = float(np.dot(returns[1:] - m, returns[:-1] - m) / t_ret)
    spread = 2.0 * math.sqrt(-cov) if cov < 0.0 else 0.0
    if cov < 0.0:
        harris = 2.0 * math.sqrt(-cov)
    elif cov > 0.0:
        harris = -2.0 * math.sqrt(cov)
    else:
        harris = 0.0
    return {
        "spread": spread,
        "harris_signed": harris,
        "autocov": cov,
        "n_return_pairs": n_pairs,
    }


def estimate_corwin_schultz(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    overnight: str = "additive",
) -> dict[str, float]:
    log_hl = np.log(highs / lows)
    hl_sq = log_hl * log_hl
    beta = hl_sq[:-1] + hl_sq[1:]

    h_t = highs[1:]
    l_t = lows[1:]
    c_prev = closes[:-1]
    if overnight == "none":
        h_star = h_t
        l_star = l_t
    elif overnight == "additive":
        gap_up = l_t > c_prev
        gap_dn = h_t < c_prev
        h_star = np.where(gap_up, h_t - (l_t - c_prev), np.where(gap_dn, c_prev, h_t))
        l_star = np.where(gap_up, c_prev, np.where(gap_dn, l_t + (c_prev - h_t), l_t))
    elif overnight == "multiplicative":
        gap_up = l_t > c_prev
        gap_dn = h_t < c_prev
        h_star = np.where(gap_up, h_t * (c_prev / l_t), np.where(gap_dn, c_prev, h_t))
        l_star = np.where(gap_up, c_prev, np.where(gap_dn, l_t * (c_prev / h_t), l_t))
    else:
        raise ValueError(f"Unknown overnight adjustment: {overnight}")

    h2 = np.maximum(highs[:-1], h_star)
    l2 = np.minimum(lows[:-1], l_star)
    log_hl2 = np.log(h2 / l2)
    gamma = log_hl2 * log_hl2

    sqrt_beta = np.sqrt(beta)
    sqrt_gamma = np.sqrt(gamma)
    alpha = SQRT2_PLUS_1 * (sqrt_beta - sqrt_gamma)
    s_raw = 2.0 * np.tanh(0.5 * alpha)
    s_trunc = np.maximum(0.0, s_raw)
    vol = np.maximum(0.0, SQRT2_PLUS_1 * (np.sqrt(2.0 * gamma) - sqrt_beta) / CS_VOL_DENOM)
    return {
        "mean_spread": float(np.mean(s_trunc)),
        "mean_untruncated": float(np.mean(s_raw)),
        "mean_vol": float(np.mean(vol)),
        "frac_neg": float(np.mean(s_raw < 0.0)),
    }


def estimate_abdi_ranaldo(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray
) -> dict[str, float]:
    eta = 0.5 * (np.log(highs) + np.log(lows))
    c = np.log(closes)
    v = 4.0 * (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    daily_s = np.sqrt(np.maximum(0.0, v))
    mean_v = float(np.mean(v))
    return {
        "spread_two_day": float(np.mean(daily_s)),
        "spread_pooled": math.sqrt(max(0.0, mean_v)),
        "mean_var_proxy": mean_v,
        "frac_neg": float(np.mean(v < 0.0)),
    }


def estimate_amihud(
    closes: np.ndarray, volumes: np.ndarray, scale: float = 1e6
) -> dict[str, Any]:
    r = np.diff(closes) / closes[:-1]
    dvol = closes[1:] * volumes[1:]
    mask = dvol > 0.0
    n_zero = int(np.sum(~mask))
    ratios = np.abs(r[mask]) / dvol[mask]
    raw = float(np.mean(ratios))
    scaled = scale * ratios
    return {
        "illiq": scale * raw,
        "raw": raw,
        "median": float(np.median(scaled)),
        "n_valid_days": int(ratios.size),
        "n_zero_volume_days": n_zero,
    }


def run_single_liquidity(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    parity_mode: bool,
) -> dict[str, Any]:
    roll = estimate_roll(closes, biased=False)
    cs = estimate_corwin_schultz(highs, lows, closes, overnight="additive")
    ar = estimate_abdi_ranaldo(highs, lows, closes)
    out: dict[str, Any] = {
        "n_obs": int(closes.size),
        "roll_spread": roll["spread"],
        "roll_harris_signed": roll["harris_signed"],
        "roll_autocov": roll["autocov"],
        "corwin_schultz_spread": cs["mean_spread"],
        "corwin_schultz_untruncated": cs["mean_untruncated"],
        "corwin_schultz_vol": cs["mean_vol"],
        "corwin_schultz_frac_neg": cs["frac_neg"],
        "abdi_ranaldo_two_day": ar["spread_two_day"],
        "abdi_ranaldo_pooled": ar["spread_pooled"],
        "abdi_ranaldo_mean_var_proxy": ar["mean_var_proxy"],
        "abdi_ranaldo_frac_neg": ar["frac_neg"],
    }
    if parity_mode:
        roll_b = estimate_roll(closes, biased=True)
        cs_none = estimate_corwin_schultz(highs, lows, closes, overnight="none")
        out["roll_spread_biased"] = roll_b["spread"]
        out["roll_autocov_biased"] = roll_b["autocov"]
        out["corwin_schultz_no_overnight"] = cs_none["mean_spread"]
    if np.sum(np.maximum(volumes, 0.0)) > 0.0:
        am = estimate_amihud(closes, volumes)
        out["amihud_illiq"] = am["illiq"]
        out["amihud_raw"] = am["raw"]
        out["amihud_median"] = am["median"]
        out["amihud_valid_days"] = am["n_valid_days"]
        out["amihud_zero_volume_days"] = am["n_zero_volume_days"]
    return out


def run_panel_liquidity(
    assets: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    include_details: bool,
) -> dict[str, Any]:
    # Preserve order of first appearance (fast vectorized boundary split for sorted panels).
    order: list[str] = []
    if assets.size > 0:
        changes = np.flatnonzero(assets[1:] != assets[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [assets.size]))
        labels = assets[starts]
        if labels.size == len(np.unique(labels)):
            groups = [(str(lbl), slice(int(s), int(e))) for lbl, s, e in zip(labels, starts, ends)]
        else:
            idx_map: dict[str, list[int]] = {}
            for i, a in enumerate(assets):
                idx_map.setdefault(str(a), []).append(i)
            groups = [(lbl, np.asarray(idxs, dtype=np.int64)) for lbl, idxs in idx_map.items()]
    else:
        groups = []

    roll_vals: list[float] = []
    cs_vals: list[float] = []
    ar2_vals: list[float] = []
    arp_vals: list[float] = []
    am_vals: list[float] = []
    details: list[dict[str, Any]] = []

    for sym, idx in groups:
        order.append(sym)
        h = highs[idx]
        l = lows[idx]
        c = closes[idx]
        v = volumes[idx]
        roll = estimate_roll(c, biased=False)
        cs = estimate_corwin_schultz(h, l, c, overnight="additive")
        ar = estimate_abdi_ranaldo(h, l, c)
        am = estimate_amihud(c, v)
        roll_vals.append(roll["spread"])
        cs_vals.append(cs["mean_spread"])
        ar2_vals.append(ar["spread_two_day"])
        arp_vals.append(ar["spread_pooled"])
        am_vals.append(am["illiq"])
        if include_details:
            details.append(
                {
                    "asset": sym,
                    "n_days": int(c.size),
                    "roll_spread": roll["spread"],
                    "roll_harris_signed": roll["harris_signed"],
                    "roll_autocov": roll["autocov"],
                    "corwin_schultz_spread": cs["mean_spread"],
                    "corwin_schultz_untruncated": cs["mean_untruncated"],
                    "corwin_schultz_vol": cs["mean_vol"],
                    "abdi_ranaldo_two_day": ar["spread_two_day"],
                    "abdi_ranaldo_pooled": ar["spread_pooled"],
                    "abdi_ranaldo_mean_var_proxy": ar["mean_var_proxy"],
                    "amihud_illiq": am["illiq"],
                    "amihud_median": am["median"],
                    "amihud_valid_days": am["n_valid_days"],
                }
            )

    out: dict[str, Any] = {
        "n_assets": len(groups),
        "roll_spread_summary": summary_stats(roll_vals),
        "corwin_schultz_summary": summary_stats(cs_vals),
        "abdi_ranaldo_two_day_summary": summary_stats(ar2_vals),
        "abdi_ranaldo_pooled_summary": summary_stats(arp_vals),
        "amihud_illiq_summary": summary_stats(am_vals),
    }
    if include_details:
        out["assets"] = details
    return out


# ---------------------------------------------------------------------------
# 2. High-Frequency Realized Kernel & Bipower Variation
# ---------------------------------------------------------------------------


def kernel_weight(kernel: str, x: np.ndarray | float) -> np.ndarray:
    ax = np.abs(np.asarray(x, dtype=np.float64))
    if kernel == "parzen":
        d = 1.0 - ax
        w = np.where(
            ax <= 0.5,
            1.0 - 6.0 * ax * ax + 6.0 * ax * ax * ax,
            np.where(ax < 1.0, 2.0 * d * d * d, 0.0),
        )
        return w
    if kernel == "bartlett":
        return np.where(ax < 1.0, 1.0 - ax, 0.0)
    if kernel == "cubic":
        return np.where(ax < 1.0, 1.0 - 3.0 * ax * ax + 2.0 * ax * ax * ax, 0.0)
    if kernel == "th2":
        return np.where(ax < 1.0, np.sin(0.5 * math.pi * (1.0 - ax) ** 2) ** 2, 0.0)
    raise ValueError(f"Unknown kernel: {kernel}")


def estimate_realized_kernel(
    log_prices: np.ndarray,
    kernel: str = "parzen",
    fixed_bandwidth: float | None = None,
) -> dict[str, Any]:
    returns = np.diff(log_prices)
    n = returns.size
    rv = float(np.dot(returns, returns))

    if fixed_bandwidth is not None:
        bw = float(fixed_bandwidth)
        omega_sq = None
        iv_est = None
        xi_sq = None
    else:
        omega_sq = rv / (2.0 * n)
        step_s = max(1, min(20, n // 20))
        sparse_rvs = []
        for offset in range(step_s):
            sub = log_prices[offset::step_s]
            if sub.size >= 2:
                d = np.diff(sub)
                sparse_rvs.append(float(np.dot(d, d)))
        iv_est = float(np.mean(sparse_rvs)) if sparse_rvs else rv
        if iv_est <= 0.0 or omega_sq <= 0.0:
            xi_sq = 0.0
            h_raw = 0.0
        else:
            xi_sq = omega_sq / iv_est
            h_raw = C_STAR_PARZEN * (xi_sq**0.4) * (n**0.6)
        cap = float(min(n // 2, max(0, n - 1)))
        bw = max(0.0, min(cap, h_raw))

    if bw <= 0.0 or n <= 1:
        max_lag = 0
        rk = rv
    else:
        max_lag = min(n - 1, max(0, math.ceil(bw + 1.0) - 1))
        lags = np.arange(1, max_lag + 1, dtype=np.float64)
        weights = kernel_weight(kernel, lags / (bw + 1.0))
        weighted_sum = 0.0
        for h_idx, w in enumerate(weights, start=1):
            if w != 0.0:
                weighted_sum += 2.0 * float(w) * float(np.dot(returns[h_idx:], returns[:-h_idx]))
        rk = rv + weighted_sum
        if kernel in ("parzen", "bartlett") and -1e-13 * max(rv, 1e-30) < rk < 0.0:
            rk = 0.0

    return {
        "n_returns": n,
        "realized_variance": rv,
        "realized_kernel": rk,
        "bandwidth": bw,
        "max_lag_used": max_lag,
        "noise_variance_est": omega_sq,
        "preliminary_iv_est": iv_est,
        "xi_squared": xi_sq,
    }


def estimate_bipower(returns: np.ndarray) -> dict[str, Any]:
    n = returns.size
    nf = float(n)
    rv = float(np.dot(returns, returns))
    abs_r = np.abs(returns)
    bv = 0.5 * math.pi * (nf / (nf - 1.0)) * float(np.dot(abs_r[1:], abs_r[:-1]))
    bv_stag = 0.5 * math.pi * (nf / (nf - 2.0)) * float(np.dot(abs_r[2:], abs_r[:-2]))
    a43 = abs_r ** (4.0 / 3.0)
    tpq_raw = float(np.sum(a43[2:] * a43[1:-1] * a43[:-2]))
    tpq = nf * (MU_4_3**-3) * (nf / (nf - 2.0)) * tpq_raw
    jump_var = max(0.0, rv - bv)
    cont_var = rv - jump_var
    rel_jump = (rv - bv) / rv if rv > 0.0 else 0.0
    z_lin = (rv - bv) / math.sqrt((BNS_THETA / nf) * tpq) if tpq > 0.0 else None
    if rv > 0.0 and bv > 0.0:
        ratio_iq = max(1.0, tpq / (bv * bv))
        denom = math.sqrt((BNS_THETA / nf) * ratio_iq)
        z_ratio = ((rv - bv) / rv) / denom
        z_log = (math.log(rv) - math.log(bv)) / denom
        p_val = 0.5 * float(special.erfc(z_ratio / math.sqrt(2.0)))
    else:
        z_ratio = None
        z_log = None
        p_val = None
    return {
        "bipower_variation": bv,
        "staggered_bipower_variation": bv_stag,
        "tri_power_quarticity": tpq,
        "jump_variation": jump_var,
        "continuous_variation": cont_var,
        "relative_jump": rel_jump,
        "z_linear": z_lin,
        "z_ratio": z_ratio,
        "z_log_ratio": z_log,
        "p_value_ratio": p_val,
    }


def run_volatility_suite(log_prices: np.ndarray, parity_mode: bool) -> dict[str, Any]:
    rk = estimate_realized_kernel(log_prices, kernel="parzen", fixed_bandwidth=None)
    returns = np.diff(log_prices)
    bp = estimate_bipower(returns)
    out = dict(rk)
    out.update(bp)
    if parity_mode:
        out["lag1_autocovariance"] = float(np.dot(returns[1:], returns[:-1]))
        out["parzen_rk_h10"] = estimate_realized_kernel(log_prices, "parzen", 10.0)["realized_kernel"]
        out["bartlett_rk_h10"] = estimate_realized_kernel(log_prices, "bartlett", 10.0)["realized_kernel"]
    return out


# ---------------------------------------------------------------------------
# 3. VPIN: ELO (2012) Bulk Volume Classification & Exact Taker-Buy Volume
# ---------------------------------------------------------------------------


def _fenwick_expanding_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = values.size
    sorted_all = np.sort(values)
    cdf_full = np.searchsorted(sorted_all, values, side="right") / float(n)
    unique_vals = np.unique(sorted_all)
    ranks = np.searchsorted(unique_vals, values, side="left") + 1
    m = unique_vals.size
    bit = [0] * (m + 1)
    cdf_exp = np.empty(n, dtype=np.float64)
    for idx, r in enumerate(ranks):
        j = int(r)
        while j <= m:
            bit[j] += 1
            j += j & -j
        s = 0
        j = int(r)
        while j > 0:
            s += bit[j]
            j -= j & -j
        cdf_exp[idx] = s / float(idx + 1)
    return cdf_full, cdf_exp


def _bucket_and_vpin(
    volumes: np.ndarray,
    buy_fracs: np.ndarray,
    bucket_volume: float,
    window_buckets: int,
) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    tol = 1e-12 * bucket_volume
    ois: list[float] = []
    curr_buy = 0.0
    curr_sell = 0.0
    curr_vol = 0.0

    # Sequential volume-clock state machine (inherently serial across bars).
    for total, bf in zip(volumes.tolist(), buy_fracs.tolist()):
        if total <= 0.0:
            continue
        sf = 1.0 - bf
        rem = total
        while rem > 0.0:
            need = bucket_volume - curr_vol
            if rem < need - tol:
                curr_buy += rem * bf
                curr_sell += rem * sf
                curr_vol += rem
                break
            exact_match = abs(rem - need) <= tol
            take = rem if exact_match else need
            b_final = curr_buy + take * bf
            s_final = curr_sell + take * sf
            ois.append(abs(b_final - s_final))
            curr_buy = 0.0
            curr_sell = 0.0
            curr_vol = 0.0
            if exact_match:
                break
            rem -= need

    k = len(ois)
    oi_arr = np.asarray(ois, dtype=np.float64)
    denom = float(window_buckets) * bucket_volume
    csum = np.concatenate(([0.0], np.cumsum(oi_arr)))
    vpins = np.clip((csum[window_buckets:] - csum[:-window_buckets]) / denom, 0.0, 1.0)
    cdf_full, cdf_exp = _fenwick_expanding_cdf(vpins)
    return k, curr_vol, vpins, cdf_full, cdf_exp


def run_vpin_suite(
    closes: np.ndarray,
    volumes: np.ndarray,
    taker_buy: np.ndarray | None,
    parity_mode: bool,
) -> dict[str, Any]:
    total_vol = float(np.sum(np.maximum(volumes, 0.0)))
    bucket_volume = max(total_vol / 200.0, 1e-6)
    est_buckets = math.floor(total_vol / bucket_volume)
    window_buckets = max(1, min(est_buckets, 50))

    dps = np.diff(closes)
    sigma_dp = float(np.std(dps, ddof=1))
    z = dps / sigma_dp
    p_norm = 0.5 * special.erfc(-z / math.sqrt(2.0))
    k, trailing, vpins, cdf_full, cdf_exp = _bucket_and_vpin(
        volumes[1:], p_norm, bucket_volume, window_buckets
    )
    out: dict[str, Any] = {
        "bucket_volume": bucket_volume,
        "window_buckets": window_buckets,
        "sigma_dp": sigma_dp,
        "n_bars_processed": int(closes.size),
        "n_buckets_completed": k,
        "trailing_volume_discarded": trailing,
        "n_vpin_obs": int(vpins.size),
        "mean_vpin": float(np.mean(vpins)),
        "std_vpin": float(np.std(vpins, ddof=1)) if vpins.size >= 2 else 0.0,
        "min_vpin": float(np.min(vpins)),
        "max_vpin": float(np.max(vpins)),
        "first_vpin": float(vpins[0]),
        "last_vpin": float(vpins[-1]),
        "last_cdf_full": float(cdf_full[-1]),
        "last_cdf_expanding": float(cdf_exp[-1]),
    }
    if parity_mode:
        p_t = stats.t.cdf(z, df=0.25)
        _, _, vt, _, _ = _bucket_and_vpin(volumes[1:], p_t, bucket_volume, window_buckets)
        out["student_t_df025_mean_vpin"] = float(np.mean(vt))
        out["student_t_df025_max_vpin"] = float(np.max(vt))
    if taker_buy is not None:
        tb = np.minimum(taker_buy, volumes)
        with np.errstate(divide="ignore", invalid="ignore"):
            bf_ex = np.where(volumes > 0.0, tb / volumes, 0.0)
        _, _, vex, _, _ = _bucket_and_vpin(volumes, bf_ex, bucket_volume, window_buckets)
        out["exact_taker_mean_vpin"] = float(np.mean(vex))
        out["exact_taker_max_vpin"] = float(np.max(vex))
    return out


# ---------------------------------------------------------------------------
# 4. PIN MLE: EKOP (1996) / Yan & Zhang (2012) / Lin & Ke (2011)
# ---------------------------------------------------------------------------


def _sigmoid(u: float) -> float:
    if u >= 0.0:
        return 1.0 / (1.0 + math.exp(-u))
    e = math.exp(u)
    return e / (1.0 + e)


def _log_sigmoid(u: float) -> float:
    if u >= 0.0:
        return -math.log1p(math.exp(-u))
    return u - math.log1p(math.exp(u))


def _logit(p: float) -> float:
    pc = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(pc / (1.0 - pc))


def _pin_neg_ll_and_grad_u(
    u: np.ndarray,
    buys: np.ndarray,
    sells: np.ndarray,
    ln_buys: np.ndarray | None = None,
    ln_sells: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    u0, u1, u2, u3, u4 = float(u[0]), float(u[1]), float(u[2]), float(u[3]), float(u[4])
    if (
        abs(u0) > 40.0
        or abs(u1) > 40.0
        or u2 > 35.0
        or u2 < -40.0
        or u3 > 35.0
        or u3 < -40.0
        or u4 > 35.0
        or u4 < -40.0
    ):
        return 1e300, np.zeros(5, dtype=np.float64)

    alpha = _sigmoid(u0)
    delta = _sigmoid(u1)
    one_m_delta = _sigmoid(-u1)
    ln_a = _log_sigmoid(u0)
    ln_1m_a = _log_sigmoid(-u0)
    ln_d = _log_sigmoid(u1)
    ln_1m_d = _log_sigmoid(-u1)

    mu = math.exp(u2)
    eps_b = math.exp(u3)
    eps_s = math.exp(u4)

    phi_b = math.log1p(mu / eps_b)
    phi_s = math.log1p(mu / eps_s)
    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    ln_mu_eb = math.log(mu_eb)
    ln_mu_es = math.log(mu_es)

    bp = buys * phi_b
    sp = sells * phi_s
    a0 = ln_1m_a - bp - sp
    a1 = (ln_a + ln_d - mu) - bp
    a2 = (ln_a + ln_1m_d - mu) - sp

    m = np.maximum(np.maximum(a0, a1), a2)
    e0 = np.exp(a0 - m)
    e1 = np.exp(a1 - m)
    e2 = np.exp(a2 - m)
    esum = e0 + e1 + e2
    lse = m + np.log(esum)
    inv_esum = 1.0 / esum
    r0 = e0 * inv_esum
    r1 = e1 * inv_esum
    r2 = e2 * inv_esum

    if ln_buys is not None and ln_sells is not None:
        ll = float(
            np.sum(
                (buys * (ln_mu_eb - ln_buys) + (buys - eps_b))
                + (sells * (ln_mu_es - ln_sells) + (sells - eps_s))
                + lse
            )
        )
    else:
        ll = float(np.sum((-eps_b - eps_s) + buys * ln_mu_eb + sells * ln_mu_es + lse))
    g0 = float(np.sum((r1 + r2) - alpha))
    g1 = float(np.sum(one_m_delta * r1 - delta * r2))
    g2 = float(
        np.sum(
            r1 * ((mu / mu_es) * sells - mu) + r2 * ((mu / mu_eb) * buys - mu)
        )
    )
    g3 = float(np.sum((r0 + r1) * (buys - eps_b) + r2 * ((eps_b / mu_eb) * buys - eps_b)))
    g4 = float(np.sum((r0 + r2) * (sells - eps_s) + r1 * ((eps_s / mu_es) * sells - eps_s)))
    return -ll, np.array([-g0, -g1, -g2, -g3, -g4], dtype=np.float64)


def _pin_observed_hessian_and_se(
    buys: np.ndarray, sells: np.ndarray, params: tuple[float, float, float, float, float]
) -> tuple[float | None, list[float] | None]:
    alpha, delta, mu, eps_b, eps_s = params
    if alpha <= 0.0 or alpha >= 1.0 or delta <= 0.0 or delta >= 1.0:
        return None, None

    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    phi_b = math.log1p(mu / eps_b)
    phi_s = math.log1p(mu / eps_s)
    a0 = math.log1p(-alpha) - buys * phi_b - sells * phi_s
    a1 = math.log(alpha) + math.log(delta) - mu - buys * phi_b
    a2 = math.log(alpha) + math.log1p(-delta) - mu - sells * phi_s
    m = np.maximum(np.maximum(a0, a1), a2)
    e0 = np.exp(a0 - m)
    e1 = np.exp(a1 - m)
    e2 = np.exp(a2 - m)
    inv_esum = 1.0 / (e0 + e1 + e2)
    r0 = e0 * inv_esum
    r1 = e1 * inv_esum
    r2 = e2 * inv_esum

    inv_a = 1.0 / alpha
    inv_1ma = 1.0 / (1.0 - alpha)
    inv_d = 1.0 / delta
    inv_1md = 1.0 / (1.0 - delta)

    h = np.zeros((5, 5), dtype=np.float64)
    h[0, 0] = float(np.sum(-r0 * inv_1ma * inv_1ma - (r1 + r2) * inv_a * inv_a))
    h[1, 1] = float(np.sum(-r1 * inv_d * inv_d - r2 * inv_1md * inv_1md))
    h_mu_eb = float(np.sum(-r2 * buys / (mu_eb * mu_eb)))
    h_mu_es = float(np.sum(-r1 * sells / (mu_es * mu_es)))
    h[2, 2] = h_mu_eb + h_mu_es
    h[2, 3] = h[3, 2] = h_mu_eb
    h[2, 4] = h[4, 2] = h_mu_es
    h[3, 3] = float(np.sum(-(r0 + r1) * buys / (eps_b * eps_b) - r2 * buys / (mu_eb * mu_eb)))
    h[4, 4] = float(np.sum(-(r0 + r2) * sells / (eps_s * eps_s) - r1 * sells / (mu_es * mu_es)))

    b_eb = buys / eps_b - 1.0
    s_es = sells / eps_s - 1.0
    b_mueb = buys / mu_eb - 1.0
    s_mues = sells / mu_es - 1.0

    t_len = buys.size
    g0 = np.column_stack([np.full(t_len, -inv_1ma), np.zeros(t_len), np.zeros(t_len), b_eb, s_es])
    g1 = np.column_stack([np.full(t_len, inv_a), np.full(t_len, inv_d), s_mues, b_eb, s_mues])
    g2 = np.column_stack([np.full(t_len, inv_a), np.full(t_len, -inv_1md), b_mueb, b_mueb, s_es])
    g_bar = r0[:, None] * g0 + r1[:, None] * g1 + r2[:, None] * g2

    for rk, gk in ((r0, g0), (r1, g1), (r2, g2)):
        diff = gk - g_bar
        h += (rk[:, None] * diff).T @ diff

    h = 0.5 * (h + h.T)
    info = -h
    try:
        np.linalg.cholesky(info)
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return None, None
    diag = np.diag(cov)
    if not np.all(np.isfinite(diag)) or np.any(diag < 0.0):
        return None, None
    se_params = [float(math.sqrt(v)) for v in diag]
    d = alpha * mu + eps_b + eps_s
    d2 = d * d
    eps_sum = eps_b + eps_s
    am = alpha * mu
    grad_pin = np.array(
        [mu * eps_sum / d2, 0.0, alpha * eps_sum / d2, -am / d2, -am / d2], dtype=np.float64
    )
    var_pin = float(grad_pin @ cov @ grad_pin)
    se_pin = float(math.sqrt(var_pin)) if math.isfinite(var_pin) and var_pin >= 0.0 else None
    return se_pin, se_params


def _pin_neg_hessian_u_exact(u: np.ndarray, buys: np.ndarray, sells: np.ndarray) -> np.ndarray | None:
    u0, u1, u2, u3, u4 = float(u[0]), float(u[1]), float(u[2]), float(u[3]), float(u[4])
    if abs(u0) > 35.0 or abs(u1) > 35.0 or u2 > 35.0 or u2 < -40.0 or u3 > 35.0 or u3 < -40.0 or u4 > 35.0 or u4 < -40.0:
        return None
    alpha = _sigmoid(u0)
    one_m_alpha = _sigmoid(-u0)
    delta = _sigmoid(u1)
    one_m_delta = _sigmoid(-u1)
    mu = math.exp(u2)
    eps_b = math.exp(u3)
    eps_s = math.exp(u4)
    if alpha <= 0.0 or one_m_alpha <= 0.0 or delta <= 0.0 or one_m_delta <= 0.0 or mu <= 0.0 or eps_b <= 0.0 or eps_s <= 0.0:
        return None
    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    phi_b = math.log1p(mu / eps_b)
    phi_s = math.log1p(mu / eps_s)
    ln_a = _log_sigmoid(u0)
    ln_1ma = _log_sigmoid(-u0)
    ln_d = _log_sigmoid(u1)
    ln_1md = _log_sigmoid(-u1)
    a0 = ln_1ma - buys * phi_b - sells * phi_s
    a1 = ln_a + ln_d - mu - buys * phi_b
    a2 = ln_a + ln_1md - mu - sells * phi_s
    m = np.maximum(np.maximum(a0, a1), a2)
    e0 = np.exp(a0 - m)
    e1 = np.exp(a1 - m)
    e2 = np.exp(a2 - m)
    inv_esum = 1.0 / (e0 + e1 + e2)
    r0 = e0 * inv_esum
    r1 = e1 * inv_esum
    r2 = e2 * inv_esum

    inv_a = 1.0 / alpha
    inv_1ma = 1.0 / one_m_alpha
    inv_d = 1.0 / delta
    inv_1md = 1.0 / one_m_delta
    b_eb = buys / eps_b - 1.0
    s_es = sells / eps_s - 1.0
    b_mueb = buys / mu_eb - 1.0
    s_mues = sells / mu_es - 1.0

    g_th = np.array(
        [
            float(np.sum((r1 + r2) * inv_a - r0 * inv_1ma)),
            float(np.sum(r1 * inv_d - r2 * inv_1md)),
            float(np.sum(r1 * s_mues + r2 * b_mueb)),
            float(np.sum((r0 + r1) * b_eb + r2 * b_mueb)),
            float(np.sum((r0 + r2) * s_es + r1 * s_mues)),
        ],
        dtype=np.float64,
    )
    h_th = np.zeros((5, 5), dtype=np.float64)
    h_th[0, 0] = float(np.sum(-r0 * inv_1ma * inv_1ma - (r1 + r2) * inv_a * inv_a))
    h_th[1, 1] = float(np.sum(-r1 * inv_d * inv_d - r2 * inv_1md * inv_1md))
    h_mu_eb = float(np.sum(-r2 * buys / (mu_eb * mu_eb)))
    h_mu_es = float(np.sum(-r1 * sells / (mu_es * mu_es)))
    h_th[2, 2] = h_mu_eb + h_mu_es
    h_th[2, 3] = h_th[3, 2] = h_mu_eb
    h_th[2, 4] = h_th[4, 2] = h_mu_es
    h_th[3, 3] = float(np.sum(-(r0 + r1) * buys / (eps_b * eps_b))) + h_mu_eb
    h_th[4, 4] = float(np.sum(-(r0 + r2) * sells / (eps_s * eps_s))) + h_mu_es

    t_len = buys.size
    g0 = np.column_stack([np.full(t_len, -inv_1ma), np.zeros(t_len), np.zeros(t_len), b_eb, s_es])
    g1 = np.column_stack([np.full(t_len, inv_a), np.full(t_len, inv_d), s_mues, b_eb, s_mues])
    g2 = np.column_stack([np.full(t_len, inv_a), np.full(t_len, -inv_1md), b_mueb, b_mueb, s_es])
    g_bar = r0[:, None] * g0 + r1[:, None] * g1 + r2[:, None] * g2
    for rk, gk in ((r0, g0), (r1, g1), (r2, g2)):
        diff = gk - g_bar
        h_th += (rk[:, None] * diff).T @ diff

    d1 = np.array([alpha * one_m_alpha, delta * one_m_delta, mu, eps_b, eps_s], dtype=np.float64)
    d2 = np.array(
        [
            alpha * one_m_alpha * (one_m_alpha - alpha),
            delta * one_m_delta * (one_m_delta - delta),
            mu,
            eps_b,
            eps_s,
        ],
        dtype=np.float64,
    )
    h_u = -(h_th * np.outer(d1, d1) + np.diag(g_th * d2))
    return 0.5 * (h_u + h_u.T)


def _newton_polish_pin_u(
    u_init: np.ndarray,
    buys: np.ndarray,
    sells: np.ndarray,
    ln_buys: np.ndarray,
    ln_sells: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    u = u_init.copy()
    f_val, g = _pin_neg_ll_and_grad_u(u, buys, sells, ln_buys, ln_sells)
    alpha0 = _sigmoid(float(u[0]))
    delta0 = _sigmoid(float(u[1]))
    mu0 = math.exp(float(u[2]))
    if (
        alpha0 <= 1e-8
        or alpha0 >= 1.0 - 1e-8
        or delta0 <= 1e-8
        or delta0 >= 1.0 - 1e-8
        or mu0 <= 1e-8
    ):
        return u, f_val, 0

    g_norm = float(np.linalg.norm(g))
    iters = 0
    for _ in range(15):
        if float(np.max(np.abs(g))) <= 1e-11:
            break
        h_u = _pin_neg_hessian_u_exact(u, buys, sells)
        if h_u is None:
            break
        step = None
        for lam in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
            try:
                l_chol = np.linalg.cholesky(h_u + lam * np.eye(5))
                y = np.linalg.solve(l_chol, -g)
                step = np.linalg.solve(l_chol.T, y)
                break
            except np.linalg.LinAlgError:
                continue
        if step is None:
            break
        alpha_ls = 1.0
        accepted = False
        f_scale = max(1.0, abs(f_val))
        for _ls in range(20):
            u_try = u + alpha_ls * step
            f_try, g_try = _pin_neg_ll_and_grad_u(u_try, buys, sells, ln_buys, ln_sells)
            g_try_norm = float(np.linalg.norm(g_try))
            improved_f = f_try < f_val - 1e-12 * f_scale
            improved_g = g_try_norm < g_norm and f_try <= f_val + 1e-11 * f_scale
            if math.isfinite(f_try) and math.isfinite(g_try_norm) and (improved_f or improved_g):
                u, f_val, g, g_norm = u_try, f_try, g_try, g_try_norm
                iters += 1
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted:
            break
    return u, f_val, iters


def _stirling_minus_gammaln_p1(k: np.ndarray) -> np.ndarray:
    """Computes (k * ln(k) - k) - ln Gamma(k + 1) without O(k ln k) cancellation."""
    out = np.zeros_like(k, dtype=np.float64)
    small = (k > 0.0) & (k < 50.0)
    large = k >= 50.0
    if np.any(small):
        ks = k[small]
        out[small] = (ks * np.log(ks) - ks) - special.gammaln(ks + 1.0)
    if np.any(large):
        kl = k[large]
        inv_k = 1.0 / kl
        inv_k2 = inv_k * inv_k
        series = inv_k * (
            1.0 / 12.0
            + inv_k2 * (-1.0 / 360.0 + inv_k2 * (1.0 / 1260.0 - inv_k2 / 1680.0))
        )
        out[large] = -(0.5 * np.log(2.0 * math.pi * kl) + series)
    return out


def estimate_pin_single(buys: np.ndarray, sells: np.ndarray) -> dict[str, Any]:
    b_bar = float(np.mean(buys))
    s_bar = float(np.mean(sells))
    max_obs = float(max(np.max(buys), np.max(sells)))

    starts: list[tuple[float, float, float, float, float]] = []
    for alpha in YZ_LEVELS:
        for delta in YZ_LEVELS:
            for gamma in YZ_LEVELS:
                eb = gamma * b_bar
                mu = (b_bar - eb) / (alpha * (1.0 - delta))
                es = s_bar - alpha * delta * mu
                if eb > 0.0 and es > 0.0 and 0.0 <= mu <= max_obs:
                    starts.append((alpha, delta, max(mu, 1e-6), eb, es))
    if not starts:
        eb_s = max(b_bar, 1e-3)
        es_s = max(s_bar, 1e-3)
        mu_s = min(max(0.25 * (b_bar + s_bar), 1e-2), max(max_obs, 1.0))
        for alpha in (0.2, 0.5, 0.8):
            for delta in (0.2, 0.5, 0.8):
                starts.append((alpha, delta, mu_s, 0.8 * eb_s, 0.8 * es_s))

    ln_buys = np.where(buys > 0.0, np.log(np.maximum(buys, 1.0)), 0.0)
    ln_sells = np.where(sells > 0.0, np.log(np.maximum(sells, 1.0)), 0.0)
    stirling_const = float(np.sum((buys * ln_buys - buys) + (sells * ln_sells - sells)))

    bounds = [(-40.0, 40.0), (-40.0, 40.0), (-40.0, 35.0), (-40.0, 35.0), (-40.0, 35.0)]
    best_neg_ll = float("inf")
    best_u: np.ndarray | None = None
    best_nit = 0
    n_conv = 0

    for a0, d0, m0, eb0, es0 in starts:
        u0 = np.array(
            [_logit(a0), _logit(d0), math.log(max(m0, 1e-10)), math.log(max(eb0, 1e-10)), math.log(max(es0, 1e-10))],
            dtype=np.float64,
        )
        res = optimize.minimize(
            _pin_neg_ll_and_grad_u,
            u0,
            args=(buys, sells, ln_buys, ln_sells),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500},
        )
        if res.success:
            n_conv += 1
        if math.isfinite(float(res.fun)) and float(res.fun) < best_neg_ll:
            best_neg_ll = float(res.fun)
            best_u = np.asarray(res.x, dtype=np.float64)
            best_nit = int(res.nit)

    assert best_u is not None
    # High-precision exact analytical damped Newton polish around the global winner.
    best_u, best_neg_ll, polish_nit = _newton_polish_pin_u(best_u, buys, sells, ln_buys, ln_sells)
    best_nit += polish_nit

    alpha = _sigmoid(float(best_u[0]))
    delta = _sigmoid(float(best_u[1]))
    mu = math.exp(float(best_u[2]))
    eps_b = math.exp(float(best_u[3]))
    eps_s = math.exp(float(best_u[4]))
    params = (alpha, delta, mu, eps_b, eps_s)

    stirling_minus_fact = float(
        np.sum(_stirling_minus_gammaln_p1(buys) + _stirling_minus_gammaln_p1(sells))
    )
    kernel_ll = (-best_neg_ll) + stirling_const
    ll = (-best_neg_ll) + stirling_minus_fact
    denom = alpha * mu + eps_b + eps_s
    pin = (alpha * mu) / denom if denom > 0.0 else 0.0
    n_days = int(buys.size)
    aic = 10.0 - 2.0 * ll
    bic = 5.0 * math.log(n_days) - 2.0 * ll
    btol = 1e-6
    at_boundary = (
        alpha <= btol or alpha >= 1.0 - btol or delta <= btol or delta >= 1.0 - btol or mu <= btol
    )
    if not at_boundary:
        se_pin, se_params = _pin_observed_hessian_and_se(buys, sells, params)
    else:
        se_pin, se_params = None, None

    return {
        "pin": pin,
        "se_pin": se_pin,
        "alpha": alpha,
        "delta": delta,
        "mu": mu,
        "eps_b": eps_b,
        "eps_s": eps_s,
        "se_params": se_params,
        "log_likelihood": ll,
        "kernel_log_likelihood": kernel_ll,
        "aic": aic,
        "bic": bic,
        "n_days": n_days,
        "n_starts_total": 125,
        "n_starts_feasible": len(starts),
        "n_starts_converged": n_conv,
        "best_iterations": best_nit,
        "at_boundary": at_boundary,
    }


def run_panel_pin(
    assets: np.ndarray, buys: np.ndarray, sells: np.ndarray, include_details: bool
) -> dict[str, Any]:
    if assets.size > 0:
        changes = np.flatnonzero(assets[1:] != assets[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [assets.size]))
        labels = assets[starts]
        if labels.size == len(np.unique(labels)):
            groups = [(str(lbl), slice(int(s), int(e))) for lbl, s, e in zip(labels, starts, ends)]
        else:
            idx_map: dict[str, list[int]] = {}
            for i, a in enumerate(assets):
                idx_map.setdefault(str(a), []).append(i)
            groups = [(lbl, np.asarray(idxs, dtype=np.int64)) for lbl, idxs in idx_map.items()]
    else:
        groups = []
    pin_vals: list[float] = []
    ll_vals: list[float] = []
    details: list[dict[str, Any]] = []
    for lbl, idx in groups:
        res = estimate_pin_single(buys[idx], sells[idx])
        pin_vals.append(res["pin"])
        ll_vals.append(res["log_likelihood"])
        if include_details:
            row = dict(res)
            row["asset"] = lbl
            details.append(row)
    out: dict[str, Any] = {
        "n_assets": len(groups),
        "pin_summary": summary_stats(pin_vals),
        "log_likelihood_summary": summary_stats(ll_vals),
    }
    if include_details:
        out["assets"] = details
    return out


# ---------------------------------------------------------------------------
# 5. Multi-Market Price Discovery: Hasbrouck IS, Gonzalo-Granger, MIS
# ---------------------------------------------------------------------------


def _fit_vecm(
    prices: np.ndarray,
    lags: int,
    include_intercept: bool = True,
    finite_sample_dof: bool = True,
) -> dict[str, Any]:
    t_total, n = prices.shape
    p_reg = (n - 1) + lags * n + int(include_intercept)
    t_eff = t_total - lags - 1

    # Vectorized design matrix construction: [z_{t-1}, dp_{t-1}, ..., dp_{t-K}, 1].
    dp_all = np.diff(prices, axis=0)  # row t is p_{t+1} - p_t
    y = dp_all[lags:]  # t = lags+1..T-1 -> shape (t_eff, n)
    cols: list[np.ndarray] = []
    p_tm1 = prices[lags : t_total - 1]
    z = p_tm1[:, [0]] - p_tm1[:, 1:]
    cols.append(z)
    for k in range(1, lags + 1):
        cols.append(dp_all[lags - k : t_total - 1 - k])
    if include_intercept:
        cols.append(np.ones((t_eff, 1), dtype=np.float64))
    x = np.hstack(cols)

    # QR-based OLS matching Householder QR in Rust.
    b_hat, _, _, _ = linalg.lstsq(x, y, lapack_driver="gelsd")
    resids = y - x @ b_hat
    ete = resids.T @ resids
    ete = 0.5 * (ete + ete.T)
    omega_mle = ete / float(t_eff)
    dof = float(t_eff - p_reg) if finite_sample_dof else float(t_eff)
    omega = ete / dof

    sign, logdet = np.linalg.slogdet(omega_mle)
    assert sign > 0.0
    n_params = float(n * p_reg)
    tf = float(t_eff)
    aic = float(logdet + 2.0 * n_params / tf)
    bic = float(logdet + n_params * math.log(tf) / tf)
    hqic = float(logdet + 2.0 * n_params * math.log(math.log(tf)) / tf) if math.log(tf) > 0.0 else aic

    alpha = b_hat[: n - 1, :].T  # (n, n - 1)
    gamma_lags = []
    for k in range(lags):
        off = (n - 1) + k * n
        gamma_lags.append(b_hat[off : off + n, :].T)
    intercept = b_hat[p_reg - 1, :] if include_intercept else None
    return {
        "n_venues": n,
        "lags": lags,
        "t_eff": t_eff,
        "n_regressors": p_reg,
        "alpha": alpha,
        "gamma_lags": gamma_lags,
        "intercept": intercept,
        "omega": omega,
        "aic": aic,
        "bic": bic,
        "hqic": hqic,
    }


def run_discovery_suite(
    prices: np.ndarray,
    venue_names: list[str],
    max_lags: int = 10,
    fixed_lags: int | None = None,
    include_matrices: bool = False,
) -> dict[str, Any]:
    if fixed_lags is not None:
        best_k = fixed_lags
    else:
        best_k = 0
        best_bic = float("inf")
        for k in range(max_lags + 1):
            est_k = _fit_vecm(prices[max_lags - k :], lags=k, include_intercept=True, finite_sample_dof=False)
            if est_k["bic"] < best_bic:
                best_bic = est_k["bic"]
                best_k = k

    vecm = _fit_vecm(prices, lags=best_k, include_intercept=True, finite_sample_dof=True)
    n = vecm["n_venues"]
    alpha = vecm["alpha"]
    omega = vecm["omega"]

    if n == 2:
        a0, a1 = float(alpha[0, 0]), float(alpha[1, 0])
        nm = math.hypot(a0, a1)
        alpha_perp = np.array([a1 / nm, -a0 / nm], dtype=np.float64)
    else:
        u_svd, _, _ = np.linalg.svd(alpha, full_matrices=True)
        alpha_perp = u_svd[:, -1]
        alpha_perp = alpha_perp / np.linalg.norm(alpha_perp)

    gamma_ones = np.ones(n, dtype=np.float64)
    for gk in vecm["gamma_lags"]:
        gamma_ones -= np.sum(gk, axis=1)
    psi = alpha_perp / float(np.dot(alpha_perp, gamma_ones))
    omega_psi = omega @ psi
    perm_var = float(np.dot(psi, omega_psi))
    gg = psi / float(np.sum(psi))

    omega_inv = np.linalg.inv(omega)
    first_pos = (omega_psi * omega_psi) / (np.diag(omega) * perm_var)
    last_pos = (psi * psi) / (np.diag(omega_inv) * perm_var)

    # Exact Hasbrouck IS bounds across all N! permutations (for N <= 7).
    min_is = np.full(n, float("inf"))
    max_is = np.full(n, float("-inf"))
    sum_is = np.zeros(n, dtype=np.float64)
    n_perms = 0
    for perm in itertools.permutations(range(n)):
        idx = list(perm)
        f_chol = np.linalg.cholesky(omega[np.ix_(idx, idx)])
        g = f_chol.T @ psi[idx]
        shares = (g * g) / perm_var
        for j, v_idx in enumerate(idx):
            val = float(shares[j])
            min_is[v_idx] = min(min_is[v_idx], val)
            max_is[v_idx] = max(max_is[v_idx], val)
            sum_is[v_idx] += val
        n_perms += 1

    # Lien & Shrestha (2009) Modified Information Shares (MIS).
    d_diag = np.sqrt(np.diag(omega))
    corr = omega / np.outer(d_diag, d_diag)
    np.fill_diagonal(corr, 1.0)
    evals, evecs = np.linalg.eigh(corr)
    r_sqrt = (evecs * np.sqrt(evals)) @ evecs.T
    f_star = d_diag[:, None] * r_sqrt
    psi_f_star = psi @ f_star
    mis = (psi_f_star * psi_f_star) / perm_var

    share_rows = []
    for i in range(n):
        share_rows.append(
            {
                "venue_index": i,
                "venue": venue_names[i],
                "hasbrouck_lower": float(min_is[i]),
                "hasbrouck_upper": float(max_is[i]),
                "hasbrouck_mid": float(0.5 * (min_is[i] + max_is[i])),
                "hasbrouck_mean": float(sum_is[i] / n_perms),
                "hasbrouck_first_pos": float(first_pos[i]),
                "hasbrouck_last_pos": float(last_pos[i]),
                "gonzalo_granger": float(gg[i]),
                "modified_is": float(mis[i]),
            }
        )

    out: dict[str, Any] = {
        "n_venues": n,
        "lags": best_k,
        "t_eff": vecm["t_eff"],
        "n_regressors": vecm["n_regressors"],
        "permanent_variance": perm_var,
        "aic": vecm["aic"],
        "bic": vecm["bic"],
        "hqic": vecm["hqic"],
        "exact_permutations": True,
        "n_permutations_evaluated": n_perms,
        "alpha_perp": [float(v) for v in alpha_perp],
        "psi": [float(v) for v in psi],
        "shares": share_rows,
    }
    if include_matrices:
        out["alpha_flat"] = [float(v) for v in alpha.reshape(-1)]
        out["omega_flat"] = [float(v) for v in omega.reshape(-1)]
        if vecm["intercept"] is not None:
            out["intercept"] = [float(v) for v in vecm["intercept"]]
    return out


# ---------------------------------------------------------------------------
# Dataset Dispatch & Timing Harness
# ---------------------------------------------------------------------------


def load_csv_arrays(path: Path) -> tuple[dict[str, Any], float]:
    """Reads CSV once and extracts contiguous typed NumPy buffers, returning (payload, io_ms)."""
    t0 = time.perf_counter()
    df = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in df.columns}
    has_asset = "asset" in cols_lower
    has_ohlc = all(k in cols_lower for k in ("high", "low", "close"))
    has_bs = all(k in cols_lower for k in ("buys", "sells"))
    venue_cols = [
        c
        for c in df.columns
        if c.lower().startswith(("venue", "mkt_", "market_", "log_price_"))
    ]
    if not venue_cols and not has_ohlc and not has_bs and not has_asset and len(df.columns) >= 3:
        venue_cols = list(df.columns[1:])

    assets_arr = df[cols_lower["asset"]].to_numpy() if has_asset else None
    n_uniq_assets = int(df[cols_lower["asset"]].nunique()) if has_asset else 0

    payload: dict[str, Any] = {
        "n_rows": len(df),
        "has_asset": has_asset,
        "n_uniq_assets": n_uniq_assets,
        "assets": assets_arr,
        "has_ohlc": has_ohlc,
        "has_bs": has_bs,
        "venue_cols": venue_cols,
    }
    if has_ohlc:
        payload["highs"] = df[cols_lower["high"]].to_numpy(dtype=np.float64)
        payload["lows"] = df[cols_lower["low"]].to_numpy(dtype=np.float64)
        payload["closes"] = df[cols_lower["close"]].to_numpy(dtype=np.float64)
        payload["volumes"] = (
            df[cols_lower["volume"]].to_numpy(dtype=np.float64)
            if "volume" in cols_lower
            else np.zeros(len(df), dtype=np.float64)
        )
        payload["taker_buy"] = (
            df[cols_lower["taker_buy_volume"]].to_numpy(dtype=np.float64)
            if "taker_buy_volume" in cols_lower
            else None
        )
    if has_bs:
        payload["buys"] = df[cols_lower["buys"]].to_numpy(dtype=np.float64)
        payload["sells"] = df[cols_lower["sells"]].to_numpy(dtype=np.float64)
    if len(venue_cols) >= 2:
        if has_asset:
            first_asset = df[cols_lower["asset"]].iloc[0]
            mv_df = df.loc[df[cols_lower["asset"]] == first_asset, venue_cols]
        else:
            mv_df = df[venue_cols]
        payload["mv_prices"] = mv_df.to_numpy(dtype=np.float64)

    io_ms = (time.perf_counter() - t0) * 1000.0
    return payload, io_ms


def execute_suite_on_payload(
    payload: dict[str, Any],
    parity_mode: bool,
    include_details: bool,
    fixed_lags: int | None = None,
) -> tuple[dict[str, Any], float]:
    """Runs matching estimator suite on pre-loaded in-memory arrays, returning (estimates, compute_ms)."""
    t1 = time.perf_counter()
    estimates: dict[str, Any] = {}

    if payload["has_ohlc"] and payload["has_asset"] and payload["n_uniq_assets"] >= 2:
        estimates["panel_liquidity"] = run_panel_liquidity(
            payload["assets"],
            payload["highs"],
            payload["lows"],
            payload["closes"],
            payload["volumes"],
            include_details=include_details,
        )
    elif payload["has_ohlc"]:
        highs = payload["highs"]
        lows = payload["lows"]
        closes = payload["closes"]
        volumes = payload["volumes"]
        taker_buy = payload["taker_buy"]
        estimates["liquidity"] = run_single_liquidity(highs, lows, closes, volumes, parity_mode)
        estimates["volatility"] = run_volatility_suite(np.log(closes), parity_mode)
        if np.sum(np.maximum(volumes, 0.0)) > 0.0 and closes.size >= 10:
            estimates["vpin"] = run_vpin_suite(closes, volumes, taker_buy, parity_mode)

    if payload["has_bs"] and payload["has_asset"] and payload["n_uniq_assets"] >= 2:
        estimates["panel_pin"] = run_panel_pin(
            payload["assets"],
            payload["buys"],
            payload["sells"],
            include_details=include_details,
        )
    elif payload["has_bs"]:
        estimates["pin"] = estimate_pin_single(payload["buys"], payload["sells"])

    if len(payload["venue_cols"]) >= 2:
        estimates["discovery"] = run_discovery_suite(
            payload["mv_prices"],
            venue_names=payload["venue_cols"],
            max_lags=10,
            fixed_lags=fixed_lags,
            include_matrices=parity_mode,
        )

    compute_ms = (time.perf_counter() - t1) * 1000.0
    return estimates, compute_ms


def bench_dataset(
    path: Path,
    runs: int,
    parity_mode: bool,
    include_details: bool,
    fixed_lags: int | None = None,
) -> dict[str, Any]:
    """Matches Rust cmd_bench protocol: load CSV once (io_ms), 1 cold compute + `runs` warm computes."""
    payload, io_ms = load_csv_arrays(path)
    estimates, cold_compute_ms = execute_suite_on_payload(
        payload, parity_mode=parity_mode, include_details=include_details, fixed_lags=fixed_lags
    )
    if runs <= 1 and parity_mode:
        warm_runs_ms = [cold_compute_ms]
    else:
        warm_runs_ms = []
        for _ in range(max(1, runs)):
            estimates, cur_comp = execute_suite_on_payload(
                payload,
                parity_mode=parity_mode,
                include_details=include_details,
                fixed_lags=fixed_lags,
            )
            warm_runs_ms.append(cur_comp)

    median_comp = float(np.median(warm_runs_ms))
    median_e2e = float(io_ms + median_comp)
    return {
        "input": str(path),
        "n_rows": int(payload["n_rows"]),
        "runs": len(warm_runs_ms),
        "io_ms": float(io_ms),
        "cold_compute_ms": float(cold_compute_ms),
        "compute_runs_ms": [float(v) for v in warm_runs_ms],
        "median_compute_ms": median_comp,
        "e2e_runs_ms": [float(io_ms + v) for v in warm_runs_ms],
        "median_e2e_ms": median_e2e,
        "peak_rss_mb": peak_rss_mb(),
        "estimates": estimates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python oracle & benchmark for microstruct-rs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scale-runs", type=int, default=3)
    args = parser.parse_args()

    d = args.data_dir
    results: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "datasets": {},
    }

    specs = [
        ("parity.csv", 1, True, True, None),
        ("parity_hf.csv", 1, True, True, None),
        ("parity_discovery.csv", 1, True, True, None),
        ("scale.csv", args.scale_runs, False, False, None),
        ("scale_hf.csv", args.scale_runs, False, False, None),
        ("scale_pin.csv", args.scale_runs, False, False, None),
        ("scale_discovery.csv", args.scale_runs, False, False, None),
    ]
    for fname, runs, parity_mode, details, fixed_lags in specs:
        fpath = d / fname
        if not fpath.exists():
            print(f"[skip] {fpath} not found", file=sys.stderr)
            continue
        print(f"[run] {fname} (runs={runs}, parity_mode={parity_mode}) ...", flush=True)
        res = bench_dataset(fpath, runs=runs, parity_mode=parity_mode, include_details=details, fixed_lags=fixed_lags)
        results["datasets"][fname] = res
        print(
            f"  io={res['io_ms']:.2f} ms | median_compute={res['median_compute_ms']:.2f} ms | "
            f"median_e2e={res['median_e2e_ms']:.2f} ms | peak_rss={res['peak_rss_mb']:.1f} MB",
            flush=True,
        )

    if "scale.csv" in results["datasets"]:
        sc = results["datasets"]["scale.csv"]
        results["scale_n"] = int(sc["n_rows"])
        results["scale_ms_median"] = float(sc["median_compute_ms"])
        results["scale_io_ms"] = float(sc["io_ms"])
        results["scale_runs_ms"] = [float(v) for v in sc["compute_runs_ms"]]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
