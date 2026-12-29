"""Zero-extra-crate Python wrapper for the pure-Rust ``microstruct`` CLI engine.

Wraps the compiled ``microstruct`` binary (crate ``microstruct-cli``) with
automatic temporary CSV/JSON marshaling and NumPy array return types—requiring
only the Python standard library and ``numpy`` (optional ``pandas.DataFrame``
inputs are supported via duck-typing with zero hard dependency).

Binary resolution order
-----------------------
1. Explicit ``bin_path`` argument.
2. ``MICROSTRUCT_BIN`` environment variable.
3. ``$CARGO_TARGET_DIR/{release,debug}/microstruct[.exe]``.
4. Repository-relative ``target/{release,debug}/microstruct[.exe]`` and CWD.
5. ``PATH`` lookup for ``microstruct`` or ``microstruct-cli``.

Examples
--------
Run doctests against the compiled Rust binary:

>>> import numpy as np
>>> from microstruct_py import (
...     demo,
...     estimate_discovery,
...     estimate_liquidity,
...     estimate_pin,
...     estimate_volatility,
...     estimate_vpin,
... )
>>> rng = np.random.default_rng(42)

1. EKOP (1996) / Yan-Zhang (2012) PIN MLE (overflow-safe Lin-Ke log-sum-exp):

>>> states = rng.random(200)
>>> lam_b = np.where(states >= 0.85, 550.0, 400.0)
>>> lam_s = np.where((states >= 0.70) & (states < 0.85), 550.0, 400.0)
>>> pin_res = estimate_pin(rng.poisson(lam_b), rng.poisson(lam_s), threads=2)
>>> 0.0 < pin_res["pin"] < 0.25
True
>>> pin_res["params"].shape
(5,)
>>> pin_res["params"].dtype == np.float64
True

2. Roll (1984), Corwin-Schultz (2012), Abdi-Ranaldo (2017) & Amihud (2002):

>>> close = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(120)))
>>> high = close * (1.0 + 0.012 * rng.random(120) + 0.002)
>>> low = close * (1.0 - 0.012 * rng.random(120) - 0.002)
>>> vol = 50_000.0 + 10_000.0 * rng.random(120)
>>> liq = estimate_liquidity(high=high, low=low, close=close, volume=vol)
>>> liq["spreads"].shape
(4,)
>>> bool(np.all(liq["spreads"] >= 0.0))
True

3. Hasbrouck (1995) & Gonzalo-Granger (1995) multi-venue price discovery:

>>> p = np.zeros((300, 3), dtype=np.float64)
>>> p[0] = 4.605
>>> for t in range(1, 300):
...     e = 0.002 * rng.standard_normal()
...     p[t, 0] = p[t - 1, 0] + e
...     p[t, 1] = p[t - 1, 1] + 0.35 * e + 0.45 * (p[t - 1, 0] - p[t - 1, 1]) + 0.0004 * rng.standard_normal()
...     p[t, 2] = p[t - 1, 2] + 0.15 * e + 0.55 * (p[t - 1, 0] - p[t - 1, 2]) + 0.0004 * rng.standard_normal()
>>> pd_res = estimate_discovery(p, venue_names=["NYSE", "NASDAQ", "BATS"], bic=3, threads=2)
>>> pd_res["hasbrouck_mid"].shape
(3,)
>>> bool(pd_res["hasbrouck_mid"][0] > pd_res["hasbrouck_mid"][2])
True
>>> abs(float(np.sum(pd_res["gonzalo_granger"])) - 1.0) < 1e-10
True

4. BNHLS (2008/2009) Parzen Realized Kernel & Bipower Variation:

>>> hf_prices = 100.0 * np.exp(np.cumsum(0.0005 * rng.standard_normal(500)))
>>> vol_res = estimate_volatility(hf_prices, kernel="parzen", threads=2)
>>> bool(vol_res["realized_kernel"] >= 0.0 and vol_res["bipower_variation"] >= 0.0)
True
>>> vol_res["variation_vector"].shape
(5,)

5. ELO (2012) VPIN order-flow toxicity:

>>> hf_vol = 100.0 + 40.0 * rng.random(500)
>>> vpin_res = estimate_vpin(close=hf_prices, volume=hf_vol, bucket_volume=500.0, window=25)
>>> 0.0 <= vpin_res["mean_vpin"] <= 1.0
True
>>> vpin_res["summary_vector"].shape
(4,)

6. Built-in synthetic demo across all 5 families:

>>> demo_res = demo(threads=2)
>>> sorted(k for k in ("pin", "vpin_normal", "discovery", "volatility") if k in demo_res)
['discovery', 'pin', 'volatility', 'vpin_normal']
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "MicrostructClient",
    "MicrostructError",
    "demo",
    "estimate",
    "estimate_discovery",
    "estimate_liquidity",
    "estimate_pin",
    "estimate_volatility",
    "estimate_vpin",
    "find_binary",
]

_PATH_TYPES = (str, os.PathLike)
_PIN_PARAM_NAMES = ("alpha", "delta", "mu", "eps_b", "eps_s")
_SPREAD_NAMES = (
    "roll",
    "corwin_schultz",
    "abdi_ranaldo_two_day",
    "abdi_ranaldo_pooled",
)
_PANEL_LIQ_COLUMNS = (
    "roll_spread",
    "corwin_schultz_spread",
    "abdi_ranaldo_two_day",
    "abdi_ranaldo_pooled",
    "amihud_illiq",
)
_DISCOVERY_SHARE_COLUMNS = (
    "hasbrouck_lower",
    "hasbrouck_mid",
    "hasbrouck_upper",
    "gonzalo_granger",
    "modified_is",
)
_VARIATION_NAMES = (
    "realized_variance",
    "realized_kernel",
    "bipower_variation",
    "jump_variation",
    "continuous_variation",
)


class MicrostructError(RuntimeError):
    """Raised when the underlying ``microstruct`` Rust binary returns an error."""

    def __init__(self, message: str, returncode: int | None = None, cmd: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd) if cmd is not None else None


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(bin_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``microstruct`` Rust CLI executable.

    Raises
    ------
    FileNotFoundError
        If no executable can be found. Build with ``cargo build --release`` or
        set ``MICROSTRUCT_BIN``.
    """
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_names = (f"microstruct{exe_suffix}", f"microstruct-cli{exe_suffix}")

    if bin_path is not None:
        explicit = Path(bin_path).expanduser()
        if _is_executable(explicit):
            return explicit.resolve()
        raise FileNotFoundError(
            f"Specified microstruct binary is missing or not executable: {explicit}"
        )

    env_bin = os.environ.get("MICROSTRUCT_BIN")
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if _is_executable(candidate):
            return candidate.resolve()
        raise FileNotFoundError(
            f"MICROSTRUCT_BIN points to a missing or non-executable path: {candidate}"
        )

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        troot = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in bin_names:
                candidates.append(troot / profile / name)

    here = Path(__file__).resolve()
    roots = [here.parents[2], Path.cwd()]
    for root in roots:
        for profile in ("release", "debug"):
            for name in bin_names:
                candidates.append(root / "target" / profile / name)

    for cand in candidates:
        if _is_executable(cand):
            return cand.resolve()

    for name in ("microstruct", "microstruct-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate the compiled 'microstruct' binary. "
        "Run `cargo build --release` in the microstruct-rs repository or set MICROSTRUCT_BIN."
    )


def _is_dataframe(obj: Any) -> bool:
    return hasattr(obj, "to_csv") and hasattr(obj, "columns") and hasattr(obj, "__len__")


def _fmt_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            return "NaN"
        return f"{fval:.17g}"
    return str(val)


def _write_columns_csv(path: Path, columns: Mapping[str, Sequence[Any] | np.ndarray]) -> None:
    headers = list(columns.keys())
    if not headers:
        raise ValueError("Cannot marshal empty column mapping to CSV.")
    arrays = [np.asarray(columns[h]) for h in headers]
    lengths = {arr.shape[0] for arr in arrays}
    if len(lengths) != 1:
        raise ValueError(f"All columns must have the same length; got lengths {sorted(lengths)}.")
    n_rows = next(iter(lengths))
    if n_rows == 0:
        raise ValueError("Cannot marshal zero-row table to CSV.")
    for h, arr in zip(headers, arrays):
        if arr.ndim != 1:
            raise ValueError(f"Column '{h}' must be 1-dimensional; got shape {arr.shape}.")

    # Fast path for purely numeric arrays; general path when string columns (asset/date/ts) exist.
    is_num = [np.issubdtype(a.dtype, np.number) for a in arrays]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        col_lists = [
            [f"{v:.17g}" if np.isfinite(v) else "NaN" for v in a.astype(np.float64, copy=False).tolist()]
            if num
            else [_fmt_cell(v) for v in a.tolist()]
            for a, num in zip(arrays, is_num)
        ]
        writer.writerows(zip(*col_lists))


def _dataframe_columns(df: Any) -> dict[str, np.ndarray]:
    return {str(c): np.asarray(df[c]) for c in df.columns}


def _find_col_ci(cols: Mapping[str, Any], candidates: Sequence[str]) -> str | None:
    lower_map = {k.strip().lower(): k for k in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _run_cli_json(
    subcommand: str,
    cli_args: Sequence[str],
    *,
    bin_path: str | os.PathLike[str] | None = None,
    tmpdir: Path,
) -> Any:
    exe = find_binary(bin_path)
    out_json = tmpdir / "output.json"
    cmd = [str(exe), subcommand, *cli_args, "--output", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise MicrostructError(f"microstruct {subcommand} failed: {err}", proc.returncode, cmd)
    raw = out_json.read_text(encoding="utf-8") if out_json.exists() else proc.stdout
    return json.loads(raw)


def _float_or_nan(val: Any) -> float:
    return float("nan") if val is None else float(val)


def _enrich_pin_single(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["param_names"] = _PIN_PARAM_NAMES
    out["params"] = np.array(
        [out["alpha"], out["delta"], out["mu"], out["eps_b"], out["eps_s"]],
        dtype=np.float64,
    )
    se_raw = out.get("se_params")
    out["se_params"] = None if se_raw is None else np.asarray(se_raw, dtype=np.float64)
    return out


def _enrich_pin_panel(panel_obj: dict[str, Any], elapsed_ms: float | None = None) -> dict[str, Any]:
    assets = panel_obj.get("assets", [])
    n = len(assets)
    out: dict[str, Any] = {
        "n_assets": int(panel_obj.get("n_assets", n)),
        "pin_summary": panel_obj.get("pin_summary"),
        "log_likelihood_summary": panel_obj.get("log_likelihood_summary"),
        "asset": np.array([a["asset"] for a in assets], dtype=object),
        "n_days": np.array([int(a["n_days"]) for a in assets], dtype=np.int64),
        "pin": np.array([float(a["pin"]) for a in assets], dtype=np.float64),
        "se_pin": np.array([_float_or_nan(a.get("se_pin")) for a in assets], dtype=np.float64),
        "alpha": np.array([float(a["alpha"]) for a in assets], dtype=np.float64),
        "delta": np.array([float(a["delta"]) for a in assets], dtype=np.float64),
        "mu": np.array([float(a["mu"]) for a in assets], dtype=np.float64),
        "eps_b": np.array([float(a["eps_b"]) for a in assets], dtype=np.float64),
        "eps_s": np.array([float(a["eps_s"]) for a in assets], dtype=np.float64),
        "log_likelihood": np.array([float(a["log_likelihood"]) for a in assets], dtype=np.float64),
        "aic": np.array([float(a["aic"]) for a in assets], dtype=np.float64),
        "bic": np.array([float(a["bic"]) for a in assets], dtype=np.float64),
        "at_boundary": np.array([bool(a["at_boundary"]) for a in assets], dtype=bool),
        "params": np.column_stack(
            [
                [float(a["alpha"]) for a in assets],
                [float(a["delta"]) for a in assets],
                [float(a["mu"]) for a in assets],
                [float(a["eps_b"]) for a in assets],
                [float(a["eps_s"]) for a in assets],
            ]
        ).astype(np.float64)
        if n > 0
        else np.empty((0, 5), dtype=np.float64),
        "param_names": _PIN_PARAM_NAMES,
        "records": assets,
    }
    if elapsed_ms is not None:
        out["elapsed_ms"] = float(elapsed_ms)
    return out


def _enrich_vpin(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["summary_names"] = ("mean_vpin", "std_vpin", "min_vpin", "max_vpin")
    out["summary_vector"] = np.array(
        [out["mean_vpin"], out["std_vpin"], out["min_vpin"], out["max_vpin"]],
        dtype=np.float64,
    )
    return out


def _enrich_liquidity_single(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["spread_names"] = _SPREAD_NAMES
    out["spreads"] = np.array(
        [
            out["roll_spread"],
            out["corwin_schultz_spread"],
            out["abdi_ranaldo_two_day"],
            out["abdi_ranaldo_pooled"],
        ],
        dtype=np.float64,
    )
    return out


def _enrich_liquidity_panel(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    roll = np.array([float(r["roll_spread"]) for r in records], dtype=np.float64)
    cs = np.array([float(r["corwin_schultz_spread"]) for r in records], dtype=np.float64)
    ar2 = np.array([float(r["abdi_ranaldo_two_day"]) for r in records], dtype=np.float64)
    arp = np.array([float(r["abdi_ranaldo_pooled"]) for r in records], dtype=np.float64)
    am = np.array([float(r["amihud_illiq"]) for r in records], dtype=np.float64)
    matrix = (
        np.column_stack([roll, cs, ar2, arp, am])
        if n > 0
        else np.empty((0, 5), dtype=np.float64)
    )
    return {
        "n_assets": n,
        "asset": np.array([r["asset"] for r in records], dtype=object),
        "n_days": np.array([int(r["n_days"]) for r in records], dtype=np.int64),
        "roll_spread": roll,
        "corwin_schultz_spread": cs,
        "abdi_ranaldo_two_day": ar2,
        "abdi_ranaldo_pooled": arp,
        "amihud_illiq": am,
        "columns": _PANEL_LIQ_COLUMNS,
        "matrix": matrix,
        "records": records,
    }


def _enrich_discovery(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    shares = list(out.get("shares", []))
    out["venues"] = [str(s["venue"]) for s in shares]
    out["alpha_perp"] = np.asarray(out["alpha_perp"], dtype=np.float64)
    out["psi"] = np.asarray(out["psi"], dtype=np.float64)
    for col in (
        "hasbrouck_lower",
        "hasbrouck_upper",
        "hasbrouck_mid",
        "hasbrouck_mean",
        "hasbrouck_first_pos",
        "hasbrouck_last_pos",
        "gonzalo_granger",
        "modified_is",
    ):
        out[col] = np.array([float(s[col]) for s in shares], dtype=np.float64)
    out["shares_columns"] = _DISCOVERY_SHARE_COLUMNS
    out["shares_matrix"] = (
        np.column_stack([out[c] for c in _DISCOVERY_SHARE_COLUMNS])
        if shares
        else np.empty((0, len(_DISCOVERY_SHARE_COLUMNS)), dtype=np.float64)
    )
    return out


def _enrich_volatility(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["variation_names"] = _VARIATION_NAMES
    out["variation_vector"] = np.array(
        [
            out["realized_variance"],
            out["realized_kernel"],
            out["bipower_variation"],
            out["jump_variation"],
            out["continuous_variation"],
        ],
        dtype=np.float64,
    )
    return out


def estimate_pin(
    buys: Any,
    sells: Sequence[float] | np.ndarray | None = None,
    *,
    asset: Sequence[Any] | np.ndarray | None = None,
    panel: bool = False,
    symmetric: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Estimate EKOP (1996) / Yan & Zhang (2012) PIN via multi-start MLE.

    Parameters
    ----------
    buys : array-like, DataFrame, mapping, or CSV path
        Either a 1D sequence/NumPy array of daily buy counts (paired with ``sells``),
        a 2D ``(T, 2)`` array ``[buys, sells]``, a DataFrame/dict with ``buys`` and
        ``sells`` columns (plus optional ``asset`` for panel PIN), or a CSV path.
    sells : array-like, optional
        Daily sell counts when ``buys`` is a 1D sequence.
    asset : array-like, optional
        Asset identifier per row for multi-asset panel PIN estimation.
    panel : bool, default False
        Force multi-asset panel estimation (auto-enabled when ``asset`` has >= 2 unique assets).
    symmetric : bool, default False
        Restrict ``eps_b == eps_s`` (single-asset mode).
    compute_se : bool, default True
        Compute Louis (1982) observed-Hessian delta-method standard errors (single-asset mode).
    threads : int, default 0
        Worker threads (``0`` uses all available cores).
    bin_path : path-like, optional
        Explicit path to the ``microstruct`` executable.

    Returns
    -------
    dict
        Estimated PIN scalars and NumPy arrays (``params`` of shape ``(5,)`` and
        ``se_params`` for single-asset; per-asset NumPy arrays for panel mode).
    """
    with tempfile.TemporaryDirectory(prefix="microstruct_pin_") as tmp:
        tmpdir = Path(tmp)
        is_panel = panel

        if sells is None and isinstance(buys, _PATH_TYPES):
            input_csv = Path(buys)
        else:
            input_csv = tmpdir / "input.csv"
            if sells is not None:
                cols: dict[str, Any] = {"buys": np.asarray(buys), "sells": np.asarray(sells)}
                if asset is not None:
                    asset_arr = np.asarray(asset)
                    cols = {"asset": asset_arr, **cols}
                    if len(set(asset_arr.tolist())) >= 2:
                        is_panel = True
                _write_columns_csv(input_csv, cols)
            elif _is_dataframe(buys) or isinstance(buys, Mapping):
                cols = _dataframe_columns(buys) if _is_dataframe(buys) else {str(k): np.asarray(v) for k, v in buys.items()}
                acol = _find_col_ci(cols, ("asset", "symbol", "ticker", "permno", "id", "security", "firm"))
                if acol is not None and len(set(cols[acol].tolist())) >= 2:
                    is_panel = True
                _write_columns_csv(input_csv, cols)
            else:
                arr = np.asarray(buys, dtype=np.float64)
                if arr.ndim != 2 or arr.shape[1] != 2:
                    raise ValueError(
                        "When `sells` is omitted, `buys` must be a CSV path, DataFrame, dict, "
                        f"or 2D array of shape (T, 2); got shape {arr.shape}."
                    )
                _write_columns_csv(input_csv, {"buys": arr[:, 0], "sells": arr[:, 1]})

        if is_panel:
            if symmetric or not compute_se:
                raise ValueError("`symmetric=True` and `compute_se=False` are only supported in single-asset PIN mode.")
            raw = _run_cli_json(
                "parity",
                ["--input", str(input_csv), "--estimator", "pin", "--threads", str(int(threads))],
                bin_path=bin_path,
                tmpdir=tmpdir,
            )
            panel_obj = raw.get("parity", {}).get("panel_pin")
            if panel_obj is None:
                raise MicrostructError("CLI did not return panel_pin output; ensure CSV has >= 2 assets.")
            return _enrich_pin_panel(panel_obj, elapsed_ms=raw.get("elapsed_ms"))

        args = ["--input", str(input_csv), "--threads", str(int(threads))]
        if symmetric:
            args.append("--symmetric")
        if not compute_se:
            args.append("--no-se")
        raw = _run_cli_json("pin", args, bin_path=bin_path, tmpdir=tmpdir)
        return _enrich_pin_single(raw)


def _prepare_ohlcv_csv(
    tmpdir: Path,
    data: Any = None,
    *,
    open_: Sequence[float] | np.ndarray | None = None,
    high: Sequence[float] | np.ndarray | None = None,
    low: Sequence[float] | np.ndarray | None = None,
    close: Sequence[float] | np.ndarray | None = None,
    volume: Sequence[float] | np.ndarray | None = None,
    taker_buy_volume: Sequence[float] | np.ndarray | None = None,
    asset: Sequence[Any] | np.ndarray | None = None,
    timestamp: Sequence[Any] | np.ndarray | None = None,
    require_panel_cols: bool = False,
) -> tuple[Path, bool]:
    """Marshal OHLCV inputs into a CSV path and return ``(csv_path, has_multi_asset)``."""
    if data is not None and isinstance(data, _PATH_TYPES):
        return Path(data), False

    cols: dict[str, np.ndarray] = {}
    if data is not None:
        if _is_dataframe(data):
            cols = _dataframe_columns(data)
        elif isinstance(data, Mapping):
            cols = {str(k): np.asarray(v) for k, v in data.items()}
        else:
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 5:
                cols = {
                    "open": arr[:, 0],
                    "high": arr[:, 1],
                    "low": arr[:, 2],
                    "close": arr[:, 3],
                    "volume": arr[:, 4],
                }
            elif arr.ndim == 2 and arr.shape[1] == 6:
                cols = {
                    "open": arr[:, 0],
                    "high": arr[:, 1],
                    "low": arr[:, 2],
                    "close": arr[:, 3],
                    "volume": arr[:, 4],
                    "taker_buy_volume": arr[:, 5],
                }
            elif arr.ndim == 2 and arr.shape[1] == 2:
                cols = {"close": arr[:, 0], "volume": arr[:, 1]}
            else:
                raise ValueError(
                    "Array `data` must have shape (N, 2) [close, volume], (N, 5) [O, H, L, C, V], "
                    f"or (N, 6) [O, H, L, C, V, taker_buy_volume]; got {arr.shape}."
                )

    if open_ is not None:
        cols["open"] = np.asarray(open_)
    if high is not None:
        cols["high"] = np.asarray(high)
    if low is not None:
        cols["low"] = np.asarray(low)
    if close is not None:
        cols["close"] = np.asarray(close)
    if volume is not None:
        cols["volume"] = np.asarray(volume)
    if taker_buy_volume is not None:
        cols["taker_buy_volume"] = np.asarray(taker_buy_volume)
    if asset is not None:
        cols["asset"] = np.asarray(asset)
    if timestamp is not None:
        cols["timestamp"] = np.asarray(timestamp)

    close_key = _find_col_ci(cols, ("close", "c"))
    if close_key is None:
        raise ValueError("OHLCV input requires a `close` column or array.")
    n = cols[close_key].shape[0]
    close_arr = cols[close_key]

    if _find_col_ci(cols, ("open", "o")) is None:
        cols["open"] = close_arr
    if _find_col_ci(cols, ("high", "h")) is None:
        cols["high"] = close_arr
    if _find_col_ci(cols, ("low", "l")) is None:
        cols["low"] = close_arr
    if _find_col_ci(cols, ("volume", "vol", "v")) is None:
        cols["volume"] = np.ones(n, dtype=np.float64)

    ts_key = _find_col_ci(cols, ("timestamp", "open_time", "time", "date", "datetime", "day"))
    if ts_key is None:
        cols["date" if require_panel_cols else "timestamp"] = np.arange(n, dtype=np.int64)

    asset_key = _find_col_ci(cols, ("asset", "symbol", "ticker", "permno", "id", "security", "index_name"))
    has_multi_asset = asset_key is not None and len(set(cols[asset_key].tolist())) >= 2

    out_csv = tmpdir / "ohlcv.csv"
    _write_columns_csv(out_csv, cols)
    return out_csv, has_multi_asset


def estimate_vpin(
    data: Any = None,
    *,
    open_: Sequence[float] | np.ndarray | None = None,
    high: Sequence[float] | np.ndarray | None = None,
    low: Sequence[float] | np.ndarray | None = None,
    close: Sequence[float] | np.ndarray | None = None,
    volume: Sequence[float] | np.ndarray | None = None,
    taker_buy_volume: Sequence[float] | np.ndarray | None = None,
    timestamp: Sequence[Any] | np.ndarray | None = None,
    bucket_volume: float | None = None,
    window: int = 50,
    df: float | None = None,
    mode: str = "time-bar",
    open_to_close: bool = False,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Estimate ELO (2012) VPIN order-flow toxicity with Bulk Volume Classification.

    Parameters
    ----------
    data : CSV path, DataFrame, dict, or 2D array, optional
        OHLCV bar data. Alternatively pass ``close`` and ``volume`` directly.
    bucket_volume : float, optional
        Volume bucket size ``V`` (defaults to ``total_volume / 100`` in the CLI).
    window : int, default 50
        Rolling VPIN window ``n`` in buckets.
    df : float, optional
        Student-*t* degrees of freedom for BVC (``None`` uses Standard Normal BVC).
    mode : {"time-bar", "volume-bucket", "exact"}, default "time-bar"
        Volume classification mode.
    open_to_close : bool, default False
        Use ``close - open`` instead of ``close_t - close_{t-1}`` for price changes.
    threads : int, default 0
        Worker threads (``0`` uses all available cores).
    bin_path : path-like, optional
        Explicit path to the ``microstruct`` executable.
    """
    with tempfile.TemporaryDirectory(prefix="microstruct_vpin_") as tmp:
        tmpdir = Path(tmp)
        input_csv, _ = _prepare_ohlcv_csv(
            tmpdir,
            data,
            open_=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            taker_buy_volume=taker_buy_volume,
            timestamp=timestamp,
        )
        args = [
            "--input",
            str(input_csv),
            "--window",
            str(int(window)),
            "--mode",
            str(mode),
            "--threads",
            str(int(threads)),
        ]
        if bucket_volume is not None:
            args.extend(["--bucket-volume", f"{float(bucket_volume):.17g}"])
        if df is not None:
            args.extend(["--df", f"{float(df):.17g}"])
        if open_to_close:
            args.append("--open-to-close")
        raw = _run_cli_json("vpin", args, bin_path=bin_path, tmpdir=tmpdir)
        return _enrich_vpin(raw)


def estimate_liquidity(
    data: Any = None,
    *,
    open_: Sequence[float] | np.ndarray | None = None,
    high: Sequence[float] | np.ndarray | None = None,
    low: Sequence[float] | np.ndarray | None = None,
    close: Sequence[float] | np.ndarray | None = None,
    volume: Sequence[float] | np.ndarray | None = None,
    asset: Sequence[Any] | np.ndarray | None = None,
    date: Sequence[Any] | np.ndarray | None = None,
    panel: bool | None = None,
    overnight: str = "additive",
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Estimate Roll (1984), Corwin-Schultz (2012), Abdi-Ranaldo (2017) & Amihud (2002).

    Supports both single-asset OHLCV series and multi-asset daily panels. When
    ``panel=None`` and in-memory data contains an ``asset``/``symbol`` column
    with two or more assets, panel mode is enabled automatically.
    """
    with tempfile.TemporaryDirectory(prefix="microstruct_liq_") as tmp:
        tmpdir = Path(tmp)
        input_csv, detected_panel = _prepare_ohlcv_csv(
            tmpdir,
            data,
            open_=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            asset=asset,
            timestamp=date,
            require_panel_cols=bool(panel),
        )
        use_panel = detected_panel if panel is None else bool(panel)
        args = [
            "--input",
            str(input_csv),
            "--overnight",
            str(overnight),
            "--threads",
            str(int(threads)),
        ]
        if use_panel:
            args.append("--panel")
        raw = _run_cli_json("liquidity", args, bin_path=bin_path, tmpdir=tmpdir)
        if use_panel:
            return _enrich_liquidity_panel(raw)
        return _enrich_liquidity_single(raw)


def estimate_discovery(
    prices: Any,
    *,
    venue_names: Sequence[str] | None = None,
    timestamps: Sequence[Any] | np.ndarray | None = None,
    lags: int | None = None,
    aic: int | None = None,
    bic: int | None = None,
    hqic: int | None = None,
    intercept: bool = True,
    mle_dof: bool = False,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Estimate Hasbrouck (1995), Gonzalo-Granger (1995), and Lien-Shrestha (2009) shares.

    Parameters
    ----------
    prices : 2D ndarray, DataFrame, dict, or CSV path
        Synchronous ``(T, N)`` log-price matrix across ``N >= 2`` trading venues
        (or a CSV/DataFrame with a leading timestamp column followed by venue columns).
    venue_names : sequence of str, optional
        Venue names matching the columns of a 2D array input.
    lags, aic, bic, hqic : int, optional
        Mutually exclusive VECM lag specification (fixed ``K`` or max lag for IC search).
    intercept : bool, default True
        Include VECM intercept term (pass ``False`` for ``--no-intercept``).
    mle_dof : bool, default False
        Use MLE covariance divisor ``T_eff`` instead of finite-sample ``T_eff - P``.
    threads : int, default 0
        Worker threads (``0`` uses all available cores).
    """
    lag_opts = [x is not None for x in (lags, aic, bic, hqic)]
    if sum(lag_opts) > 1:
        raise ValueError("Specify at most one of `lags`, `aic`, `bic`, or `hqic`.")

    with tempfile.TemporaryDirectory(prefix="microstruct_disc_") as tmp:
        tmpdir = Path(tmp)
        if isinstance(prices, _PATH_TYPES):
            input_csv = Path(prices)
        else:
            input_csv = tmpdir / "venues.csv"
            if _is_dataframe(prices) or isinstance(prices, Mapping):
                cols = (
                    _dataframe_columns(prices)
                    if _is_dataframe(prices)
                    else {str(k): np.asarray(v) for k, v in prices.items()}
                )
                first_col = next(iter(cols))
                if first_col.strip().lower() not in ("timestamp", "time", "date", "datetime", "open_time"):
                    n = len(cols[first_col])
                    ts = np.arange(n, dtype=np.int64) if timestamps is None else np.asarray(timestamps)
                    cols = {"timestamp": ts, **cols}
                _write_columns_csv(input_csv, cols)
            else:
                mat = np.asarray(prices, dtype=np.float64)
                if mat.ndim != 2 or mat.shape[1] < 2:
                    raise ValueError(
                        f"`prices` must be a 2D array of shape (T, N >= 2); got {mat.shape}."
                    )
                n_rows, n_venues = mat.shape
                names = (
                    [f"venue_{i}" for i in range(n_venues)]
                    if venue_names is None
                    else [str(v) for v in venue_names]
                )
                if len(names) != n_venues:
                    raise ValueError(
                        f"`venue_names` length ({len(names)}) must match columns ({n_venues})."
                    )
                ts = np.arange(n_rows, dtype=np.int64) if timestamps is None else np.asarray(timestamps)
                cols = {"timestamp": ts}
                for idx, name in enumerate(names):
                    cols[name] = mat[:, idx]
                _write_columns_csv(input_csv, cols)

        args = ["--input", str(input_csv), "--threads", str(int(threads))]
        if lags is not None:
            args.extend(["--lags", str(int(lags))])
        elif aic is not None:
            args.extend(["--aic", str(int(aic))])
        elif bic is not None:
            args.extend(["--bic", str(int(bic))])
        elif hqic is not None:
            args.extend(["--hqic", str(int(hqic))])
        if not intercept:
            args.append("--no-intercept")
        if mle_dof:
            args.append("--mle-dof")
        raw = _run_cli_json("discovery", args, bin_path=bin_path, tmpdir=tmpdir)
        return _enrich_discovery(raw)


def estimate_volatility(
    prices: Any,
    *,
    kernel: str = "parzen",
    bandwidth: float | None = None,
    jitter: int | None = None,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Estimate BNHLS (2008/2009) Realized Kernel & BNS (2004/2006) Bipower Variation.

    Parameters
    ----------
    prices : 1D ndarray/sequence, DataFrame, dict, or CSV path
        Strictly positive intraday price levels (or OHLCV CSV/DataFrame/dict).
    kernel : {"parzen", "bartlett", "cubic", "th2"}, default "parzen"
        Realized kernel weight function.
    bandwidth : float, optional
        Fixed bandwidth ``H`` (``None`` uses optimal BNHLS plug-in ``H*``).
    jitter : int, optional
        Endpoint jittering window ``M``.
    threads : int, default 0
        Worker threads (``0`` uses all available cores).
    """
    with tempfile.TemporaryDirectory(prefix="microstruct_vol_") as tmp:
        tmpdir = Path(tmp)
        if isinstance(prices, _PATH_TYPES):
            input_csv = Path(prices)
        elif _is_dataframe(prices) or isinstance(prices, Mapping):
            input_csv, _ = _prepare_ohlcv_csv(tmpdir, prices)
        else:
            arr = np.asarray(prices, dtype=np.float64)
            if arr.ndim == 1:
                input_csv, _ = _prepare_ohlcv_csv(tmpdir, close=arr)
            else:
                input_csv, _ = _prepare_ohlcv_csv(tmpdir, arr)

        args = [
            "--input",
            str(input_csv),
            "--kernel",
            str(kernel),
            "--threads",
            str(int(threads)),
        ]
        if bandwidth is not None:
            args.extend(["--bandwidth", f"{float(bandwidth):.17g}"])
        if jitter is not None:
            args.extend(["--jitter", str(int(jitter))])
        raw = _run_cli_json("volatility", args, bin_path=bin_path, tmpdir=tmpdir)
        return _enrich_volatility(raw)


def estimate(
    data: Any,
    *,
    estimator: str = "auto",
    lags: int | None = None,
    bucket_volume: float | None = None,
    window: int | None = None,
    bandwidth: float | None = None,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``microstruct estimate`` with automatic schema detection on any supported table."""
    with tempfile.TemporaryDirectory(prefix="microstruct_est_") as tmp:
        tmpdir = Path(tmp)
        if isinstance(data, _PATH_TYPES):
            input_csv = Path(data)
        elif _is_dataframe(data):
            input_csv = tmpdir / "input.csv"
            data.to_csv(input_csv, index=False)
        elif isinstance(data, Mapping):
            input_csv = tmpdir / "input.csv"
            _write_columns_csv(input_csv, data)
        else:
            raise TypeError(
                "`estimate` requires a CSV path, pandas DataFrame, or column dict."
            )

        args = [
            "--input",
            str(input_csv),
            "--estimator",
            str(estimator),
            "--threads",
            str(int(threads)),
        ]
        if lags is not None:
            args.extend(["--lags", str(int(lags))])
        if bucket_volume is not None:
            args.extend(["--bucket-volume", f"{float(bucket_volume):.17g}"])
        if window is not None:
            args.extend(["--window", str(int(window))])
        if bandwidth is not None:
            args.extend(["--bandwidth", f"{float(bandwidth):.17g}"])

        raw = _run_cli_json("estimate", args, bin_path=bin_path, tmpdir=tmpdir)
        est = raw.get("estimates", {})
        if isinstance(est, dict):
            if "pin" in est:
                est["pin"] = _enrich_pin_single(est["pin"])
            if "vpin" in est:
                est["vpin"] = _enrich_vpin(est["vpin"])
            if "liquidity" in est and "corwin_schultz_spread" in est["liquidity"]:
                est["liquidity"] = _enrich_liquidity_single(est["liquidity"])
            if "discovery" in est:
                est["discovery"] = _enrich_discovery(est["discovery"])
            if "volatility" in est:
                est["volatility"] = _enrich_volatility(est["volatility"])
        return raw


def demo(
    *,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``microstruct demo --json`` across all 5 synthetic microstructure families."""
    with tempfile.TemporaryDirectory(prefix="microstruct_demo_") as tmp:
        raw = _run_cli_json(
            "demo",
            ["--json", "--threads", str(int(threads))],
            bin_path=bin_path,
            tmpdir=Path(tmp),
        )
    if "pin" in raw:
        raw["pin"] = _enrich_pin_single(raw["pin"])
    if "vpin_normal" in raw:
        raw["vpin_normal"] = _enrich_vpin(raw["vpin_normal"])
    if "vpin_student_t" in raw:
        raw["vpin_student_t"] = _enrich_vpin(raw["vpin_student_t"])
    if "discovery" in raw:
        raw["discovery"] = _enrich_discovery(raw["discovery"])
    if "volatility" in raw:
        raw["volatility"] = _enrich_volatility(raw["volatility"])
    return raw


class MicrostructClient:
    """Stateful helper pinning a specific ``microstruct`` binary path and thread count."""

    def __init__(
        self,
        bin_path: str | os.PathLike[str] | None = None,
        *,
        threads: int = 0,
    ) -> None:
        self.bin_path = find_binary(bin_path)
        self.threads = int(threads)

    def pin(self, buys: Any, sells: Any = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate_pin(buys, sells, bin_path=self.bin_path, **kwargs)

    def vpin(self, data: Any = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate_vpin(data, bin_path=self.bin_path, **kwargs)

    def liquidity(self, data: Any = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate_liquidity(data, bin_path=self.bin_path, **kwargs)

    def discovery(self, prices: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate_discovery(prices, bin_path=self.bin_path, **kwargs)

    def volatility(self, prices: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate_volatility(prices, bin_path=self.bin_path, **kwargs)

    def estimate(self, data: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return estimate(data, bin_path=self.bin_path, **kwargs)

    def demo(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("threads", self.threads)
        return demo(bin_path=self.bin_path, **kwargs)


if __name__ == "__main__":
    import doctest

    failures, tests = doctest.testmod(verbose=False)
    if failures:
        raise SystemExit(f"doctest failed: {failures}/{tests} failures")

    client = MicrostructClient(threads=2)
    res = client.demo()
    print(f"microstruct binary : {client.bin_path}")
    print(f"doctests passed    : {tests}/{tests}")
    print(f"PIN MLE            : {res['pin']['pin']:.6f} (SE = {res['pin']['se_pin']:.6f})")
    print(f"VPIN (Normal)      : mean = {res['vpin_normal']['mean_vpin']:.4f}")
    print(f"Discovery Hasbrouck: {dict(zip(res['discovery']['venues'], np.round(res['discovery']['hasbrouck_mid'], 4)))}")
    print(f"Parzen RK / BV     : {res['volatility']['realized_kernel']:.6e} / {res['volatility']['bipower_variation']:.6e}")
