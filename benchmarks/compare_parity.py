#!/usr/bin/env python3
"""Parity and performance comparison harness: microstruct-rs vs independent Python oracle.

Runs both the compiled release Rust CLI (`microstruct`) and `bench_python.py` across
all parity and scale datasets, recursively checks every numerical field against the
1e-8 parity tolerance target (handling sign ambiguity on `alpha_perp` / `psi`), and
emits a clean JSON parity + speedup summary to stdout and `benchmarks/parity_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
PYTHON_RESULTS = REPO_ROOT / "benchmarks" / "python_results.json"
DEFAULT_SUMMARY = REPO_ROOT / "benchmarks" / "parity_summary.json"
DEFAULT_TOL = 1e-8

# Only solver-trajectory counters and wall-clock timing fields are skipped from numerical parity.
SKIP_KEYS = {
    "n_starts_converged",
    "best_iterations",
    "elapsed_ms",
    "io_ms",
    "compute_ms",
    "cold_compute_ms",
    "cold_e2e_ms",
    "median_warm_ms",
    "min_warm_ms",
    "max_warm_ms",
    "median_e2e_ms",
    "median_ms",
    "warm_runs_ms",
}

# Structural discrete fields that must match identically between Rust and Python.
EXACT_KEYS = {
    "asset",
    "venue",
    "venue_index",
    "n_days",
    "n_obs",
    "n_assets",
    "n_returns",
    "n_bars_processed",
    "n_buckets_completed",
    "n_vpin_obs",
    "n_venues",
    "t_eff",
    "n_regressors",
    "n_starts_total",
    "n_starts_feasible",
    "n_permutations_evaluated",
    "max_lag_used",
    "amihud_valid_days",
    "amihud_zero_volume_days",
    "count",
    "exact_permutations",
    "at_boundary",
    "window_buckets",
    "lags",
}

# Vectors defined only up to a global +/-1 sign flip.
SIGN_INVARIANT_VECS = {"alpha_perp", "psi"}


def resolve_rust_bin() -> Path:
    env_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if env_target:
        candidates.append(Path(env_target) / "release" / "microstruct")
    candidates.append(REPO_ROOT / "target" / "release" / "microstruct")
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "Compiled release binary 'microstruct' not found in: "
        + ", ".join(str(c) for c in candidates)
    )


def compare_values(
    rust_val: Any,
    py_val: Any,
    path: str,
    tol: float,
    failures: list[dict[str, Any]],
    stats_acc: dict[str, Any],
) -> None:
    leaf = path.split(".")[-1].split("[")[0]
    if leaf in SKIP_KEYS:
        return
    if leaf in EXACT_KEYS:
        stats_acc["n_exact_checked"] = stats_acc.get("n_exact_checked", 0) + 1
        if rust_val != py_val:
            failures.append(
                {"field": path, "rust": rust_val, "python": py_val, "reason": "exact_value_mismatch"}
            )
        return

    if rust_val is None and py_val is None:
        return
    if rust_val is None or py_val is None:
        failures.append({"field": path, "rust": rust_val, "python": py_val, "reason": "null_mismatch"})
        return

    if isinstance(rust_val, bool) or isinstance(py_val, bool):
        if rust_val != py_val:
            failures.append({"field": path, "rust": rust_val, "python": py_val, "reason": "bool_mismatch"})
        return

    if isinstance(rust_val, (int, float)) and isinstance(py_val, (int, float)):
        rv = float(rust_val)
        pv = float(py_val)
        abs_diff = abs(rv - pv)
        scale = max(1.0, abs(rv), abs(pv))
        rel_diff = abs_diff / scale
        stats_acc["n_compared"] += 1
        if abs_diff > stats_acc["max_abs_diff"]:
            stats_acc["max_abs_diff"] = abs_diff
            stats_acc["max_abs_field"] = path
        if rel_diff > stats_acc["max_rel_diff"]:
            stats_acc["max_rel_diff"] = rel_diff
            stats_acc["max_rel_field"] = path
        if not math.isfinite(abs_diff) or (abs_diff > tol and rel_diff > tol):
            failures.append(
                {
                    "field": path,
                    "rust": rv,
                    "python": pv,
                    "abs_diff": abs_diff,
                    "rel_diff": rel_diff,
                }
            )
        return

    if isinstance(rust_val, list) and isinstance(py_val, list):
        if len(rust_val) != len(py_val):
            failures.append(
                {
                    "field": path,
                    "rust_len": len(rust_val),
                    "python_len": len(py_val),
                    "reason": "list_length_mismatch",
                }
            )
            return
        if leaf in SIGN_INVARIANT_VECS and all(isinstance(x, (int, float)) for x in rust_val):
            diff_pos = max(abs(float(a) - float(b)) for a, b in zip(rust_val, py_val))
            diff_neg = max(abs(float(a) + float(b)) for a, b in zip(rust_val, py_val))
            aligned_py = py_val if diff_pos <= diff_neg else [-float(b) for b in py_val]
            for i, (a, b) in enumerate(zip(rust_val, aligned_py)):
                compare_values(a, b, f"{path}[{i}]", tol, failures, stats_acc)
            return
        for i, (a, b) in enumerate(zip(rust_val, py_val)):
            compare_values(a, b, f"{path}[{i}]", tol, failures, stats_acc)
        return

    if isinstance(rust_val, dict) and isinstance(py_val, dict):
        rust_keys = {k for k in rust_val if k not in SKIP_KEYS}
        py_keys = {k for k in py_val if k not in SKIP_KEYS}
        if rust_keys != py_keys:
            failures.append(
                {
                    "field": path or "<root>",
                    "missing_in_rust": sorted(py_keys - rust_keys),
                    "missing_in_python": sorted(rust_keys - py_keys),
                    "reason": "nested_schema_mismatch",
                }
            )
        shared_keys = sorted(rust_keys & py_keys)
        for k in shared_keys:
            compare_values(rust_val[k], py_val[k], f"{path}.{k}" if path else k, tol, failures, stats_acc)
        return


def run_rust_cli(rust_bin: Path, cmd: str, csv_path: Path, extra_args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(rust_bin), cmd, "--input", str(csv_path), *extra_args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare microstruct-rs release CLI vs Python oracle")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--python-results", type=Path, default=PYTHON_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--skip-python", action="store_true", help="Reuse existing python_results.json")
    args = parser.parse_args()

    rust_bin = resolve_rust_bin()

    if not args.skip_python:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "bench_python.py"),
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.python_results),
                "--scale-runs",
                str(args.scale_runs),
            ],
            check=True,
        )

    py_data = json.loads(args.python_results.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {
        "rust_binary": str(rust_bin),
        "tolerance": args.tol,
        "all_passed": True,
        "parity": {},
        "benchmarks": {},
    }

    parity_files = ["parity.csv", "parity_hf.csv", "parity_discovery.csv"]
    scale_files = ["scale.csv", "scale_hf.csv", "scale_pin.csv", "scale_discovery.csv"]

    for fname in parity_files:
        fpath = args.data_dir / fname
        if not fpath.exists() or fname not in py_data["datasets"]:
            continue
        rust_out = run_rust_cli(rust_bin, "parity", fpath, [])
        py_est = py_data["datasets"][fname]["estimates"]
        rust_est = rust_out["parity"]

        failures: list[dict[str, Any]] = []
        acc: dict[str, Any] = {
            "n_compared": 0,
            "max_abs_diff": 0.0,
            "max_abs_field": None,
            "max_rel_diff": 0.0,
            "max_rel_field": None,
        }
        compare_values(rust_est, py_est, "", args.tol, failures, acc)

        missing_in_rust = sorted(set(py_est.keys()) - set(rust_est.keys()))
        missing_in_py = sorted(set(rust_est.keys()) - set(py_est.keys()))
        passed = (not failures) and (not missing_in_rust) and (not missing_in_py)
        if not passed:
            summary["all_passed"] = False

        summary["parity"][fname] = {
            "passed": passed,
            "families": sorted(rust_est.keys()),
            "missing_in_rust": missing_in_rust,
            "missing_in_python": missing_in_py,
            "n_fields_compared": acc["n_compared"],
            "max_abs_diff": acc["max_abs_diff"],
            "max_abs_field": acc["max_abs_field"],
            "max_rel_diff": acc["max_rel_diff"],
            "max_rel_field": acc["max_rel_field"],
            "n_failures": len(failures),
            "failures_sample": failures[:15],
        }

    for fname in scale_files:
        fpath = args.data_dir / fname
        if not fpath.exists() or fname not in py_data["datasets"]:
            continue
        rust_out = run_rust_cli(rust_bin, "bench", fpath, ["--runs", str(args.scale_runs)])
        py_entry = py_data["datasets"][fname]
        py_est = py_entry["estimates"]
        rust_est = rust_out["estimates"]

        failures = []
        acc = {
            "n_compared": 0,
            "max_abs_diff": 0.0,
            "max_abs_field": None,
            "max_rel_diff": 0.0,
            "max_rel_field": None,
        }
        compare_values(rust_est, py_est, "", args.tol, failures, acc)
        passed = len(failures) == 0
        if not passed:
            summary["all_passed"] = False

        r_io = float(rust_out["io_ms"])
        r_warm = float(rust_out["median_warm_ms"])
        r_e2e = float(rust_out["median_e2e_ms"])
        p_io = float(py_entry["io_ms"])
        p_comp = float(py_entry["median_compute_ms"])
        p_e2e = float(py_entry["median_e2e_ms"])

        summary["benchmarks"][fname] = {
            "n_rows": int(rust_out["n_rows"]),
            "n_assets": int(rust_out["n_assets"]),
            "threads": int(rust_out["threads"]),
            "rust_io_ms": r_io,
            "rust_median_warm_ms": r_warm,
            "rust_scale_ms_median": float(rust_out.get("scale_ms_median", r_warm)),
            "rust_threads_scaling": rust_out.get("threads_scaling"),
            "rust_median_e2e_ms": r_e2e,
            "python_io_ms": p_io,
            "python_median_compute_ms": p_comp,
            "python_median_e2e_ms": p_e2e,
            "python_peak_rss_mb": float(py_entry["peak_rss_mb"]),
            "speedup_compute": p_comp / r_warm if r_warm > 0.0 else None,
            "speedup_e2e": p_e2e / r_e2e if r_e2e > 0.0 else None,
            "parity_passed": passed,
            "n_fields_compared": acc["n_compared"],
            "max_abs_diff": acc["max_abs_diff"],
            "max_abs_field": acc["max_abs_field"],
            "max_rel_diff": acc["max_rel_diff"],
            "max_rel_field": acc["max_rel_field"],
            "failures_sample": failures[:15],
        }

    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
