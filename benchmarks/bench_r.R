#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for microstruct-rs.
#
# Uses ONLY pre-installed packages: base, stats, utils, parallel, data.table.
# Zero install.packages() calls. Pure base R JSON serializer (no jsonlite).
#
# Implements the exact specifications in docs/MATH_SPEC.md and
# benchmarks/bench_python.py:
#   1. Roll (1984), Corwin & Schultz (2012), Abdi & Ranaldo (2017), and
#      Amihud (2002) liquidity estimators (single-asset and multi-asset panel).
#   2. EKOP (1996) / Yan & Zhang (2012) PIN MLE with Lin & Ke (2011) log-sum-exp
#      factorization, 125-point moment-matched grid, Stirling-shifted objective,
#      exact analytical gradient, damped Newton polish, and Louis (1982)
#      observed Hessian delta-method standard errors.
#   3. ELO (2012) VPIN bulk-volume classification (Normal, Student-t df=0.25,
#      and exact taker-buy volume) with proportional volume bucketing.
#   4. Hasbrouck (1995) upper/lower/mid/mean Information Shares across all N!
#      permutations, Gonzalo & Granger (1995) Permanent-Transitory Component
#      Shares, and Lien & Shrestha (2009) Modified Information Shares via
#      cointegrated VECM with BIC lag selection.
#   5. BNHLS (2008/2009) Parzen/Bartlett Realized Kernel (optimal plug-in &
#      fixed bandwidth) and BNS (2004/2006) Bipower Variation, Tri-Power
#      Quarticity, and Huang & Tauchen (2005) jump tests.
#
# Reads benchmarks/data/parity.csv and benchmarks/data/scale.csv (plus
# parity_hf.csv and parity_discovery.csv when present and within time budget)
# and writes clean valid JSON to benchmarks/r_results.json.

suppressPackageStartupMessages({
  library(data.table)
})

# ---------------------------------------------------------------------------
# Mathematical Constants (matching docs/MATH_SPEC.md & bench_python.py)
# ---------------------------------------------------------------------------

SQRT2_PLUS_1 <- sqrt(2.0) + 1.0
CS_VOL_DENOM <- sqrt(8.0 * log(2.0))
C_STAR_PARZEN <- (80640.0 / 151.0)^0.2
BNS_THETA <- (pi * pi) / 4.0 + pi - 5.0
MU_4_3 <- (2.0^(2.0 / 3.0)) * exp(lgamma(7.0 / 6.0)) / sqrt(pi)
YZ_LEVELS <- c(0.1, 0.3, 0.5, 0.7, 0.9)

# ---------------------------------------------------------------------------
# Pure Base R JSON Serializer (RFC 8259, zero external packages)
# ---------------------------------------------------------------------------

as_json_array <- function(x) {
  structure(x, class = c("json_array", oldClass(x)))
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar <- function(v) {
  if (is.null(v) || length(v) == 0L) {
    return("null")
  }
  if (is.logical(v)) {
    if (is.na(v)) return("null")
    return(if (isTRUE(v)) "true" else "false")
  }
  if (is.integer(v)) {
    if (is.na(v)) return("null")
    return(sprintf("%d", v))
  }
  if (is.numeric(v)) {
    if (!is.finite(v)) return("null")
    return(sprintf("%.17g", as.double(v)))
  }
  if (is.character(v)) {
    if (is.na(v)) return("null")
    return(json_escape_string(v))
  }
  stop(sprintf("Unsupported scalar type for JSON: %s", paste(class(v), collapse = ",")))
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) {
    return("null")
  }
  pad <- paste(rep("  ", indent), collapse = "")
  pad_in <- paste(rep("  ", indent + 1L), collapse = "")

  if (inherits(x, "json_array")) {
    n <- length(x)
    if (n == 0L) return("[]")
    if (is.list(x)) {
      items <- vapply(x, function(el) to_json(el, indent + 1L), character(1L))
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad, "]"))
    }
    vals <- vapply(seq_len(n), function(i) json_format_scalar(x[i]), character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }

  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (n == 0L) {
      if (!is.null(nms)) return("{}")
      return("[]")
    }
    if (!is.null(nms)) {
      entries <- character(n)
      for (i in seq_len(n)) {
        k_str <- json_escape_string(nms[i])
        v_str <- to_json(x[[i]], indent + 1L)
        entries[i] <- paste0(pad_in, k_str, ": ", v_str)
      }
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad, "}"))
    } else {
      items <- vapply(x, function(el) to_json(el, indent + 1L), character(1L))
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad, "]"))
    }
  }

  if (length(x) == 1L) {
    return(json_format_scalar(x))
  }

  vals <- vapply(seq_along(x), function(i) json_format_scalar(x[i]), character(1L))
  paste0("[", paste(vals, collapse = ", "), "]")
}

# ---------------------------------------------------------------------------
# Path Resolution & Summary Helpers
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = TRUE)
    bench_dir <- dirname(script_path)
    return(dirname(bench_dir))
  }
  if (dir.exists(file.path("benchmarks", "data"))) {
    return(normalizePath(".", mustWork = TRUE))
  }
  if (dir.exists("data") && basename(normalizePath(".", mustWork = TRUE)) == "benchmarks") {
    return(dirname(normalizePath(".", mustWork = TRUE)))
  }
  normalizePath(".", mustWork = TRUE)
}

summary_stats <- function(x) {
  x <- as.double(x)
  n <- length(x)
  if (n == 0L) {
    return(list(count = 0L))
  }
  list(
    count = as.integer(n),
    mean = mean(x),
    median = stats::median(x),
    std = if (n >= 2L) stats::sd(x) else 0.0,
    min = min(x),
    max = max(x)
  )
}

# ---------------------------------------------------------------------------
# 1. Liquidity & Spreads: Roll, Corwin-Schultz, Abdi-Ranaldo, Amihud
# ---------------------------------------------------------------------------

estimate_roll <- function(closes, biased = FALSE) {
  returns <- diff(log(closes))
  t_ret <- length(returns)
  n_pairs <- t_ret - 1L
  r1 <- returns[-1L]
  r0 <- returns[-t_ret]
  if (!biased) {
    m1 <- mean(r1)
    m0 <- mean(r0)
    cov_val <- sum((r1 - m1) * (r0 - m0)) / as.double(n_pairs - 1L)
  } else {
    m <- mean(returns)
    cov_val <- sum((r1 - m) * (r0 - m)) / as.double(t_ret)
  }
  spread <- if (cov_val < 0.0) 2.0 * sqrt(-cov_val) else 0.0
  harris <- if (cov_val < 0.0) {
    2.0 * sqrt(-cov_val)
  } else if (cov_val > 0.0) {
    -2.0 * sqrt(cov_val)
  } else {
    0.0
  }
  list(
    spread = spread,
    harris_signed = harris,
    autocov = cov_val,
    n_return_pairs = as.integer(n_pairs)
  )
}

estimate_corwin_schultz <- function(highs, lows, closes, overnight = "additive") {
  n <- length(highs)
  log_hl <- log(highs / lows)
  hl_sq <- log_hl * log_hl
  beta <- hl_sq[-n] + hl_sq[-1L]

  h_t <- highs[-1L]
  l_t <- lows[-1L]
  c_prev <- closes[-n]
  if (overnight == "none") {
    h_star <- h_t
    l_star <- l_t
  } else if (overnight == "additive") {
    h_star <- h_t
    l_star <- l_t
    gap_up <- l_t > c_prev
    gap_dn <- h_t < c_prev
    if (any(gap_up)) {
      h_star[gap_up] <- h_t[gap_up] - (l_t[gap_up] - c_prev[gap_up])
      l_star[gap_up] <- c_prev[gap_up]
    }
    if (any(gap_dn)) {
      h_star[gap_dn] <- c_prev[gap_dn]
      l_star[gap_dn] <- l_t[gap_dn] + (c_prev[gap_dn] - h_t[gap_dn])
    }
  } else if (overnight == "multiplicative") {
    h_star <- h_t
    l_star <- l_t
    gap_up <- l_t > c_prev
    gap_dn <- h_t < c_prev
    if (any(gap_up)) {
      h_star[gap_up] <- h_t[gap_up] * (c_prev[gap_up] / l_t[gap_up])
      l_star[gap_up] <- c_prev[gap_up]
    }
    if (any(gap_dn)) {
      h_star[gap_dn] <- c_prev[gap_dn]
      l_star[gap_dn] <- l_t[gap_dn] * (c_prev[gap_dn] / h_t[gap_dn])
    }
  } else {
    stop(sprintf("Unknown overnight adjustment: %s", overnight))
  }

  h2 <- pmax(highs[-n], h_star)
  l2 <- pmin(lows[-n], l_star)
  log_hl2 <- log(h2 / l2)
  gamma <- log_hl2 * log_hl2

  sqrt_beta <- sqrt(beta)
  sqrt_gamma <- sqrt(gamma)
  alpha <- SQRT2_PLUS_1 * (sqrt_beta - sqrt_gamma)
  s_raw <- 2.0 * tanh(0.5 * alpha)
  s_trunc <- pmax(0.0, s_raw)
  vol <- pmax(0.0, SQRT2_PLUS_1 * (sqrt(2.0 * gamma) - sqrt_beta) / CS_VOL_DENOM)

  list(
    mean_spread = mean(s_trunc),
    mean_untruncated = mean(s_raw),
    mean_vol = mean(vol),
    frac_neg = mean(s_raw < 0.0)
  )
}

estimate_abdi_ranaldo <- function(highs, lows, closes) {
  n <- length(closes)
  eta <- 0.5 * (log(highs) + log(lows))
  cc <- log(closes)
  v <- 4.0 * (cc[-n] - eta[-n]) * (cc[-n] - eta[-1L])
  daily_s <- sqrt(pmax(0.0, v))
  mean_v <- mean(v)
  list(
    spread_two_day = mean(daily_s),
    spread_pooled = sqrt(max(0.0, mean_v)),
    mean_var_proxy = mean_v,
    frac_neg = mean(v < 0.0)
  )
}

estimate_amihud <- function(closes, volumes, scale = 1e6, compute_median = TRUE) {
  n <- length(closes)
  r <- (closes[-1L] - closes[-n]) / closes[-n]
  dvol <- closes[-1L] * volumes[-1L]
  mask <- dvol > 0.0
  n_zero <- sum(!mask)
  ratios <- abs(r[mask]) / dvol[mask]
  raw <- mean(ratios)
  med <- if (compute_median) stats::median(scale * ratios) else NULL
  list(
    illiq = scale * raw,
    raw = raw,
    median = med,
    n_valid_days = as.integer(length(ratios)),
    n_zero_volume_days = as.integer(n_zero)
  )
}

run_single_liquidity <- function(highs, lows, closes, volumes, parity_mode = TRUE) {
  roll <- estimate_roll(closes, biased = FALSE)
  cs <- estimate_corwin_schultz(highs, lows, closes, overnight = "additive")
  ar <- estimate_abdi_ranaldo(highs, lows, closes)
  out <- list(
    n_obs = as.integer(length(closes)),
    roll_spread = roll$spread,
    roll_harris_signed = roll$harris_signed,
    roll_autocov = roll$autocov,
    corwin_schultz_spread = cs$mean_spread,
    corwin_schultz_untruncated = cs$mean_untruncated,
    corwin_schultz_vol = cs$mean_vol,
    corwin_schultz_frac_neg = cs$frac_neg,
    abdi_ranaldo_two_day = ar$spread_two_day,
    abdi_ranaldo_pooled = ar$spread_pooled,
    abdi_ranaldo_mean_var_proxy = ar$mean_var_proxy,
    abdi_ranaldo_frac_neg = ar$frac_neg
  )
  if (parity_mode) {
    roll_b <- estimate_roll(closes, biased = TRUE)
    cs_none <- estimate_corwin_schultz(highs, lows, closes, overnight = "none")
    out$roll_spread_biased <- roll_b$spread
    out$roll_autocov_biased <- roll_b$autocov
    out$corwin_schultz_no_overnight <- cs_none$mean_spread
  }
  if (sum(pmax(volumes, 0.0)) > 0.0) {
    am <- estimate_amihud(closes, volumes, scale = 1e6, compute_median = TRUE)
    out$amihud_illiq <- am$illiq
    out$amihud_raw <- am$raw
    out$amihud_median <- am$median
    out$amihud_valid_days <- am$n_valid_days
    out$amihud_zero_volume_days <- am$n_zero_volume_days
  }
  out
}

# Fast contiguous-block splitter (preserves order of first appearance like Python).
split_asset_groups <- function(assets) {
  n <- length(assets)
  if (n == 0L) return(list(labels = character(0L), starts = integer(0L), ends = integer(0L), idxs = NULL))
  changes <- which(assets[-1L] != assets[-n]) + 1L
  starts <- c(1L, changes)
  ends <- c(changes - 1L, n)
  labels <- assets[starts]
  if (length(labels) == length(unique(labels))) {
    return(list(labels = labels, starts = starts, ends = ends, idxs = NULL))
  }
  uniq <- unique(assets)
  idxs <- split(seq_len(n), factor(assets, levels = uniq))
  list(labels = uniq, starts = NULL, ends = NULL, idxs = idxs)
}

run_panel_liquidity <- function(assets, highs, lows, closes, volumes, include_details = FALSE) {
  grp <- split_asset_groups(assets)
  n_assets <- length(grp$labels)

  # Precompute vectorized log-transforms once across the entire panel for speed.
  if (!include_details && !is.null(grp$starts)) {
    n_tot <- length(closes)
    log_c <- log(closes)
    log_h <- log(highs)
    log_l <- log(lows)
    log_hl_sq <- (log_h - log_l)^2
    eta_all <- 0.5 * (log_h + log_l)

    starts <- grp$starts
    ends <- grp$ends

    # Row-shifted vectors (valid inside each contiguous asset block).
    r_log <- c(NA_real_, diff(log_c))
    r_smp <- c(NA_real_, (closes[-1L] - closes[-n_tot]) / closes[-n_tot])
    dvol_all <- closes * volumes
    beta_all <- c(NA_real_, log_hl_sq[-n_tot] + log_hl_sq[-1L])

    h_t <- highs[-1L]
    l_t <- lows[-1L]
    c_prev <- closes[-n_tot]
    h_star <- h_t
    l_star <- l_t
    gap_up <- l_t > c_prev
    gap_dn <- h_t < c_prev
    if (any(gap_up)) {
      h_star[gap_up] <- h_t[gap_up] - (l_t[gap_up] - c_prev[gap_up])
      l_star[gap_up] <- c_prev[gap_up]
    }
    if (any(gap_dn)) {
      h_star[gap_dn] <- c_prev[gap_dn]
      l_star[gap_dn] <- l_t[gap_dn] + (c_prev[gap_dn] - h_t[gap_dn])
    }
    h2 <- pmax(highs[-n_tot], h_star)
    l2 <- pmin(lows[-n_tot], l_star)
    gamma_all <- c(NA_real_, (log(h2 / l2))^2)
    sqrt_beta_all <- sqrt(beta_all)
    sqrt_gamma_all <- sqrt(gamma_all)
    alpha_cs <- SQRT2_PLUS_1 * (sqrt_beta_all - sqrt_gamma_all)
    s_cs_raw_all <- 2.0 * tanh(0.5 * alpha_cs)
    s_cs_all <- pmax(0.0, s_cs_raw_all)
    v_cs_all <- pmax(0.0, SQRT2_PLUS_1 * (sqrt(2.0 * gamma_all) - sqrt_beta_all) / CS_VOL_DENOM)

    v_ar_all <- c(4.0 * (log_c[-n_tot] - eta_all[-n_tot]) * (log_c[-n_tot] - eta_all[-1L]), NA_real_)
    s_ar_all <- sqrt(pmax(0.0, v_ar_all))

    am_ratio_all <- rep(NA_real_, n_tot)
    pos_dvol <- dvol_all > 0.0
    pos_dvol[starts] <- FALSE
    am_ratio_all[pos_dvol] <- abs(r_smp[pos_dvol]) / dvol_all[pos_dvol]

    # Vectorized data.table aggregation (full workload parity with Rust/Python/Stata:
    # computes Roll, CS spread + untruncated + vol, AR two-day + pooled, and Amihud mean + median).
    asset_id <- rep.int(seq_len(n_assets), times = ends - starts + 1L)
    # Mark boundary rows invalid for 1-lag / 2-day terms.
    r_log[starts] <- NA_real_
    s_cs_raw_all[starts] <- NA_real_
    s_cs_all[starts] <- NA_real_
    v_cs_all[starts] <- NA_real_
    v_ar_all[ends] <- NA_real_
    s_ar_all[ends] <- NA_real_

    r_prev <- c(NA_real_, r_log[-n_tot])
    r_prev[starts] <- NA_real_

    dt_agg <- data.table::data.table(
      aid = asset_id,
      r1 = r_log,
      r0 = r_prev,
      s_cs = s_cs_all,
      s_cs_raw = s_cs_raw_all,
      v_cs = v_cs_all,
      v_ar = v_ar_all,
      s_ar = s_ar_all,
      am_r = am_ratio_all
    )
    res <- dt_agg[, {
      ok_r <- !is.na(r0) & !is.na(r1)
      r1_v <- r1[ok_r]
      r0_v <- r0[ok_r]
      n_p <- length(r1_v)
      cov_v <- sum((r1_v - mean(r1_v)) * (r0_v - mean(r0_v))) / as.double(n_p - 1L)
      m_v_ar <- mean(v_ar, na.rm = TRUE)
      am_valid <- am_r[!is.na(am_r)]
      list(
        roll_spread = if (cov_v < 0.0) 2.0 * sqrt(-cov_v) else 0.0,
        cs = mean(s_cs, na.rm = TRUE),
        cs_raw = mean(s_cs_raw, na.rm = TRUE),
        cs_vol = mean(v_cs, na.rm = TRUE),
        ar2 = mean(s_ar, na.rm = TRUE),
        arp = sqrt(max(0.0, m_v_ar)),
        am = 1e6 * mean(am_valid),
        am_med = 1e6 * stats::median(am_valid)
      )
    }, by = aid]

    return(list(
      n_assets = as.integer(n_assets),
      roll_spread_summary = summary_stats(res$roll_spread),
      corwin_schultz_summary = summary_stats(res$cs),
      abdi_ranaldo_two_day_summary = summary_stats(res$ar2),
      abdi_ranaldo_pooled_summary = summary_stats(res$arp),
      amihud_illiq_summary = summary_stats(res$am)
    ))
  }

  roll_vals <- numeric(n_assets)
  cs_vals <- numeric(n_assets)
  ar2_vals <- numeric(n_assets)
  arp_vals <- numeric(n_assets)
  am_vals <- numeric(n_assets)
  details <- if (include_details) vector("list", n_assets) else NULL

  for (i in seq_len(n_assets)) {
    sym <- grp$labels[i]
    if (!is.null(grp$starts)) {
      idx <- grp$starts[i]:grp$ends[i]
    } else {
      idx <- grp$idxs[[i]]
    }
    h <- highs[idx]
    l <- lows[idx]
    cc <- closes[idx]
    v <- volumes[idx]
    roll <- estimate_roll(cc, biased = FALSE)
    cs <- estimate_corwin_schultz(h, l, cc, overnight = "additive")
    ar <- estimate_abdi_ranaldo(h, l, cc)
    am <- estimate_amihud(cc, v, scale = 1e6, compute_median = include_details)
    roll_vals[i] <- roll$spread
    cs_vals[i] <- cs$mean_spread
    ar2_vals[i] <- ar$spread_two_day
    arp_vals[i] <- ar$spread_pooled
    am_vals[i] <- am$illiq
    if (include_details) {
      details[[i]] <- list(
        asset = sym,
        n_days = as.integer(length(cc)),
        roll_spread = roll$spread,
        roll_harris_signed = roll$harris_signed,
        roll_autocov = roll$autocov,
        corwin_schultz_spread = cs$mean_spread,
        corwin_schultz_untruncated = cs$mean_untruncated,
        corwin_schultz_vol = cs$mean_vol,
        abdi_ranaldo_two_day = ar$spread_two_day,
        abdi_ranaldo_pooled = ar$spread_pooled,
        abdi_ranaldo_mean_var_proxy = ar$mean_var_proxy,
        amihud_illiq = am$illiq,
        amihud_median = am$median,
        amihud_valid_days = am$n_valid_days
      )
    }
  }

  out <- list(
    n_assets = as.integer(n_assets),
    roll_spread_summary = summary_stats(roll_vals),
    corwin_schultz_summary = summary_stats(cs_vals),
    abdi_ranaldo_two_day_summary = summary_stats(ar2_vals),
    abdi_ranaldo_pooled_summary = summary_stats(arp_vals),
    amihud_illiq_summary = summary_stats(am_vals)
  )
  if (include_details) {
    out$assets <- as_json_array(details)
  }
  out
}

# ---------------------------------------------------------------------------
# 2. High-Frequency Realized Kernel & Bipower Variation
# ---------------------------------------------------------------------------

kernel_weight <- function(kernel, x) {
  ax <- abs(as.double(x))
  if (kernel == "parzen") {
    d <- 1.0 - ax
    return(ifelse(
      ax <= 0.5,
      1.0 - 6.0 * ax * ax + 6.0 * ax * ax * ax,
      ifelse(ax < 1.0, 2.0 * d * d * d, 0.0)
    ))
  }
  if (kernel == "bartlett") {
    return(ifelse(ax < 1.0, 1.0 - ax, 0.0))
  }
  if (kernel == "cubic") {
    return(ifelse(ax < 1.0, 1.0 - 3.0 * ax * ax + 2.0 * ax * ax * ax, 0.0))
  }
  if (kernel == "th2") {
    return(ifelse(ax < 1.0, sin(0.5 * pi * (1.0 - ax)^2)^2, 0.0))
  }
  stop(sprintf("Unknown kernel: %s", kernel))
}

estimate_realized_kernel <- function(log_prices, kernel = "parzen", fixed_bandwidth = NULL) {
  returns <- diff(log_prices)
  n <- length(returns)
  rv <- sum(returns * returns)

  if (!is.null(fixed_bandwidth)) {
    bw <- as.double(fixed_bandwidth)
    omega_sq <- NULL
    iv_est <- NULL
    xi_sq <- NULL
  } else {
    omega_sq <- rv / (2.0 * as.double(n))
    step_s <- max(1L, min(20L, n %/% 20L))
    sparse_rvs <- numeric(step_s)
    n_sparse <- 0L
    n_lp <- length(log_prices)
    for (offset in seq_len(step_s)) {
      idx <- seq.int(offset, n_lp, by = step_s)
      if (length(idx) >= 2L) {
        d <- diff(log_prices[idx])
        n_sparse <- n_sparse + 1L
        sparse_rvs[n_sparse] <- sum(d * d)
      }
    }
    iv_est <- if (n_sparse > 0L) mean(sparse_rvs[seq_len(n_sparse)]) else rv
    if (iv_est <= 0.0 || omega_sq <= 0.0) {
      xi_sq <- 0.0
      h_raw <- 0.0
    } else {
      xi_sq <- omega_sq / iv_est
      h_raw <- C_STAR_PARZEN * (xi_sq^0.4) * (as.double(n)^0.6)
    }
    cap <- as.double(min(n %/% 2L, max(0L, n - 1L)))
    bw <- max(0.0, min(cap, h_raw))
  }

  if (bw <= 0.0 || n <= 1L) {
    max_lag <- 0L
    rk <- rv
  } else {
    max_lag <- min(n - 1L, max(0L, as.integer(ceiling(bw + 1.0)) - 1L))
    if (max_lag == 0L) {
      rk <- rv
    } else {
      lags <- seq_len(max_lag)
      weights <- kernel_weight(kernel, as.double(lags) / (bw + 1.0))
      weighted_sum <- 0.0
      for (h_idx in lags) {
        w <- weights[h_idx]
        if (w != 0.0) {
          ac <- sum(returns[(h_idx + 1L):n] * returns[1L:(n - h_idx)])
          weighted_sum <- weighted_sum + 2.0 * w * ac
        }
      }
      rk <- rv + weighted_sum
      if (kernel %in% c("parzen", "bartlett") && rk < 0.0 && rk > -1e-13 * max(rv, 1e-30)) {
        rk <- 0.0
      }
    }
  }

  list(
    n_returns = as.integer(n),
    realized_variance = rv,
    realized_kernel = rk,
    bandwidth = bw,
    max_lag_used = as.integer(max_lag),
    noise_variance_est = omega_sq,
    preliminary_iv_est = iv_est,
    xi_squared = xi_sq
  )
}

estimate_bipower <- function(returns) {
  n <- length(returns)
  nf <- as.double(n)
  rv <- sum(returns * returns)
  abs_r <- abs(returns)
  bv <- 0.5 * pi * (nf / (nf - 1.0)) * sum(abs_r[-1L] * abs_r[-n])
  bv_stag <- 0.5 * pi * (nf / (nf - 2.0)) * sum(abs_r[3L:n] * abs_r[1L:(n - 2L)])
  a43 <- abs_r^(4.0 / 3.0)
  tpq_raw <- sum(a43[3L:n] * a43[2L:(n - 1L)] * a43[1L:(n - 2L)])
  tpq <- nf * (MU_4_3^-3) * (nf / (nf - 2.0)) * tpq_raw
  jump_var <- max(0.0, rv - bv)
  cont_var <- rv - jump_var
  rel_jump <- if (rv > 0.0) (rv - bv) / rv else 0.0
  z_lin <- if (tpq > 0.0) (rv - bv) / sqrt((BNS_THETA / nf) * tpq) else NULL
  if (rv > 0.0 && bv > 0.0) {
    ratio_iq <- max(1.0, tpq / (bv * bv))
    denom <- sqrt((BNS_THETA / nf) * ratio_iq)
    z_ratio <- ((rv - bv) / rv) / denom
    z_log <- (log(rv) - log(bv)) / denom
    p_val <- stats::pnorm(z_ratio, lower.tail = FALSE)
  } else {
    z_ratio <- NULL
    z_log <- NULL
    p_val <- NULL
  }
  list(
    bipower_variation = bv,
    staggered_bipower_variation = bv_stag,
    tri_power_quarticity = tpq,
    jump_variation = jump_var,
    continuous_variation = cont_var,
    relative_jump = rel_jump,
    z_linear = z_lin,
    z_ratio = z_ratio,
    z_log_ratio = z_log,
    p_value_ratio = p_val
  )
}

run_volatility_suite <- function(log_prices, parity_mode = TRUE) {
  rk <- estimate_realized_kernel(log_prices, kernel = "parzen", fixed_bandwidth = NULL)
  returns <- diff(log_prices)
  bp <- estimate_bipower(returns)
  out <- c(rk, bp)
  if (parity_mode) {
    n <- length(returns)
    out$lag1_autocovariance <- sum(returns[-1L] * returns[-n])
    out$parzen_rk_h10 <- estimate_realized_kernel(log_prices, "parzen", 10.0)$realized_kernel
    out$bartlett_rk_h10 <- estimate_realized_kernel(log_prices, "bartlett", 10.0)$realized_kernel
  }
  out
}

# ---------------------------------------------------------------------------
# 3. VPIN: ELO (2012) Bulk Volume Classification & Exact Taker-Buy Volume
# ---------------------------------------------------------------------------

bucket_and_vpin <- function(volumes, buy_fracs, bucket_volume, window_buckets) {
  tol <- 1e-12 * bucket_volume
  n_bars <- length(volumes)
  max_est <- as.integer(floor(sum(pmax(volumes, 0.0)) / bucket_volume)) + 16L
  ois <- numeric(max(16L, max_est))
  k <- 0L
  curr_buy <- 0.0
  curr_sell <- 0.0
  curr_vol <- 0.0

  for (i in seq_len(n_bars)) {
    total <- volumes[i]
    if (total <= 0.0) next
    bf <- buy_fracs[i]
    sf <- 1.0 - bf
    rem <- total
    while (rem > 0.0) {
      need <- bucket_volume - curr_vol
      if (rem < need - tol) {
        curr_buy <- curr_buy + rem * bf
        curr_sell <- curr_sell + rem * sf
        curr_vol <- curr_vol + rem
        break
      }
      exact_match <- abs(rem - need) <= tol
      take <- if (exact_match) rem else need
      b_final <- curr_buy + take * bf
      s_final <- curr_sell + take * sf
      k <- k + 1L
      if (k > length(ois)) {
        ois <- c(ois, numeric(length(ois)))
      }
      ois[k] <- abs(b_final - s_final)
      curr_buy <- 0.0
      curr_sell <- 0.0
      curr_vol <- 0.0
      if (exact_match) break
      rem <- rem - need
    }
  }

  oi_arr <- ois[seq_len(k)]
  denom <- as.double(window_buckets) * bucket_volume
  csum <- c(0.0, cumsum(oi_arr))
  vpins <- pmin(1.0, pmax(0.0, (csum[(window_buckets + 1L):(k + 1L)] - csum[1L:(k - window_buckets + 1L)]) / denom))
  n_obs <- length(vpins)
  sorted_all <- sort(vpins)
  cdf_full <- findInterval(vpins, sorted_all) / as.double(n_obs)
  unique_vals <- unique(sorted_all)
  m_uniq <- length(unique_vals)
  ranks <- match(vpins, unique_vals)
  bit <- integer(m_uniq)
  cdf_exp <- numeric(n_obs)
  for (idx in seq_len(n_obs)) {
    j <- ranks[idx]
    while (j <= m_uniq) {
      bit[j] <- bit[j] + 1L
      j <- j + bitwAnd(j, -j)
    }
    s_cnt <- 0L
    j <- ranks[idx]
    while (j > 0L) {
      s_cnt <- s_cnt + bit[j]
      j <- j - bitwAnd(j, -j)
    }
    cdf_exp[idx] <- as.double(s_cnt) / as.double(idx)
  }
  list(
    n_buckets_completed = as.integer(k),
    trailing = curr_vol,
    vpins = vpins,
    last_cdf_full = cdf_full[n_obs],
    last_cdf_expanding = cdf_exp[n_obs]
  )
}

run_vpin_suite <- function(closes, volumes, taker_buy = NULL, parity_mode = TRUE) {
  total_vol <- sum(pmax(volumes, 0.0))
  bucket_volume <- max(total_vol / 200.0, 1e-6)
  est_buckets <- as.integer(floor(total_vol / bucket_volume))
  window_buckets <- max(1L, min(est_buckets, 50L))

  dps <- diff(closes)
  sigma_dp <- stats::sd(dps)
  z <- dps / sigma_dp
  p_norm <- stats::pnorm(z)
  res <- bucket_and_vpin(volumes[-1L], p_norm, bucket_volume, window_buckets)
  vpins <- res$vpins

  out <- list(
    bucket_volume = bucket_volume,
    window_buckets = as.integer(window_buckets),
    sigma_dp = sigma_dp,
    n_bars_processed = as.integer(length(closes)),
    n_buckets_completed = res$n_buckets_completed,
    trailing_volume_discarded = res$trailing,
    n_vpin_obs = as.integer(length(vpins)),
    mean_vpin = mean(vpins),
    std_vpin = if (length(vpins) >= 2L) stats::sd(vpins) else 0.0,
    min_vpin = min(vpins),
    max_vpin = max(vpins),
    first_vpin = vpins[1L],
    last_vpin = vpins[length(vpins)],
    last_cdf_full = res$last_cdf_full,
    last_cdf_expanding = res$last_cdf_expanding
  )
  if (parity_mode) {
    p_t <- stats::pt(z, df = 0.25)
    vt <- bucket_and_vpin(volumes[-1L], p_t, bucket_volume, window_buckets)$vpins
    out$student_t_df025_mean_vpin <- mean(vt)
    out$student_t_df025_max_vpin <- max(vt)
  }
  if (!is.null(taker_buy)) {
    tb <- pmin(taker_buy, volumes)
    bf_ex <- ifelse(volumes > 0.0, tb / volumes, 0.0)
    vex <- bucket_and_vpin(volumes, bf_ex, bucket_volume, window_buckets)$vpins
    out$exact_taker_mean_vpin <- mean(vex)
    out$exact_taker_max_vpin <- max(vex)
  }
  out
}

# ---------------------------------------------------------------------------
# 4. PIN MLE: EKOP (1996) / Yan & Zhang (2012) / Lin & Ke (2011)
# ---------------------------------------------------------------------------

pin_logit <- function(p) {
  pc <- min(max(p, 1e-12), 1.0 - 1e-12)
  log(pc / (1.0 - pc))
}

pin_neg_ll_and_grad_u <- function(u, buys, sells, ln_buys = NULL, ln_sells = NULL) {
  u0 <- u[1L]
  u1 <- u[2L]
  u2 <- u[3L]
  u3 <- u[4L]
  u4 <- u[5L]
  if (!all(is.finite(u)) ||
      abs(u0) > 40.0 || abs(u1) > 40.0 ||
      u2 > 35.0 || u2 < -40.0 ||
      u3 > 35.0 || u3 < -40.0 ||
      u4 > 35.0 || u4 < -40.0) {
    return(list(val = 1e300, grad = numeric(5L)))
  }

  alpha <- stats::plogis(u0)
  delta <- stats::plogis(u1)
  one_m_delta <- stats::plogis(-u1)
  ln_a <- stats::plogis(u0, log.p = TRUE)
  ln_1m_a <- stats::plogis(-u0, log.p = TRUE)
  ln_d <- stats::plogis(u1, log.p = TRUE)
  ln_1m_d <- stats::plogis(-u1, log.p = TRUE)

  mu <- exp(u2)
  eps_b <- exp(u3)
  eps_s <- exp(u4)

  phi_b <- log1p(mu / eps_b)
  phi_s <- log1p(mu / eps_s)
  mu_eb <- mu + eps_b
  mu_es <- mu + eps_s
  ln_mu_eb <- log(mu_eb)
  ln_mu_es <- log(mu_es)

  bp <- buys * phi_b
  sp <- sells * phi_s
  a0 <- ln_1m_a - bp - sp
  a1 <- (ln_a + ln_d - mu) - bp
  a2 <- (ln_a + ln_1m_d - mu) - sp

  m <- pmax(a0, a1, a2)
  e0 <- exp(a0 - m)
  e1 <- exp(a1 - m)
  e2 <- exp(a2 - m)
  esum <- e0 + e1 + e2
  lse <- m + log(esum)
  inv_esum <- 1.0 / esum
  r0 <- e0 * inv_esum
  r1 <- e1 * inv_esum
  r2 <- e2 * inv_esum

  if (!is.null(ln_buys) && !is.null(ln_sells)) {
    ll <- sum(
      (buys * (ln_mu_eb - ln_buys) + (buys - eps_b)) +
      (sells * (ln_mu_es - ln_sells) + (sells - eps_s)) +
      lse
    )
  } else {
    ll <- sum((-eps_b - eps_s) + buys * ln_mu_eb + sells * ln_mu_es + lse)
  }

  g0 <- sum((r1 + r2) - alpha)
  g1 <- sum(one_m_delta * r1 - delta * r2)
  g2 <- sum(r1 * ((mu / mu_es) * sells - mu) + r2 * ((mu / mu_eb) * buys - mu))
  g3 <- sum((r0 + r1) * (buys - eps_b) + r2 * ((eps_b / mu_eb) * buys - eps_b))
  g4 <- sum((r0 + r2) * (sells - eps_s) + r1 * ((eps_s / mu_es) * sells - eps_s))

  list(val = -ll, grad = c(-g0, -g1, -g2, -g3, -g4))
}

pin_neg_hessian_u_exact <- function(u, buys, sells) {
  if (!all(is.finite(u)) ||
      abs(u[1L]) > 35.0 || abs(u[2L]) > 35.0 ||
      u[3L] > 35.0 || u[3L] < -40.0 ||
      u[4L] > 35.0 || u[4L] < -40.0 ||
      u[5L] > 35.0 || u[5L] < -40.0) {
    return(NULL)
  }
  alpha <- stats::plogis(u[1L])
  one_m_alpha <- stats::plogis(-u[1L])
  delta <- stats::plogis(u[2L])
  one_m_delta <- stats::plogis(-u[2L])
  mu <- exp(u[3L])
  eps_b <- exp(u[4L])
  eps_s <- exp(u[5L])
  if (alpha <= 0.0 || one_m_alpha <= 0.0 || delta <= 0.0 || one_m_delta <= 0.0 ||
      mu <= 0.0 || eps_b <= 0.0 || eps_s <= 0.0) {
    return(NULL)
  }
  mu_eb <- mu + eps_b
  mu_es <- mu + eps_s
  phi_b <- log1p(mu / eps_b)
  phi_s <- log1p(mu / eps_s)
  ln_a <- stats::plogis(u[1L], log.p = TRUE)
  ln_1ma <- stats::plogis(-u[1L], log.p = TRUE)
  ln_d <- stats::plogis(u[2L], log.p = TRUE)
  ln_1md <- stats::plogis(-u[2L], log.p = TRUE)

  a0 <- ln_1ma - buys * phi_b - sells * phi_s
  a1 <- ln_a + ln_d - mu - buys * phi_b
  a2 <- ln_a + ln_1md - mu - sells * phi_s
  m <- pmax(a0, a1, a2)
  e0 <- exp(a0 - m)
  e1 <- exp(a1 - m)
  e2 <- exp(a2 - m)
  inv_esum <- 1.0 / (e0 + e1 + e2)
  r0 <- e0 * inv_esum
  r1 <- e1 * inv_esum
  r2 <- e2 * inv_esum

  inv_a <- 1.0 / alpha
  inv_1ma <- 1.0 / one_m_alpha
  inv_d <- 1.0 / delta
  inv_1md <- 1.0 / one_m_delta
  b_eb <- buys / eps_b - 1.0
  s_es <- sells / eps_s - 1.0
  b_mueb <- buys / mu_eb - 1.0
  s_mues <- sells / mu_es - 1.0

  g_th <- c(
    sum((r1 + r2) * inv_a - r0 * inv_1ma),
    sum(r1 * inv_d - r2 * inv_1md),
    sum(r1 * s_mues + r2 * b_mueb),
    sum((r0 + r1) * b_eb + r2 * b_mueb),
    sum((r0 + r2) * s_es + r1 * s_mues)
  )

  h_th <- matrix(0.0, nrow = 5L, ncol = 5L)
  h_th[1L, 1L] <- sum(-r0 * inv_1ma * inv_1ma - (r1 + r2) * inv_a * inv_a)
  h_th[2L, 2L] <- sum(-r1 * inv_d * inv_d - r2 * inv_1md * inv_1md)
  h_mu_eb <- sum(-r2 * buys / (mu_eb * mu_eb))
  h_mu_es <- sum(-r1 * sells / (mu_es * mu_es))
  h_th[3L, 3L] <- h_mu_eb + h_mu_es
  h_th[3L, 4L] <- h_mu_eb
  h_th[4L, 3L] <- h_mu_eb
  h_th[3L, 5L] <- h_mu_es
  h_th[5L, 3L] <- h_mu_es
  h_th[4L, 4L] <- sum(-(r0 + r1) * buys / (eps_b * eps_b)) + h_mu_eb
  h_th[5L, 5L] <- sum(-(r0 + r2) * sells / (eps_s * eps_s)) + h_mu_es

  t_len <- length(buys)
  z_col <- numeric(t_len)
  g0 <- cbind(rep(-inv_1ma, t_len), z_col, z_col, b_eb, s_es)
  g1 <- cbind(rep(inv_a, t_len), rep(inv_d, t_len), s_mues, b_eb, s_mues)
  g2 <- cbind(rep(inv_a, t_len), rep(-inv_1md, t_len), b_mueb, b_mueb, s_es)
  g_bar <- r0 * g0 + r1 * g1 + r2 * g2

  d0 <- g0 - g_bar
  d1 <- g1 - g_bar
  d2 <- g2 - g_bar
  h_th <- h_th + crossprod(r0 * d0, d0) + crossprod(r1 * d1, d1) + crossprod(r2 * d2, d2)

  d1_j <- c(alpha * one_m_alpha, delta * one_m_delta, mu, eps_b, eps_s)
  d2_j <- c(
    alpha * one_m_alpha * (one_m_alpha - alpha),
    delta * one_m_delta * (one_m_delta - delta),
    mu,
    eps_b,
    eps_s
  )
  h_u <- -(h_th * outer(d1_j, d1_j) + diag(g_th * d2_j))
  0.5 * (h_u + t(h_u))
}

pin_newton_polish_u <- function(u_init, buys, sells, ln_buys, ln_sells) {
  u <- as.double(u_init)
  fg <- pin_neg_ll_and_grad_u(u, buys, sells, ln_buys, ln_sells)
  f_val <- fg$val
  g <- fg$grad

  alpha0 <- stats::plogis(u[1L])
  delta0 <- stats::plogis(u[2L])
  mu0 <- exp(u[3L])
  if (alpha0 <= 1e-8 || alpha0 >= 1.0 - 1e-8 ||
      delta0 <= 1e-8 || delta0 >= 1.0 - 1e-8 ||
      mu0 <= 1e-8) {
    return(list(u = u, val = f_val, iters = 0L))
  }

  g_norm <- sqrt(sum(g * g))
  iters <- 0L
  eye5 <- diag(5.0)
  for (step_k in seq_len(15L)) {
    if (max(abs(g)) <= 1e-11) break
    h_u <- pin_neg_hessian_u_exact(u, buys, sells)
    if (is.null(h_u)) break
    step <- NULL
    for (lam in c(0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)) {
      r_chol <- tryCatch(chol(h_u + lam * eye5), error = function(e) NULL)
      if (!is.null(r_chol)) {
        y <- forwardsolve(t(r_chol), -g)
        step <- as.numeric(backsolve(r_chol, y))
        break
      }
    }
    if (is.null(step)) break
    alpha_ls <- 1.0
    accepted <- FALSE
    f_scale <- max(1.0, abs(f_val))
    for (ls_k in seq_len(20L)) {
      u_try <- u + alpha_ls * step
      fg_try <- pin_neg_ll_and_grad_u(u_try, buys, sells, ln_buys, ln_sells)
      f_try <- fg_try$val
      g_try <- fg_try$grad
      g_try_norm <- sqrt(sum(g_try * g_try))
      improved_f <- f_try < f_val - 1e-12 * f_scale
      improved_g <- (g_try_norm < g_norm) && (f_try <= f_val + 1e-11 * f_scale)
      if (is.finite(f_try) && is.finite(g_try_norm) && (improved_f || improved_g)) {
        u <- u_try
        f_val <- f_try
        g <- g_try
        g_norm <- g_try_norm
        iters <- iters + 1L
        accepted <- TRUE
        break
      }
      alpha_ls <- alpha_ls * 0.5
    }
    if (!accepted) break
  }
  list(u = u, val = f_val, iters = iters)
}

pin_observed_hessian_and_se <- function(buys, sells, params) {
  alpha <- params[1L]
  delta <- params[2L]
  mu <- params[3L]
  eps_b <- params[4L]
  eps_s <- params[5L]
  if (alpha <= 0.0 || alpha >= 1.0 || delta <= 0.0 || delta >= 1.0) {
    return(list(se_pin = NULL, se_params = NULL))
  }

  mu_eb <- mu + eps_b
  mu_es <- mu + eps_s
  phi_b <- log1p(mu / eps_b)
  phi_s <- log1p(mu / eps_s)
  a0 <- log1p(-alpha) - buys * phi_b - sells * phi_s
  a1 <- log(alpha) + log(delta) - mu - buys * phi_b
  a2 <- log(alpha) + log1p(-delta) - mu - sells * phi_s
  m <- pmax(a0, a1, a2)
  e0 <- exp(a0 - m)
  e1 <- exp(a1 - m)
  e2 <- exp(a2 - m)
  inv_esum <- 1.0 / (e0 + e1 + e2)
  r0 <- e0 * inv_esum
  r1 <- e1 * inv_esum
  r2 <- e2 * inv_esum

  inv_a <- 1.0 / alpha
  inv_1ma <- 1.0 / (1.0 - alpha)
  inv_d <- 1.0 / delta
  inv_1md <- 1.0 / (1.0 - delta)

  h <- matrix(0.0, nrow = 5L, ncol = 5L)
  h[1L, 1L] <- sum(-r0 * inv_1ma * inv_1ma - (r1 + r2) * inv_a * inv_a)
  h[2L, 2L] <- sum(-r1 * inv_d * inv_d - r2 * inv_1md * inv_1md)
  h_mu_eb <- sum(-r2 * buys / (mu_eb * mu_eb))
  h_mu_es <- sum(-r1 * sells / (mu_es * mu_es))
  h[3L, 3L] <- h_mu_eb + h_mu_es
  h[3L, 4L] <- h_mu_eb
  h[4L, 3L] <- h_mu_eb
  h[3L, 5L] <- h_mu_es
  h[5L, 3L] <- h_mu_es
  h[4L, 4L] <- sum(-(r0 + r1) * buys / (eps_b * eps_b) - r2 * buys / (mu_eb * mu_eb))
  h[5L, 5L] <- sum(-(r0 + r2) * sells / (eps_s * eps_s) - r1 * sells / (mu_es * mu_es))

  b_eb <- buys / eps_b - 1.0
  s_es <- sells / eps_s - 1.0
  b_mueb <- buys / mu_eb - 1.0
  s_mues <- sells / mu_es - 1.0

  t_len <- length(buys)
  z_col <- numeric(t_len)
  g0 <- cbind(rep(-inv_1ma, t_len), z_col, z_col, b_eb, s_es)
  g1 <- cbind(rep(inv_a, t_len), rep(inv_d, t_len), s_mues, b_eb, s_mues)
  g2 <- cbind(rep(inv_a, t_len), rep(-inv_1md, t_len), b_mueb, b_mueb, s_es)
  g_bar <- r0 * g0 + r1 * g1 + r2 * g2

  d0 <- g0 - g_bar
  d1 <- g1 - g_bar
  d2 <- g2 - g_bar
  h <- h + crossprod(r0 * d0, d0) + crossprod(r1 * d1, d1) + crossprod(r2 * d2, d2)
  h <- 0.5 * (h + t(h))

  info <- -h
  r_chol <- tryCatch(chol(info), error = function(e) NULL)
  if (is.null(r_chol)) {
    return(list(se_pin = NULL, se_params = NULL))
  }
  cov_mat <- tryCatch(chol2inv(r_chol), error = function(e) NULL)
  if (is.null(cov_mat)) {
    return(list(se_pin = NULL, se_params = NULL))
  }
  diag_cov <- diag(cov_mat)
  if (!all(is.finite(diag_cov)) || any(diag_cov < 0.0)) {
    return(list(se_pin = NULL, se_params = NULL))
  }
  se_params <- sqrt(diag_cov)
  d_val <- alpha * mu + eps_b + eps_s
  d2_val <- d_val * d_val
  eps_sum <- eps_b + eps_s
  am <- alpha * mu
  grad_pin <- c(mu * eps_sum / d2_val, 0.0, alpha * eps_sum / d2_val, -am / d2_val, -am / d2_val)
  var_pin <- as.numeric(crossprod(grad_pin, cov_mat %*% grad_pin))
  se_pin <- if (is.finite(var_pin) && var_pin >= 0.0) sqrt(var_pin) else NULL
  list(se_pin = se_pin, se_params = se_params)
}

stirling_minus_lgamma_p1 <- function(k) {
  out <- numeric(length(k))
  small <- (k > 0.0) & (k < 50.0)
  large <- k >= 50.0
  if (any(small)) {
    ks <- k[small]
    out[small] <- (ks * log(ks) - ks) - lgamma(ks + 1.0)
  }
  if (any(large)) {
    kl <- k[large]
    inv_k <- 1.0 / kl
    inv_k2 <- inv_k * inv_k
    series <- inv_k * (
      1.0 / 12.0 +
      inv_k2 * (-1.0 / 360.0 + inv_k2 * (1.0 / 1260.0 - inv_k2 / 1680.0))
    )
    out[large] <- -(0.5 * log(2.0 * pi * kl) + series)
  }
  out
}

estimate_pin_single <- function(buys, sells) {
  b_bar <- mean(buys)
  s_bar <- mean(sells)
  max_obs <- max(max(buys), max(sells))

  starts <- list()
  ns <- 0L
  for (alpha in YZ_LEVELS) {
    for (delta in YZ_LEVELS) {
      for (gamma in YZ_LEVELS) {
        eb <- gamma * b_bar
        mu <- (b_bar - eb) / (alpha * (1.0 - delta))
        es <- s_bar - alpha * delta * mu
        if (eb > 0.0 && es > 0.0 && mu >= 0.0 && mu <= max_obs) {
          ns <- ns + 1L
          starts[[ns]] <- c(alpha, delta, max(mu, 1e-6), eb, es)
        }
      }
    }
  }
  if (ns == 0L) {
    eb_s <- max(b_bar, 1e-3)
    es_s <- max(s_bar, 1e-3)
    mu_s <- min(max(0.25 * (b_bar + s_bar), 1e-2), max(max_obs, 1.0))
    for (alpha in c(0.2, 0.5, 0.8)) {
      for (delta in c(0.2, 0.5, 0.8)) {
        ns <- ns + 1L
        starts[[ns]] <- c(alpha, delta, mu_s, 0.8 * eb_s, 0.8 * es_s)
      }
    }
  }

  ln_buys <- ifelse(buys > 0.0, log(pmax(buys, 1.0)), 0.0)
  ln_sells <- ifelse(sells > 0.0, log(pmax(sells, 1.0)), 0.0)
  stirling_const <- sum((buys * ln_buys - buys) + (sells * ln_sells - sells))

  # Shared fn/gr cache avoids evaluating log-likelihood twice at identical u.
  cache <- new.env(parent = emptyenv())
  cache$u <- NULL
  cache$fg <- NULL
  eval_fg <- function(u) {
    if (!is.null(cache$u) && identical(u, cache$u)) {
      return(cache$fg)
    }
    fg <- pin_neg_ll_and_grad_u(u, buys, sells, ln_buys, ln_sells)
    cache$u <- u
    cache$fg <- fg
    fg
  }
  fn <- function(u) eval_fg(u)$val
  gr <- function(u) eval_fg(u)$grad

  lower_b <- c(-40.0, -40.0, -40.0, -40.0, -40.0)
  upper_b <- c(40.0, 40.0, 35.0, 35.0, 35.0)
  ctrl <- list(maxit = 500L, factr = 1e2, pgtol = 1e-10)

  best_neg_ll <- Inf
  best_u <- NULL
  best_nit <- 0L
  n_conv <- 0L

  for (st in starts) {
    u0 <- c(
      pin_logit(st[1L]),
      pin_logit(st[2L]),
      log(max(st[3L], 1e-10)),
      log(max(st[4L], 1e-10)),
      log(max(st[5L], 1e-10))
    )
    u0 <- pmin(upper_b, pmax(lower_b, u0))
    cache$u <- NULL
    res <- tryCatch(
      stats::optim(par = u0, fn = fn, gr = gr, method = "L-BFGS-B",
                   lower = lower_b, upper = upper_b, control = ctrl),
      error = function(e) NULL
    )
    if (is.null(res)) next
    if (isTRUE(res$convergence == 0L)) {
      n_conv <- n_conv + 1L
    }
    if (is.finite(res$value) && res$value < best_neg_ll) {
      best_neg_ll <- as.double(res$value)
      best_u <- as.double(res$par)
      cnt <- res$counts[["function"]]
      best_nit <- if (is.null(cnt) || is.na(cnt)) 0L else as.integer(cnt)
    }
  }

  if (is.null(best_u)) {
    stop("PIN MLE failed to find any finite solution")
  }

  polished <- pin_newton_polish_u(best_u, buys, sells, ln_buys, ln_sells)
  best_u <- polished$u
  best_neg_ll <- polished$val
  best_nit <- best_nit + polished$iters

  alpha <- stats::plogis(best_u[1L])
  delta <- stats::plogis(best_u[2L])
  mu <- exp(best_u[3L])
  eps_b <- exp(best_u[4L])
  eps_s <- exp(best_u[5L])
  params <- c(alpha, delta, mu, eps_b, eps_s)

  stirling_minus_fact <- sum(stirling_minus_lgamma_p1(buys) + stirling_minus_lgamma_p1(sells))
  kernel_ll <- (-best_neg_ll) + stirling_const
  ll <- (-best_neg_ll) + stirling_minus_fact
  denom <- alpha * mu + eps_b + eps_s
  pin_val <- if (denom > 0.0) (alpha * mu) / denom else 0.0
  n_days <- length(buys)
  aic <- 10.0 - 2.0 * ll
  bic <- 5.0 * log(as.double(n_days)) - 2.0 * ll
  btol <- 1e-6
  at_boundary <- (alpha <= btol || alpha >= 1.0 - btol ||
                  delta <= btol || delta >= 1.0 - btol ||
                  mu <= btol)
  if (!at_boundary) {
    se_info <- pin_observed_hessian_and_se(buys, sells, params)
    se_pin <- se_info$se_pin
    se_params <- if (!is.null(se_info$se_params)) as_json_array(se_info$se_params) else NULL
  } else {
    se_pin <- NULL
    se_params <- NULL
  }

  list(
    pin = pin_val,
    se_pin = se_pin,
    alpha = alpha,
    delta = delta,
    mu = mu,
    eps_b = eps_b,
    eps_s = eps_s,
    se_params = se_params,
    log_likelihood = ll,
    kernel_log_likelihood = kernel_ll,
    aic = aic,
    bic = bic,
    n_days = as.integer(n_days),
    n_starts_total = 125L,
    n_starts_feasible = as.integer(ns),
    n_starts_converged = as.integer(n_conv),
    best_iterations = as.integer(best_nit),
    at_boundary = at_boundary
  )
}

run_panel_pin <- function(assets, buys, sells, include_details = FALSE) {
  grp <- split_asset_groups(assets)
  n_assets <- length(grp$labels)

  # Extract plain base R vectors before any fork to avoid OpenMP/data.table hazards.
  b_list <- vector("list", n_assets)
  s_list <- vector("list", n_assets)
  for (i in seq_len(n_assets)) {
    idx <- if (!is.null(grp$starts)) grp$starts[i]:grp$ends[i] else grp$idxs[[i]]
    b_list[[i]] <- as.double(buys[idx])
    s_list[[i]] <- as.double(sells[idx])
  }

  n_cores <- 1L
  if (.Platform$OS.type == "unix" && requireNamespace("parallel", quietly = TRUE)) {
    det <- suppressWarnings(parallel::detectCores(logical = FALSE))
    if (!is.na(det) && det >= 2L) {
      n_cores <- min(8L, max(1L, as.integer(det) - 1L), n_assets)
    }
  }

  worker <- function(i) estimate_pin_single(b_list[[i]], s_list[[i]])
  if (n_cores > 1L) {
    old_dt_threads <- data.table::setDTthreads(1L)
    on.exit(data.table::setDTthreads(old_dt_threads), add = TRUE)
    res_list <- parallel::mclapply(seq_len(n_assets), worker, mc.cores = n_cores)
  } else {
    res_list <- lapply(seq_len(n_assets), worker)
  }
  bad <- vapply(res_list, function(x) is.null(x) || inherits(x, "try-error"), logical(1L))
  if (any(bad)) {
    stop(sprintf("PIN MLE worker failed for %d asset(s)", sum(bad)))
  }

  pin_vals <- vapply(res_list, function(x) x$pin, double(1L))
  ll_vals <- vapply(res_list, function(x) x$log_likelihood, double(1L))
  out <- list(
    n_assets = as.integer(n_assets),
    pin_summary = summary_stats(pin_vals),
    log_likelihood_summary = summary_stats(ll_vals)
  )
  if (include_details) {
    details <- vector("list", n_assets)
    for (i in seq_len(n_assets)) {
      row <- res_list[[i]]
      row$asset <- grp$labels[i]
      details[[i]] <- row
    }
    out$assets <- as_json_array(details)
  }
  out
}

# ---------------------------------------------------------------------------
# 5. Multi-Market Price Discovery: Hasbrouck IS, Gonzalo-Granger, MIS
# ---------------------------------------------------------------------------

generate_perms <- function(n) {
  if (n == 1L) return(list(1L))
  out <- list()
  k <- 0L
  sub <- generate_perms(n - 1L)
  for (i in seq_len(n)) {
    for (p in sub) {
      p_mapped <- ifelse(p >= i, p + 1L, p)
      k <- k + 1L
      out[[k]] <- c(i, p_mapped)
    }
  }
  out
}

fit_vecm <- function(prices, lags, include_intercept = TRUE, finite_sample_dof = TRUE) {
  t_total <- nrow(prices)
  n <- ncol(prices)
  p_reg <- (n - 1L) + lags * n + as.integer(include_intercept)
  t_eff <- t_total - lags - 1L

  dp_all <- prices[-1L, , drop = FALSE] - prices[-t_total, , drop = FALSE]
  y <- dp_all[(lags + 1L):(t_total - 1L), , drop = FALSE]
  p_tm1 <- prices[(lags + 1L):(t_total - 1L), , drop = FALSE]
  z <- p_tm1[, 1L] - p_tm1[, -1L, drop = FALSE]

  x_parts <- list(z)
  part_idx <- 1L
  if (lags > 0L) {
    for (k in seq_len(lags)) {
      part_idx <- part_idx + 1L
      x_parts[[part_idx]] <- dp_all[(lags + 1L - k):(t_total - 1L - k), , drop = FALSE]
    }
  }
  if (include_intercept) {
    part_idx <- part_idx + 1L
    x_parts[[part_idx]] <- matrix(1.0, nrow = t_eff, ncol = 1L)
  }
  x <- do.call(cbind, x_parts)

  # Householder QR OLS (matching Rust & scipy.linalg.lstsq).
  qr_x <- qr(x)
  b_hat <- qr.coef(qr_x, y)
  if (!is.matrix(b_hat)) {
    b_hat <- matrix(b_hat, nrow = p_reg, ncol = n)
  }
  resids <- y - x %*% b_hat
  ete <- crossprod(resids)
  ete <- 0.5 * (ete + t(ete))
  omega_mle <- ete / as.double(t_eff)
  dof <- if (finite_sample_dof) as.double(t_eff - p_reg) else as.double(t_eff)
  omega <- ete / dof

  ld <- determinant(omega_mle, logarithm = TRUE)
  if (ld$sign <= 0) {
    stop("Non-positive-definite residual covariance matrix in VECM")
  }
  logdet <- as.numeric(ld$modulus)
  n_params <- as.double(n * p_reg)
  tf <- as.double(t_eff)
  aic <- logdet + 2.0 * n_params / tf
  bic <- logdet + n_params * log(tf) / tf
  hqic <- if (log(tf) > 0.0) logdet + 2.0 * n_params * log(log(tf)) / tf else aic

  alpha <- t(b_hat[seq_len(n - 1L), , drop = FALSE])
  gamma_lags <- vector("list", lags)
  if (lags > 0L) {
    for (k in seq_len(lags)) {
      off <- (n - 1L) + (k - 1L) * n
      gamma_lags[[k]] <- t(b_hat[(off + 1L):(off + n), , drop = FALSE])
    }
  }
  intercept <- if (include_intercept) as.numeric(b_hat[p_reg, ]) else NULL

  list(
    n_venues = as.integer(n),
    lags = as.integer(lags),
    t_eff = as.integer(t_eff),
    n_regressors = as.integer(p_reg),
    alpha = alpha,
    gamma_lags = gamma_lags,
    intercept = intercept,
    omega = omega,
    aic = aic,
    bic = bic,
    hqic = hqic
  )
}

run_discovery_suite <- function(prices, venue_names, max_lags = 10L, fixed_lags = NULL,
                                include_matrices = FALSE) {
  if (!is.null(fixed_lags)) {
    best_k <- as.integer(fixed_lags)
  } else {
    best_k <- 0L
    best_bic <- Inf
    t_total <- nrow(prices)
    for (k in 0L:max_lags) {
      sub_start <- max_lags - k + 1L
      est_k <- fit_vecm(prices[sub_start:t_total, , drop = FALSE], lags = k,
                        include_intercept = TRUE, finite_sample_dof = FALSE)
      if (est_k$bic < best_bic) {
        best_bic <- est_k$bic
        best_k <- k
      }
    }
  }

  vecm <- fit_vecm(prices, lags = best_k, include_intercept = TRUE, finite_sample_dof = TRUE)
  n <- vecm$n_venues
  alpha <- vecm$alpha
  omega <- vecm$omega

  if (n == 2L) {
    a0 <- alpha[1L, 1L]
    a1 <- alpha[2L, 1L]
    nm <- sqrt(a0 * a0 + a1 * a1)
    alpha_perp <- c(a1 / nm, -a0 / nm)
  } else {
    sv <- svd(alpha, nu = n, nv = 0L)
    alpha_perp <- sv$u[, n]
    alpha_perp <- alpha_perp / sqrt(sum(alpha_perp * alpha_perp))
  }

  gamma_ones <- rep(1.0, n)
  if (length(vecm$gamma_lags) > 0L) {
    for (gk in vecm$gamma_lags) {
      gamma_ones <- gamma_ones - rowSums(gk)
    }
  }
  psi <- alpha_perp / sum(alpha_perp * gamma_ones)
  omega_psi <- as.numeric(omega %*% psi)
  perm_var <- sum(psi * omega_psi)
  gg <- psi / sum(psi)

  omega_inv <- solve(omega)
  first_pos <- (omega_psi * omega_psi) / (diag(omega) * perm_var)
  last_pos <- (psi * psi) / (diag(omega_inv) * perm_var)

  # Exact Hasbrouck IS bounds across all N! permutations (for N <= 7).
  perms <- generate_perms(n)
  n_perms <- length(perms)
  min_is <- rep(Inf, n)
  max_is <- rep(-Inf, n)
  sum_is <- numeric(n)
  for (idx in perms) {
    # R chol() returns upper-triangular R with t(R) %*% R == Omega_perm.
    # Letting F = t(R) (lower triangular) gives t(F) %*% psi_perm = R %*% psi_perm.
    f_upper <- chol(omega[idx, idx, drop = FALSE])
    g <- as.numeric(f_upper %*% psi[idx])
    shares <- (g * g) / perm_var
    min_is[idx] <- pmin(min_is[idx], shares)
    max_is[idx] <- pmax(max_is[idx], shares)
    sum_is[idx] <- sum_is[idx] + shares
  }

  # Lien & Shrestha (2009) Modified Information Shares (MIS).
  d_diag <- sqrt(diag(omega))
  corr <- omega / outer(d_diag, d_diag)
  diag(corr) <- 1.0
  eg_c <- eigen(corr, symmetric = TRUE)
  vals_c <- pmax(eg_c$values, 0.0)
  r_sqrt <- eg_c$vectors %*% (sqrt(vals_c) * t(eg_c$vectors))
  f_star <- d_diag * r_sqrt
  psi_f_star <- as.numeric(crossprod(psi, f_star))
  mis <- (psi_f_star * psi_f_star) / perm_var

  share_rows <- vector("list", n)
  for (i in seq_len(n)) {
    share_rows[[i]] <- list(
      venue_index = as.integer(i - 1L),
      venue = venue_names[i],
      hasbrouck_lower = min_is[i],
      hasbrouck_upper = max_is[i],
      hasbrouck_mid = 0.5 * (min_is[i] + max_is[i]),
      hasbrouck_mean = sum_is[i] / as.double(n_perms),
      hasbrouck_first_pos = first_pos[i],
      hasbrouck_last_pos = last_pos[i],
      gonzalo_granger = gg[i],
      modified_is = mis[i]
    )
  }

  out <- list(
    n_venues = as.integer(n),
    lags = vecm$lags,
    t_eff = vecm$t_eff,
    n_regressors = vecm$n_regressors,
    permanent_variance = perm_var,
    aic = vecm$aic,
    bic = vecm$bic,
    hqic = vecm$hqic,
    exact_permutations = TRUE,
    n_permutations_evaluated = as.integer(n_perms),
    alpha_perp = as_json_array(as.numeric(alpha_perp)),
    psi = as_json_array(as.numeric(psi)),
    shares = as_json_array(share_rows)
  )
  if (include_matrices) {
    # Row-major flattening via t() to match NumPy reshape(-1) and Rust.
    out$alpha_flat <- as_json_array(as.numeric(t(alpha)))
    out$omega_flat <- as_json_array(as.numeric(t(omega)))
    if (!is.null(vecm$intercept)) {
      out$intercept <- as_json_array(as.numeric(vecm$intercept))
    }
  }
  out
}

# ---------------------------------------------------------------------------
# Dataset Dispatch (matching bench_python.py schema detection)
# ---------------------------------------------------------------------------

run_suite_on_dt <- function(dt, parity_mode = TRUE, include_details = TRUE, fixed_lags = NULL) {
  cols <- names(dt)
  cols_low <- tolower(cols)
  names(cols) <- cols_low

  has_asset <- "asset" %in% cols_low
  has_ohlc <- all(c("high", "low", "close") %in% cols_low)
  has_bs <- all(c("buys", "sells") %in% cols_low)
  venue_mask <- grepl("^(venue|mkt_|market_|log_price_)", cols_low)
  venue_cols <- unname(cols[venue_mask])
  if (length(venue_cols) == 0L && !has_ohlc && !has_bs && !has_asset && length(cols) >= 3L) {
    venue_cols <- unname(cols[-1L])
  }

  n_rows <- nrow(dt)
  estimates <- list()

  n_uniq_assets <- if (has_asset) length(unique(dt[[cols[["asset"]]]])) else 0L

  if (has_ohlc && has_asset && n_uniq_assets >= 2L) {
    vol_vec <- if ("volume" %in% cols_low) as.double(dt[[cols[["volume"]]]]) else numeric(n_rows)
    estimates$panel_liquidity <- run_panel_liquidity(
      as.character(dt[[cols[["asset"]]]]),
      as.double(dt[[cols[["high"]]]]),
      as.double(dt[[cols[["low"]]]]),
      as.double(dt[[cols[["close"]]]]),
      vol_vec,
      include_details = include_details
    )
  } else if (has_ohlc) {
    highs <- as.double(dt[[cols[["high"]]]])
    lows <- as.double(dt[[cols[["low"]]]])
    closes <- as.double(dt[[cols[["close"]]]])
    volumes <- if ("volume" %in% cols_low) as.double(dt[[cols[["volume"]]]]) else numeric(n_rows)
    taker_buy <- if ("taker_buy_volume" %in% cols_low) as.double(dt[[cols[["taker_buy_volume"]]]]) else NULL
    estimates$liquidity <- run_single_liquidity(highs, lows, closes, volumes, parity_mode = parity_mode)
    estimates$volatility <- run_volatility_suite(log(closes), parity_mode = parity_mode)
    if (sum(pmax(volumes, 0.0)) > 0.0 && length(closes) >= 10L) {
      estimates$vpin <- run_vpin_suite(closes, volumes, taker_buy = taker_buy, parity_mode = parity_mode)
    }
  }

  if (has_bs && has_asset && n_uniq_assets >= 2L) {
    estimates$panel_pin <- run_panel_pin(
      as.character(dt[[cols[["asset"]]]]),
      as.double(dt[[cols[["buys"]]]]),
      as.double(dt[[cols[["sells"]]]]),
      include_details = include_details
    )
  } else if (has_bs) {
    estimates$pin <- estimate_pin_single(
      as.double(dt[[cols[["buys"]]]]),
      as.double(dt[[cols[["sells"]]]])
    )
  }

  if (length(venue_cols) >= 2L) {
    if (has_asset) {
      a_col <- dt[[cols[["asset"]]]]
      first_asset <- a_col[1L]
      idx <- which(a_col == first_asset)
      price_mat <- as.matrix(dt[idx, venue_cols, with = FALSE])
    } else {
      price_mat <- as.matrix(dt[, venue_cols, with = FALSE])
    }
    storage.mode(price_mat) <- "double"
    estimates$discovery <- run_discovery_suite(
      price_mat,
      venue_names = venue_cols,
      max_lags = 10L,
      fixed_lags = fixed_lags,
      include_matrices = parity_mode
    )
  }

  estimates
}

# ---------------------------------------------------------------------------
# Main Benchmark & Parity Runner
# ---------------------------------------------------------------------------

main <- function() {
  t_total_start <- proc.time()[["elapsed"]]
  repo_root <- resolve_repo_root()
  data_dir <- file.path(repo_root, "benchmarks", "data")
  parity_path <- file.path(data_dir, "parity.csv")
  scale_path <- file.path(data_dir, "scale.csv")
  out_path <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_path)) {
    stop(sprintf("Missing parity dataset: %s", parity_path))
  }
  if (!file.exists(scale_path)) {
    stop(sprintf("Missing scale dataset: %s", scale_path))
  }

  cat(sprintf("[R] version: %s | data.table: %s\n",
              R.version.string, as.character(utils::packageVersion("data.table"))))

  # 1. Parity run on parity.csv (exact match to python_results.json schema).
  cat(sprintf("[run] parity.csv (%s) ...\n", parity_path))
  t_p0 <- proc.time()[["elapsed"]]
  parity_dt <- data.table::fread(parity_path, showProgress = FALSE)
  t_p1 <- proc.time()[["elapsed"]]
  parity_metrics <- run_suite_on_dt(parity_dt, parity_mode = TRUE, include_details = TRUE)
  t_p2 <- proc.time()[["elapsed"]]
  parity_io_ms <- (t_p1 - t_p0) * 1000.0
  parity_compute_ms <- (t_p2 - t_p1) * 1000.0
  parity_ms <- (t_p2 - t_p0) * 1000.0
  cat(sprintf("  parity: io=%.2f ms | compute=%.2f ms | total=%.2f ms\n",
              parity_io_ms, parity_compute_ms, parity_ms))

  # Free parity table before reading 500k-row scale dataset.
  rm(parity_dt)
  invisible(gc(FALSE))

  # 2. Scale runs on scale.csv (3 runs, or 1 if first run > 15s; stay < 60s total).
  cat(sprintf("[run] scale.csv (%s) ...\n", scale_path))
  t_s_io0 <- proc.time()[["elapsed"]]
  scale_dt <- data.table::fread(scale_path, showProgress = FALSE)
  t_s_io1 <- proc.time()[["elapsed"]]
  scale_io_ms <- (t_s_io1 - t_s_io0) * 1000.0
  scale_n <- as.integer(nrow(scale_dt))

  t_r0 <- proc.time()[["elapsed"]]
  scale_metrics <- run_suite_on_dt(scale_dt, parity_mode = FALSE, include_details = FALSE)
  first_ms <- (proc.time()[["elapsed"]] - t_r0) * 1000.0
  scale_runs_ms <- c(first_ms)

  max_runs <- if (first_ms > 15000.0) 1L else 3L
  if (max_runs > 1L) {
    for (r_idx in 2L:max_runs) {
      if ((proc.time()[["elapsed"]] - t_total_start) > 45.0) {
        cat("  [cap] stopping extra scale runs to stay under 60s total budget\n")
        break
      }
      t_ri <- proc.time()[["elapsed"]]
      scale_metrics <- run_suite_on_dt(scale_dt, parity_mode = FALSE, include_details = FALSE)
      scale_runs_ms <- c(scale_runs_ms, (proc.time()[["elapsed"]] - t_ri) * 1000.0)
    }
  }
  scale_ms_median <- stats::median(scale_runs_ms)
  cat(sprintf("  scale (n=%d, runs=%d): io=%.2f ms | median_compute=%.2f ms\n",
              scale_n, length(scale_runs_ms), scale_io_ms, scale_ms_median))

  rm(scale_dt)
  invisible(gc(FALSE))

  # 3. Optional fast parity cross-checks on real HF & discovery CSVs if present.
  extra_datasets <- structure(list(), names = character(0L))
  for (fname in c("parity_hf.csv", "parity_discovery.csv")) {
    fpath <- file.path(data_dir, fname)
    if (file.exists(fpath) && (proc.time()[["elapsed"]] - t_total_start) < 48.0) {
      cat(sprintf("[run] %s ...\n", fname))
      te0 <- proc.time()[["elapsed"]]
      edt <- data.table::fread(fpath, showProgress = FALSE)
      te1 <- proc.time()[["elapsed"]]
      e_est <- run_suite_on_dt(edt, parity_mode = TRUE, include_details = TRUE)
      te2 <- proc.time()[["elapsed"]]
      extra_datasets[[fname]] <- list(
        io_ms = (te1 - te0) * 1000.0,
        compute_ms = (te2 - te1) * 1000.0,
        estimates = e_est
      )
      cat(sprintf("  %s: io=%.2f ms | compute=%.2f ms\n",
                  fname, (te1 - te0) * 1000.0, (te2 - te1) * 1000.0))
      rm(edt)
    }
  }

  total_elapsed_ms <- (proc.time()[["elapsed"]] - t_total_start) * 1000.0
  result <- list(
    engine = "R",
    r_version = R.version.string,
    data_table_version = as.character(utils::packageVersion("data.table")),
    parity_metrics = parity_metrics,
    parity_ms = parity_ms,
    parity_io_ms = parity_io_ms,
    parity_compute_ms = parity_compute_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = as_json_array(scale_runs_ms),
    scale_io_ms = scale_io_ms,
    scale_n = scale_n,
    scale_metrics = scale_metrics,
    datasets = extra_datasets,
    total_elapsed_ms = total_elapsed_ms
  )

  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  json_text <- paste0(to_json(result), "\n")
  con <- file(out_path, open = "wb")
  on.exit(close(con), add = TRUE)
  writeChar(json_text, con, eos = NULL, useBytes = TRUE)
  cat(sprintf("Wrote %s (total elapsed: %.2f ms)\n", out_path, total_elapsed_ms))
}

main()
