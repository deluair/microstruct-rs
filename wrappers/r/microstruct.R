#!/usr/bin/env Rscript
# Zero-extra-crate R wrapper for the pure-Rust `microstruct` CLI engine.
#
# Marshals R data.frames / data.tables / matrices to temporary CSV files via
# `data.table::fwrite`, invokes the compiled `microstruct` binary (crate
# `microstruct-cli`) via `system2`, and parses the JSON output into tidy R
# lists and data.frames.
#
# Dependencies: base R + `data.table` (optional `jsonlite` fast-path; falls
# back automatically to the built-in pure base-R RFC-8259 JSON parser).
#
# Usage:
#   source("wrappers/r/microstruct.R")
#   res <- microstruct_liquidity(daily_dt)
#   res <- microstruct_pin(buys = df$buys, sells = df$sells)
#   res <- microstruct_discovery(venues_dt, bic = 5L)
#   res <- microstruct_volatility(hf_dt, kernel = "parzen")
#   res <- microstruct_vpin(hf_dt, bucket_volume = 100, window = 50L)

# ---------------------------------------------------------------------------
# Binary Discovery
# ---------------------------------------------------------------------------

.ms_detect_wrapper_dir <- function() {
  # 1. Rscript --file=...
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)))
  }
  # 2. source(".../microstruct.R")
  nframes <- sys.nframe()
  if (nframes > 0L) {
    for (i in seq_len(nframes)) {
      of <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
      if (is.character(of) && length(of) == 1L && nzchar(of)) {
        return(dirname(normalizePath(of, mustWork = FALSE)))
      }
    }
  }
  NULL
}

.ms_wrapper_dir <- .ms_detect_wrapper_dir()

.ms_is_executable <- function(path) {
  if (is.null(path) || !nzchar(path) || !file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  file.access(path, mode = 1L) == 0L
}

#' Locate the compiled `microstruct` Rust binary.
#'
#' Searches: (1) explicit `bin_path`, (2) `MICROSTRUCT_BIN` env var,
#' (3) `CARGO_TARGET_DIR/{release,debug}/microstruct`, (4) local/repo-relative
#' `target/{release,debug}/microstruct`, and (5) `PATH` (`microstruct` /
#' `microstruct-cli`).
#'
#' @param bin_path Optional explicit path to the compiled binary.
#' @return Normalized path to the executable.
microstruct_find_bin <- function(bin_path = NULL) {
  exe_suffix <- if (.Platform$OS.type == "windows") ".exe" else ""
  bin_names <- paste0(c("microstruct", "microstruct-cli"), exe_suffix)

  if (!is.null(bin_path)) {
    p <- path.expand(as.character(bin_path)[1L])
    if (.ms_is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("Specified microstruct binary is missing or not executable: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("MICROSTRUCT_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (.ms_is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("MICROSTRUCT_BIN points to a missing or non-executable path: %s", p), call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    troot <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(troot, prof, bin_names))
    }
  }

  search_roots <- c(
    getwd(),
    dirname(getwd()),
    dirname(dirname(getwd()))
  )
  if (!is.null(.ms_wrapper_dir) && nzchar(.ms_wrapper_dir)) {
    search_roots <- c(dirname(dirname(.ms_wrapper_dir)), search_roots)
  }
  search_roots <- unique(search_roots)
  for (root in search_roots) {
    for (prof in c("release", "debug")) {
      candidates <- c(candidates, file.path(root, "target", prof, bin_names))
    }
  }

  for (cand in candidates) {
    if (.ms_is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  on_path <- Sys.which(c("microstruct", "microstruct-cli"))
  found <- on_path[nzchar(on_path)]
  if (length(found) > 0L) {
    return(normalizePath(unname(found[1L]), mustWork = TRUE))
  }

  stop(
    paste(
      "Could not locate the compiled 'microstruct' binary.",
      "Run `cargo build --release` in microstruct-rs or set MICROSTRUCT_BIN."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure Base-R RFC-8259 JSON Parser (Zero External Dependencies)
# ---------------------------------------------------------------------------

.ms_parse_json_text <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  state <- new.env(parent = emptyenv())
  state$i <- 1L

  skip_ws <- function() {
    while (state$i <= n) {
      ch <- chars[state$i]
      if (ch == " " || ch == "\t" || ch == "\n" || ch == "\r") {
        state$i <- state$i + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    if (state$i > n || chars[state$i] != "\"") {
      stop(sprintf("JSON parse error: expected '\"' at position %d", state$i), call. = FALSE)
    }
    state$i <- state$i + 1L
    parts <- character(0L)
    seg_start <- state$i
    while (state$i <= n) {
      ch <- chars[state$i]
      if (ch == "\"") {
        if (state$i > seg_start) {
          parts <- c(parts, paste(chars[seg_start:(state$i - 1L)], collapse = ""))
        }
        state$i <- state$i + 1L
        return(paste(parts, collapse = ""))
      }
      if (ch == "\\") {
        if (state$i > seg_start) {
          parts <- c(parts, paste(chars[seg_start:(state$i - 1L)], collapse = ""))
        }
        state$i <- state$i + 1L
        if (state$i > n) {
          stop("JSON parse error: unterminated escape sequence", call. = FALSE)
        }
        esc <- chars[state$i]
        rep_ch <- switch(
          esc,
          "\"" = "\"",
          "\\" = "\\",
          "/" = "/",
          "b" = "\b",
          "f" = "\f",
          "n" = "\n",
          "r" = "\r",
          "t" = "\t",
          "u" = {
            if (state$i + 4L > n) {
              stop("JSON parse error: truncated \\uXXXX escape", call. = FALSE)
            }
            hex <- paste(chars[(state$i + 1L):(state$i + 4L)], collapse = "")
            state$i <- state$i + 4L
            intToUtf8(strtoi(hex, base = 16L))
          },
          stop(sprintf("JSON parse error: invalid escape \\%s", esc), call. = FALSE)
        )
        parts <- c(parts, rep_ch)
        state$i <- state$i + 1L
        seg_start <- state$i
      } else {
        state$i <- state$i + 1L
      }
    }
    stop("JSON parse error: unterminated string", call. = FALSE)
  }

  parse_number <- function() {
    start <- state$i
    while (state$i <= n) {
      ch <- chars[state$i]
      if ((ch >= "0" && ch <= "9") || ch == "-" || ch == "+" || ch == "." || ch == "e" || ch == "E") {
        state$i <- state$i + 1L
      } else {
        break
      }
    }
    raw_num <- paste(chars[start:(state$i - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(raw_num))
    if (is.na(val)) {
      stop(sprintf("JSON parse error: invalid number '%s'", raw_num), call. = FALSE)
    }
    val
  }

  parse_object <- function() {
    state$i <- state$i + 1L # consume '{'
    skip_ws()
    if (state$i <= n && chars[state$i] == "}") {
      state$i <- state$i + 1L
      return(structure(list(), names = character(0L)))
    }
    cap <- 16L
    keys <- character(cap)
    vals <- vector("list", cap)
    count <- 0L
    repeat {
      skip_ws()
      k <- parse_string()
      skip_ws()
      if (state$i > n || chars[state$i] != ":") {
        stop(sprintf("JSON parse error: expected ':' at position %d", state$i), call. = FALSE)
      }
      state$i <- state$i + 1L
      v <- parse_value()
      count <- count + 1L
      if (count > cap) {
        cap <- cap * 2L
        length(keys) <- cap
        length(vals) <- cap
      }
      keys[count] <- k
      vals[count] <- list(v)
      skip_ws()
      if (state$i > n) {
        stop("JSON parse error: unterminated object", call. = FALSE)
      }
      ch <- chars[state$i]
      if (ch == ",") {
        state$i <- state$i + 1L
      } else if (ch == "}") {
        state$i <- state$i + 1L
        break
      } else {
        stop(sprintf("JSON parse error: expected ',' or '}' at position %d", state$i), call. = FALSE)
      }
    }
    vals <- vals[seq_len(count)]
    names(vals) <- keys[seq_len(count)]
    vals
  }

  parse_array <- function() {
    state$i <- state$i + 1L # consume '['
    skip_ws()
    if (state$i <= n && chars[state$i] == "]") {
      state$i <- state$i + 1L
      return(list())
    }
    cap <- 16L
    vals <- vector("list", cap)
    count <- 0L
    repeat {
      v <- parse_value()
      count <- count + 1L
      if (count > cap) {
        cap <- cap * 2L
        length(vals) <- cap
      }
      vals[count] <- list(v)
      skip_ws()
      if (state$i > n) {
        stop("JSON parse error: unterminated array", call. = FALSE)
      }
      ch <- chars[state$i]
      if (ch == ",") {
        state$i <- state$i + 1L
      } else if (ch == "]") {
        state$i <- state$i + 1L
        break
      } else {
        stop(sprintf("JSON parse error: expected ',' or ']' at position %d", state$i), call. = FALSE)
      }
    }
    vals[seq_len(count)]
  }

  parse_value <- function() {
    skip_ws()
    if (state$i > n) {
      stop("JSON parse error: unexpected end of input", call. = FALSE)
    }
    ch <- chars[state$i]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      if (state$i + 3L <= n && paste(chars[state$i:(state$i + 3L)], collapse = "") == "true") {
        state$i <- state$i + 4L
        return(TRUE)
      }
      stop("JSON parse error: invalid literal starting with 't'", call. = FALSE)
    }
    if (ch == "f") {
      if (state$i + 4L <= n && paste(chars[state$i:(state$i + 4L)], collapse = "") == "false") {
        state$i <- state$i + 5L
        return(FALSE)
      }
      stop("JSON parse error: invalid literal starting with 'f'", call. = FALSE)
    }
    if (ch == "n") {
      if (state$i + 3L <= n && paste(chars[state$i:(state$i + 3L)], collapse = "") == "null") {
        state$i <- state$i + 4L
        return(NULL)
      }
      stop("JSON parse error: invalid literal starting with 'n'", call. = FALSE)
    }
    parse_number()
  }

  parse_value()
}

.ms_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = FALSE))
  }
  fsize <- file.info(path)$size
  if (is.na(fsize) || fsize <= 0L) {
    stop(sprintf("Empty or missing JSON output file: %s", path), call. = FALSE)
  }
  raw_bytes <- readBin(path, what = "raw", n = fsize)
  .ms_parse_json_text(rawToChar(raw_bytes))
}

# ---------------------------------------------------------------------------
# CSV Marshaling (data.table::fwrite) & Subprocess Execution
# ---------------------------------------------------------------------------

.ms_write_csv <- function(df, path) {
  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop(
      "Package 'data.table' is required for high-speed CSV marshaling via data.table::fwrite().",
      call. = FALSE
    )
  }
  if (is.matrix(df)) {
    df <- as.data.frame(df, stringsAsFactors = FALSE)
  }
  if (!is.data.frame(df)) {
    stop("Input `data` must be a CSV file path, data.frame, data.table, or matrix.", call. = FALSE)
  }
  data.table::fwrite(df, file = path, na = "")
  invisible(path)
}

.ms_find_col_ci <- function(nms, candidates) {
  low <- tolower(trimws(nms))
  idx <- match(candidates, low)
  idx <- idx[!is.na(idx)]
  if (length(idx) == 0L) NULL else nms[idx[1L]]
}

.ms_prepare_ohlcv_input <- function(data, tmp_csv, require_panel_cols = FALSE) {
  if (is.character(data) && length(data) == 1L) {
    return(list(path = data, is_temp = FALSE, multi_asset = FALSE))
  }
  if (is.numeric(data) && is.null(dim(data))) {
    df <- data.frame(
      timestamp = seq_along(data),
      open = as.double(data),
      high = as.double(data),
      low = as.double(data),
      close = as.double(data),
      volume = rep(1.0, length(data)),
      stringsAsFactors = FALSE
    )
    .ms_write_csv(df, tmp_csv)
    return(list(path = tmp_csv, is_temp = TRUE, multi_asset = FALSE))
  }

  is_dt <- inherits(data, "data.table")
  df <- if (is.matrix(data)) {
    as.data.frame(data, stringsAsFactors = FALSE)
  } else if (is_dt || is.data.frame(data)) {
    data
  } else {
    as.data.frame(data, stringsAsFactors = FALSE)
  }
  nms <- names(df)
  close_col <- .ms_find_col_ci(nms, c("close", "c"))
  if (is.null(close_col)) {
    stop("OHLCV input must contain a `close` column.", call. = FALSE)
  }
  need_open <- is.null(.ms_find_col_ci(nms, c("open", "o")))
  need_high <- is.null(.ms_find_col_ci(nms, c("high", "h")))
  need_low <- is.null(.ms_find_col_ci(nms, c("low", "l")))
  need_vol <- is.null(.ms_find_col_ci(nms, c("volume", "vol", "v")))
  need_ts <- is.null(.ms_find_col_ci(nms, c("timestamp", "open_time", "time", "date", "datetime", "day")))
  if (need_open || need_high || need_low || need_vol || need_ts) {
    df <- as.data.frame(df, stringsAsFactors = FALSE)
    n <- nrow(df)
    if (need_open) df$open <- df[[close_col]]
    if (need_high) df$high <- df[[close_col]]
    if (need_low) df$low <- df[[close_col]]
    if (need_vol) df$volume <- rep(1.0, n)
    if (need_ts) {
      if (isTRUE(require_panel_cols)) {
        df$date <- seq_len(n)
      } else {
        df$timestamp <- seq_len(n)
      }
    }
  }
  asset_col <- .ms_find_col_ci(
    names(df),
    c("asset", "symbol", "ticker", "permno", "id", "security", "index_name")
  )
  multi_asset <- !is.null(asset_col) && length(unique(df[[asset_col]])) >= 2L
  .ms_write_csv(df, tmp_csv)
  list(path = tmp_csv, is_temp = TRUE, multi_asset = multi_asset)
}

.ms_run_cli <- function(subcmd, args, bin_path = NULL) {
  bin <- microstruct_find_bin(bin_path)
  out_json <- tempfile(pattern = "microstruct_out_", fileext = ".json")
  on.exit(unlink(out_json, force = TRUE), add = TRUE)

  full_args <- c(subcmd, args, "--output", out_json)
  res <- suppressWarnings(system2(bin, args = full_args, stdout = TRUE, stderr = TRUE))
  status <- attr(res, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(res, collapse = "\n")
    stop(sprintf("microstruct %s failed (exit %d): %s", subcmd, status, msg), call. = FALSE)
  }
  if (!file.exists(out_json)) {
    stop(sprintf("microstruct %s did not produce expected JSON file.", subcmd), call. = FALSE)
  }
  .ms_read_json(out_json)
}

# ---------------------------------------------------------------------------
# Tidy Result Converters
# ---------------------------------------------------------------------------

.ms_num_or_na <- function(x) if (is.null(x)) NA_real_ else as.double(x)
.ms_int_or_na <- function(x) if (is.null(x)) NA_integer_ else as.integer(x)
.ms_chr_or_na <- function(x) if (is.null(x)) NA_character_ else as.character(x)
.ms_lgl_or_na <- function(x) if (is.null(x)) NA else isTRUE(x)
.ms_vec_num <- function(x) if (is.null(x)) NULL else vapply(x, .ms_num_or_na, double(1L))

.ms_tidy_pin_single <- function(raw) {
  pnames <- c("alpha", "delta", "mu", "eps_b", "eps_s")
  params <- c(
    alpha = .ms_num_or_na(raw$alpha),
    delta = .ms_num_or_na(raw$delta),
    mu = .ms_num_or_na(raw$mu),
    eps_b = .ms_num_or_na(raw$eps_b),
    eps_s = .ms_num_or_na(raw$eps_s)
  )
  se_params <- .ms_vec_num(raw$se_params)
  if (!is.null(se_params) && length(se_params) == 5L) {
    names(se_params) <- pnames
  }
  se_col <- if (is.null(se_params)) rep(NA_real_, 5L) else unname(se_params)
  coefs <- data.frame(
    parameter = pnames,
    estimate = unname(params),
    std_error = se_col,
    stringsAsFactors = FALSE
  )
  structure(
    list(
      pin = .ms_num_or_na(raw$pin),
      se_pin = .ms_num_or_na(raw$se_pin),
      params = params,
      se_params = se_params,
      coefficients = coefs,
      log_likelihood = .ms_num_or_na(raw$log_likelihood),
      kernel_log_likelihood = .ms_num_or_na(raw$kernel_log_likelihood),
      aic = .ms_num_or_na(raw$aic),
      bic = .ms_num_or_na(raw$bic),
      n_days = .ms_int_or_na(raw$n_days),
      n_starts_total = .ms_int_or_na(raw$n_starts_total),
      n_starts_feasible = .ms_int_or_na(raw$n_starts_feasible),
      n_starts_converged = .ms_int_or_na(raw$n_starts_converged),
      best_iterations = .ms_int_or_na(raw$best_iterations),
      at_boundary = .ms_lgl_or_na(raw$at_boundary),
      elapsed_ms = .ms_num_or_na(raw$elapsed_ms)
    ),
    class = "microstruct_pin"
  )
}

.ms_tidy_pin_panel <- function(panel_obj, elapsed_ms = NA_real_) {
  assets <- panel_obj$assets
  df <- data.frame(
    asset = vapply(assets, function(a) .ms_chr_or_na(a$asset), character(1L)),
    n_days = vapply(assets, function(a) .ms_int_or_na(a$n_days), integer(1L)),
    pin = vapply(assets, function(a) .ms_num_or_na(a$pin), double(1L)),
    se_pin = vapply(assets, function(a) .ms_num_or_na(a$se_pin), double(1L)),
    alpha = vapply(assets, function(a) .ms_num_or_na(a$alpha), double(1L)),
    delta = vapply(assets, function(a) .ms_num_or_na(a$delta), double(1L)),
    mu = vapply(assets, function(a) .ms_num_or_na(a$mu), double(1L)),
    eps_b = vapply(assets, function(a) .ms_num_or_na(a$eps_b), double(1L)),
    eps_s = vapply(assets, function(a) .ms_num_or_na(a$eps_s), double(1L)),
    log_likelihood = vapply(assets, function(a) .ms_num_or_na(a$log_likelihood), double(1L)),
    aic = vapply(assets, function(a) .ms_num_or_na(a$aic), double(1L)),
    bic = vapply(assets, function(a) .ms_num_or_na(a$bic), double(1L)),
    at_boundary = vapply(assets, function(a) .ms_lgl_or_na(a$at_boundary), logical(1L)),
    stringsAsFactors = FALSE
  )
  attr(df, "pin_summary") <- panel_obj$pin_summary
  attr(df, "elapsed_ms") <- elapsed_ms
  df
}

.ms_tidy_vpin <- function(raw) {
  summary_df <- data.frame(
    bucket_volume = .ms_num_or_na(raw$bucket_volume),
    window_buckets = .ms_int_or_na(raw$window_buckets),
    n_bars_processed = .ms_int_or_na(raw$n_bars_processed),
    n_buckets_completed = .ms_int_or_na(raw$n_buckets_completed),
    n_vpin_obs = .ms_int_or_na(raw$n_vpin_obs),
    mean_vpin = .ms_num_or_na(raw$mean_vpin),
    std_vpin = .ms_num_or_na(raw$std_vpin),
    min_vpin = .ms_num_or_na(raw$min_vpin),
    max_vpin = .ms_num_or_na(raw$max_vpin),
    last_vpin = .ms_num_or_na(raw$last_vpin),
    last_cdf_full = .ms_num_or_na(raw$last_cdf_full),
    last_cdf_expanding = .ms_num_or_na(raw$last_cdf_expanding),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      bucket_volume = .ms_num_or_na(raw$bucket_volume),
      window_buckets = .ms_int_or_na(raw$window_buckets),
      sigma_dp = .ms_num_or_na(raw$sigma_dp),
      n_bars_processed = .ms_int_or_na(raw$n_bars_processed),
      n_buckets_completed = .ms_int_or_na(raw$n_buckets_completed),
      trailing_volume_discarded = .ms_num_or_na(raw$trailing_volume_discarded),
      n_vpin_obs = .ms_int_or_na(raw$n_vpin_obs),
      mean_vpin = .ms_num_or_na(raw$mean_vpin),
      std_vpin = .ms_num_or_na(raw$std_vpin),
      min_vpin = .ms_num_or_na(raw$min_vpin),
      max_vpin = .ms_num_or_na(raw$max_vpin),
      first_vpin = .ms_num_or_na(raw$first_vpin),
      last_vpin = .ms_num_or_na(raw$last_vpin),
      last_cdf_full = .ms_num_or_na(raw$last_cdf_full),
      last_cdf_expanding = .ms_num_or_na(raw$last_cdf_expanding),
      elapsed_ms = .ms_num_or_na(raw$elapsed_ms),
      summary = summary_df
    ),
    class = "microstruct_vpin"
  )
}

.ms_tidy_liquidity_single <- function(raw) {
  spreads <- c(
    roll = .ms_num_or_na(raw$roll_spread),
    corwin_schultz = .ms_num_or_na(raw$corwin_schultz_spread),
    abdi_ranaldo_two_day = .ms_num_or_na(raw$abdi_ranaldo_two_day),
    abdi_ranaldo_pooled = .ms_num_or_na(raw$abdi_ranaldo_pooled)
  )
  tbl <- data.frame(
    asset = .ms_chr_or_na(raw$asset),
    n_days = .ms_int_or_na(raw$n_days),
    roll_spread = .ms_num_or_na(raw$roll_spread),
    roll_harris_signed = .ms_num_or_na(raw$roll_harris_signed),
    roll_autocov = .ms_num_or_na(raw$roll_autocov),
    corwin_schultz_spread = .ms_num_or_na(raw$corwin_schultz_spread),
    corwin_schultz_vol = .ms_num_or_na(raw$corwin_schultz_vol),
    abdi_ranaldo_two_day = .ms_num_or_na(raw$abdi_ranaldo_two_day),
    abdi_ranaldo_pooled = .ms_num_or_na(raw$abdi_ranaldo_pooled),
    amihud_illiq = .ms_num_or_na(raw$amihud_illiq),
    amihud_median = .ms_num_or_na(raw$amihud_median),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      asset = .ms_chr_or_na(raw$asset),
      n_days = .ms_int_or_na(raw$n_days),
      roll_spread = .ms_num_or_na(raw$roll_spread),
      roll_harris_signed = .ms_num_or_na(raw$roll_harris_signed),
      roll_autocov = .ms_num_or_na(raw$roll_autocov),
      corwin_schultz_spread = .ms_num_or_na(raw$corwin_schultz_spread),
      corwin_schultz_vol = .ms_num_or_na(raw$corwin_schultz_vol),
      abdi_ranaldo_two_day = .ms_num_or_na(raw$abdi_ranaldo_two_day),
      abdi_ranaldo_pooled = .ms_num_or_na(raw$abdi_ranaldo_pooled),
      amihud_illiq = .ms_num_or_na(raw$amihud_illiq),
      amihud_median = .ms_num_or_na(raw$amihud_median),
      spreads = spreads,
      table = tbl,
      elapsed_ms = .ms_num_or_na(raw$elapsed_ms)
    ),
    class = "microstruct_liquidity"
  )
}

.ms_tidy_liquidity_panel <- function(records) {
  data.frame(
    asset = vapply(records, function(r) .ms_chr_or_na(r$asset), character(1L)),
    n_days = vapply(records, function(r) .ms_int_or_na(r$n_days), integer(1L)),
    roll_spread = vapply(records, function(r) .ms_num_or_na(r$roll_spread), double(1L)),
    corwin_schultz_spread = vapply(records, function(r) .ms_num_or_na(r$corwin_schultz_spread), double(1L)),
    abdi_ranaldo_two_day = vapply(records, function(r) .ms_num_or_na(r$abdi_ranaldo_two_day), double(1L)),
    abdi_ranaldo_pooled = vapply(records, function(r) .ms_num_or_na(r$abdi_ranaldo_pooled), double(1L)),
    amihud_illiq = vapply(records, function(r) .ms_num_or_na(r$amihud_illiq), double(1L)),
    stringsAsFactors = FALSE
  )
}

.ms_tidy_discovery <- function(raw) {
  sh <- raw$shares
  venues <- vapply(sh, function(s) .ms_chr_or_na(s$venue), character(1L))
  shares_df <- data.frame(
    venue_index = vapply(sh, function(s) .ms_int_or_na(s$venue_index), integer(1L)),
    venue = venues,
    hasbrouck_lower = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_lower), double(1L)),
    hasbrouck_upper = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_upper), double(1L)),
    hasbrouck_mid = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_mid), double(1L)),
    hasbrouck_mean = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_mean), double(1L)),
    hasbrouck_first_pos = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_first_pos), double(1L)),
    hasbrouck_last_pos = vapply(sh, function(s) .ms_num_or_na(s$hasbrouck_last_pos), double(1L)),
    gonzalo_granger = vapply(sh, function(s) .ms_num_or_na(s$gonzalo_granger), double(1L)),
    modified_is = vapply(sh, function(s) .ms_num_or_na(s$modified_is), double(1L)),
    stringsAsFactors = FALSE
  )
  alpha_perp <- .ms_vec_num(raw$alpha_perp)
  psi <- .ms_vec_num(raw$psi)
  if (!is.null(alpha_perp) && length(alpha_perp) == length(venues)) {
    names(alpha_perp) <- venues
  }
  if (!is.null(psi) && length(psi) == length(venues)) {
    names(psi) <- venues
  }
  structure(
    list(
      n_venues = .ms_int_or_na(raw$n_venues),
      lags = .ms_int_or_na(raw$lags),
      t_eff = .ms_int_or_na(raw$t_eff),
      n_regressors = .ms_int_or_na(raw$n_regressors),
      permanent_variance = .ms_num_or_na(raw$permanent_variance),
      aic = .ms_num_or_na(raw$aic),
      bic = .ms_num_or_na(raw$bic),
      hqic = .ms_num_or_na(raw$hqic),
      exact_permutations = .ms_lgl_or_na(raw$exact_permutations),
      n_permutations_evaluated = .ms_int_or_na(raw$n_permutations_evaluated),
      alpha_perp = alpha_perp,
      psi = psi,
      shares = shares_df,
      elapsed_ms = .ms_num_or_na(raw$elapsed_ms)
    ),
    class = "microstruct_discovery"
  )
}

.ms_tidy_volatility <- function(raw) {
  summary_df <- data.frame(
    n_returns = .ms_int_or_na(raw$n_returns),
    realized_variance = .ms_num_or_na(raw$realized_variance),
    realized_kernel = .ms_num_or_na(raw$realized_kernel),
    bandwidth = .ms_num_or_na(raw$bandwidth),
    max_lag_used = .ms_int_or_na(raw$max_lag_used),
    bipower_variation = .ms_num_or_na(raw$bipower_variation),
    staggered_bipower_variation = .ms_num_or_na(raw$staggered_bipower_variation),
    tri_power_quarticity = .ms_num_or_na(raw$tri_power_quarticity),
    jump_variation = .ms_num_or_na(raw$jump_variation),
    continuous_variation = .ms_num_or_na(raw$continuous_variation),
    relative_jump = .ms_num_or_na(raw$relative_jump),
    z_linear = .ms_num_or_na(raw$z_linear),
    z_ratio = .ms_num_or_na(raw$z_ratio),
    z_log_ratio = .ms_num_or_na(raw$z_log_ratio),
    p_value_ratio = .ms_num_or_na(raw$p_value_ratio),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      n_returns = .ms_int_or_na(raw$n_returns),
      realized_variance = .ms_num_or_na(raw$realized_variance),
      realized_kernel = .ms_num_or_na(raw$realized_kernel),
      bandwidth = .ms_num_or_na(raw$bandwidth),
      max_lag_used = .ms_int_or_na(raw$max_lag_used),
      noise_variance_est = .ms_num_or_na(raw$noise_variance_est),
      preliminary_iv_est = .ms_num_or_na(raw$preliminary_iv_est),
      xi_squared = .ms_num_or_na(raw$xi_squared),
      bipower_variation = .ms_num_or_na(raw$bipower_variation),
      staggered_bipower_variation = .ms_num_or_na(raw$staggered_bipower_variation),
      tri_power_quarticity = .ms_num_or_na(raw$tri_power_quarticity),
      jump_variation = .ms_num_or_na(raw$jump_variation),
      continuous_variation = .ms_num_or_na(raw$continuous_variation),
      relative_jump = .ms_num_or_na(raw$relative_jump),
      z_linear = .ms_num_or_na(raw$z_linear),
      z_ratio = .ms_num_or_na(raw$z_ratio),
      z_log_ratio = .ms_num_or_na(raw$z_log_ratio),
      p_value_ratio = .ms_num_or_na(raw$p_value_ratio),
      elapsed_ms = .ms_num_or_na(raw$elapsed_ms),
      summary = summary_df
    ),
    class = "microstruct_volatility"
  )
}

# ---------------------------------------------------------------------------
# Public Estimator Wrappers
# ---------------------------------------------------------------------------

#' Estimate EKOP (1996) / Yan & Zhang (2012) PIN via multi-start MLE.
#'
#' @param data A CSV path, data.frame/data.table with `buys` and `sells` columns
#'   (plus optional `asset` for panel PIN), or NULL when `buys` and `sells`
#'   vectors are supplied directly.
#' @param buys Optional numeric vector of daily buyer-initiated trade counts.
#' @param sells Optional numeric vector of daily seller-initiated trade counts.
#' @param asset Optional asset identifier vector for panel PIN estimation.
#' @param panel Logical or NULL (auto-detect multi-asset panels).
#' @param symmetric Restrict `eps_b == eps_s` (single-asset mode).
#' @param compute_se Compute Louis (1982) delta-method standard errors (single-asset mode).
#' @param threads Worker threads (`0L` uses all available cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list (`microstruct_pin`) for single-asset or `data.frame` for panel mode.
microstruct_pin <- function(
  data = NULL,
  buys = NULL,
  sells = NULL,
  asset = NULL,
  panel = NULL,
  symmetric = FALSE,
  compute_se = TRUE,
  threads = 0L,
  bin_path = NULL
) {
  tmp_csv <- tempfile(pattern = "microstruct_pin_", fileext = ".csv")
  is_temp <- FALSE
  detected_panel <- FALSE

  if (!is.null(buys) && !is.null(sells)) {
    df <- data.frame(buys = as.double(buys), sells = as.double(sells), stringsAsFactors = FALSE)
    if (!is.null(asset)) {
      df <- cbind(data.frame(asset = as.character(asset), stringsAsFactors = FALSE), df)
      detected_panel <- length(unique(df$asset)) >= 2L
    }
    .ms_write_csv(df, tmp_csv)
    input_path <- tmp_csv
    is_temp <- TRUE
  } else if (is.character(data) && length(data) == 1L) {
    input_path <- data
  } else if (!is.null(data)) {
    df <- if (is.matrix(data)) {
      as.data.frame(data, stringsAsFactors = FALSE)
    } else if (inherits(data, "data.table") || is.data.frame(data)) {
      data
    } else {
      as.data.frame(data, stringsAsFactors = FALSE)
    }
    acol <- .ms_find_col_ci(names(df), c("asset", "symbol", "ticker", "permno", "id", "security", "firm"))
    if (!is.null(acol) && length(unique(df[[acol]])) >= 2L) {
      detected_panel <- TRUE
    }
    .ms_write_csv(df, tmp_csv)
    input_path <- tmp_csv
    is_temp <- TRUE
  } else {
    stop("Provide either `data` (CSV path or data.frame) or both `buys` and `sells` vectors.", call. = FALSE)
  }
  if (is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  use_panel <- if (is.null(panel)) detected_panel else isTRUE(panel)
  if (use_panel) {
    if (isTRUE(symmetric) || !isTRUE(compute_se)) {
      stop("`symmetric = TRUE` and `compute_se = FALSE` are only supported in single-asset PIN mode.", call. = FALSE)
    }
    raw <- .ms_run_cli(
      "parity",
      c("--input", input_path, "--estimator", "pin", "--threads", as.character(as.integer(threads))),
      bin_path = bin_path
    )
    if (is.null(raw$parity$panel_pin)) {
      stop("CLI did not return panel_pin output; verify input has >= 2 assets.", call. = FALSE)
    }
    return(.ms_tidy_pin_panel(raw$parity$panel_pin, elapsed_ms = .ms_num_or_na(raw$elapsed_ms)))
  }

  args <- c("--input", input_path, "--threads", as.character(as.integer(threads)))
  if (isTRUE(symmetric)) args <- c(args, "--symmetric")
  if (!isTRUE(compute_se)) args <- c(args, "--no-se")
  raw <- .ms_run_cli("pin", args, bin_path = bin_path)
  .ms_tidy_pin_single(raw)
}

#' Estimate ELO (2012) VPIN order-flow toxicity with Bulk Volume Classification.
#'
#' @param data CSV path or data.frame/data.table containing OHLCV columns (`close`, `volume`).
#' @param bucket_volume Optional volume bucket size `V`.
#' @param window Rolling window size `n` in buckets (default `50L`).
#' @param df Optional Student-t degrees of freedom (`NULL` = Standard Normal BVC).
#' @param mode One of `"time-bar"`, `"volume-bucket"`, or `"exact"`.
#' @param open_to_close Use `close - open` instead of `close_t - close_{t-1}`.
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list (`microstruct_vpin`) including a 1-row `$summary` data.frame.
microstruct_vpin <- function(
  data,
  bucket_volume = NULL,
  window = 50L,
  df = NULL,
  mode = c("time-bar", "volume-bucket", "exact"),
  open_to_close = FALSE,
  threads = 0L,
  bin_path = NULL
) {
  mode <- match.arg(mode)
  tmp_csv <- tempfile(pattern = "microstruct_vpin_", fileext = ".csv")
  prep <- .ms_prepare_ohlcv_input(data, tmp_csv)
  if (prep$is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  args <- c(
    "--input", prep$path,
    "--window", as.character(as.integer(window)),
    "--mode", mode,
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(bucket_volume)) {
    args <- c(args, "--bucket-volume", sprintf("%.17g", as.double(bucket_volume)))
  }
  if (!is.null(df)) {
    args <- c(args, "--df", sprintf("%.17g", as.double(df)))
  }
  if (isTRUE(open_to_close)) {
    args <- c(args, "--open-to-close")
  }
  raw <- .ms_run_cli("vpin", args, bin_path = bin_path)
  .ms_tidy_vpin(raw)
}

#' Estimate Roll (1984), Corwin-Schultz (2012), Abdi-Ranaldo (2017) & Amihud (2002).
#'
#' @param data CSV path or data.frame/data.table with OHLCV columns (plus `asset` for panels).
#' @param panel Logical or NULL (auto-detect multi-asset panels from in-memory tables).
#' @param overnight Overnight adjustment: `"additive"`, `"none"`, or `"multiplicative"`.
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy `data.frame` (one row per asset) for panel mode, or tidy list
#'   (`microstruct_liquidity`) for single-asset mode.
microstruct_liquidity <- function(
  data,
  panel = NULL,
  overnight = c("additive", "none", "multiplicative"),
  threads = 0L,
  bin_path = NULL
) {
  overnight <- match.arg(overnight)
  tmp_csv <- tempfile(pattern = "microstruct_liq_", fileext = ".csv")
  prep <- .ms_prepare_ohlcv_input(data, tmp_csv, require_panel_cols = isTRUE(panel))
  if (prep$is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  use_panel <- if (is.null(panel)) prep$multi_asset else isTRUE(panel)
  args <- c(
    "--input", prep$path,
    "--overnight", overnight,
    "--threads", as.character(as.integer(threads))
  )
  if (use_panel) {
    args <- c(args, "--panel")
  }
  raw <- .ms_run_cli("liquidity", args, bin_path = bin_path)
  if (use_panel) {
    return(.ms_tidy_liquidity_panel(raw))
  }
  .ms_tidy_liquidity_single(raw)
}

#' Estimate Hasbrouck (1995), Gonzalo-Granger (1995), and Lien-Shrestha (2009) shares.
#'
#' @param data CSV path, data.frame/data.table, or numeric matrix of synchronous
#'   log-prices across `N >= 2` venues.
#' @param lags,aic,bic,hqic Mutually exclusive VECM lag options.
#' @param intercept Include VECM intercept (`FALSE` passes `--no-intercept`).
#' @param mle_dof Use MLE covariance divisor `T_eff` instead of `T_eff - P`.
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list (`microstruct_discovery`) with `$shares` as a `data.frame`.
microstruct_discovery <- function(
  data,
  lags = NULL,
  aic = NULL,
  bic = NULL,
  hqic = NULL,
  intercept = TRUE,
  mle_dof = FALSE,
  threads = 0L,
  bin_path = NULL
) {
  n_lag_opts <- sum(!vapply(list(lags, aic, bic, hqic), is.null, logical(1L)))
  if (n_lag_opts > 1L) {
    stop("Specify at most one of `lags`, `aic`, `bic`, or `hqic`.", call. = FALSE)
  }

  tmp_csv <- tempfile(pattern = "microstruct_disc_", fileext = ".csv")
  is_temp <- FALSE
  if (is.character(data) && length(data) == 1L) {
    input_path <- data
  } else {
    df <- if (is.matrix(data)) {
      cn <- colnames(data)
      if (is.null(cn)) cn <- paste0("venue_", seq_len(ncol(data)))
      d <- as.data.frame(data, stringsAsFactors = FALSE)
      names(d) <- cn
      d
    } else if (inherits(data, "data.table") || is.data.frame(data)) {
      data
    } else {
      as.data.frame(data, stringsAsFactors = FALSE)
    }
    first_low <- tolower(trimws(names(df)[1L]))
    if (!(first_low %in% c("timestamp", "time", "date", "datetime", "open_time"))) {
      df <- cbind(data.frame(timestamp = seq_len(nrow(df)), stringsAsFactors = FALSE), as.data.frame(df, stringsAsFactors = FALSE))
    }
    if (ncol(df) < 3L) {
      stop("Price discovery requires a timestamp column plus at least 2 venue price columns.", call. = FALSE)
    }
    .ms_write_csv(df, tmp_csv)
    input_path <- tmp_csv
    is_temp <- TRUE
  }
  if (is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  args <- c("--input", input_path, "--threads", as.character(as.integer(threads)))
  if (!is.null(lags)) {
    args <- c(args, "--lags", as.character(as.integer(lags)))
  } else if (!is.null(aic)) {
    args <- c(args, "--aic", as.character(as.integer(aic)))
  } else if (!is.null(bic)) {
    args <- c(args, "--bic", as.character(as.integer(bic)))
  } else if (!is.null(hqic)) {
    args <- c(args, "--hqic", as.character(as.integer(hqic)))
  }
  if (!isTRUE(intercept)) args <- c(args, "--no-intercept")
  if (isTRUE(mle_dof)) args <- c(args, "--mle-dof")

  raw <- .ms_run_cli("discovery", args, bin_path = bin_path)
  .ms_tidy_discovery(raw)
}

#' Estimate BNHLS (2008/2009) Realized Kernel & BNS (2004/2006) Bipower Variation.
#'
#' @param data CSV path, data.frame/data.table with `close`, or numeric vector of prices.
#' @param kernel Kernel function: `"parzen"`, `"bartlett"`, `"cubic"`, or `"th2"`.
#' @param bandwidth Optional fixed bandwidth `H` (`NULL` = optimal plug-in `H*`).
#' @param jitter Optional endpoint jittering window `M`.
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list (`microstruct_volatility`) with 1-row `$summary` data.frame.
microstruct_volatility <- function(
  data,
  kernel = c("parzen", "bartlett", "cubic", "th2"),
  bandwidth = NULL,
  jitter = NULL,
  threads = 0L,
  bin_path = NULL
) {
  kernel <- match.arg(kernel)
  tmp_csv <- tempfile(pattern = "microstruct_vol_", fileext = ".csv")
  prep <- .ms_prepare_ohlcv_input(data, tmp_csv)
  if (prep$is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  args <- c(
    "--input", prep$path,
    "--kernel", kernel,
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(bandwidth)) {
    args <- c(args, "--bandwidth", sprintf("%.17g", as.double(bandwidth)))
  }
  if (!is.null(jitter)) {
    args <- c(args, "--jitter", as.character(as.integer(jitter)))
  }
  raw <- .ms_run_cli("volatility", args, bin_path = bin_path)
  .ms_tidy_volatility(raw)
}

#' Run `microstruct estimate` with automatic schema detection.
#'
#' @param data CSV path or data.frame/data.table.
#' @param estimator One of `"auto"`, `"pin"`, `"vpin"`, `"liquidity"`, `"discovery"`, `"volatility"`.
#' @param lags,bucket_volume,window,bandwidth Optional estimator parameters.
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list containing timing metadata and `$estimates`.
microstruct_estimate <- function(
  data,
  estimator = c("auto", "pin", "vpin", "liquidity", "discovery", "volatility"),
  lags = NULL,
  bucket_volume = NULL,
  window = NULL,
  bandwidth = NULL,
  threads = 0L,
  bin_path = NULL
) {
  estimator <- match.arg(estimator)
  tmp_csv <- tempfile(pattern = "microstruct_est_", fileext = ".csv")
  is_temp <- FALSE
  if (is.character(data) && length(data) == 1L) {
    input_path <- data
  } else {
    .ms_write_csv(data, tmp_csv)
    input_path <- tmp_csv
    is_temp <- TRUE
  }
  if (is_temp) {
    on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)
  }

  args <- c(
    "--input", input_path,
    "--estimator", estimator,
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(lags)) args <- c(args, "--lags", as.character(as.integer(lags)))
  if (!is.null(bucket_volume)) args <- c(args, "--bucket-volume", sprintf("%.17g", as.double(bucket_volume)))
  if (!is.null(window)) args <- c(args, "--window", as.character(as.integer(window)))
  if (!is.null(bandwidth)) args <- c(args, "--bandwidth", sprintf("%.17g", as.double(bandwidth)))

  raw <- .ms_run_cli("estimate", args, bin_path = bin_path)
  if (!is.null(raw$estimates$discovery)) {
    raw$estimates$discovery <- .ms_tidy_discovery(raw$estimates$discovery)
  }
  if (!is.null(raw$estimates$volatility)) {
    raw$estimates$volatility <- .ms_tidy_volatility(raw$estimates$volatility)
  }
  if (!is.null(raw$estimates$vpin)) {
    raw$estimates$vpin <- .ms_tidy_vpin(raw$estimates$vpin)
  }
  if (!is.null(raw$estimates$pin)) {
    raw$estimates$pin <- .ms_tidy_pin_single(raw$estimates$pin)
  }
  raw
}

#' Run the built-in 5-family synthetic demonstration (`microstruct demo --json`).
#'
#' @param threads Worker threads (`0L` = all cores).
#' @param bin_path Optional explicit path to the `microstruct` binary.
#' @return Tidy list with `$pin`, `$vpin_normal`, `$vpin_student_t`, `$discovery`, `$volatility`.
microstruct_demo <- function(threads = 0L, bin_path = NULL) {
  raw <- .ms_run_cli(
    "demo",
    c("--json", "--threads", as.character(as.integer(threads))),
    bin_path = bin_path
  )
  list(
    command = raw$command,
    threads = .ms_int_or_na(raw$threads),
    total_ms = .ms_num_or_na(raw$total_ms),
    pin = .ms_tidy_pin_single(raw$pin),
    vpin_normal = .ms_tidy_vpin(raw$vpin_normal),
    vpin_student_t = .ms_tidy_vpin(raw$vpin_student_t),
    discovery = .ms_tidy_discovery(raw$discovery),
    volatility = .ms_tidy_volatility(raw$volatility)
  )
}

#' Unified R entry point dispatching to any `microstruct` subcommand.
#'
#' @param data Input CSV path, data.frame/data.table, matrix, or numeric vector (ignored for `"demo"`).
#' @param command Subcommand: `"estimate"`, `"pin"`, `"vpin"`, `"liquidity"`, `"discovery"`, `"volatility"`, or `"demo"`.
#' @param ... Additional arguments forwarded to the corresponding `microstruct_<command>()` wrapper.
#' @return Tidy R list or `data.frame`.
microstruct <- function(
  data = NULL,
  command = c("estimate", "pin", "vpin", "liquidity", "discovery", "volatility", "demo"),
  ...
) {
  command <- match.arg(command)
  switch(
    command,
    estimate = microstruct_estimate(data = data, ...),
    pin = microstruct_pin(data = data, ...),
    vpin = microstruct_vpin(data = data, ...),
    liquidity = microstruct_liquidity(data = data, ...),
    discovery = microstruct_discovery(data = data, ...),
    volatility = microstruct_volatility(data = data, ...),
    demo = microstruct_demo(...)
  )
}

# ---------------------------------------------------------------------------
# Runnable Self-Contained Example (when invoked via `Rscript wrappers/r/microstruct.R`)
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  cat("microstruct binary:", microstruct_find_bin(), "\n")
  demo_res <- microstruct_demo(threads = 2L)
  cat(sprintf("PIN MLE     : %.6f (SE = %.6f)\n", demo_res$pin$pin, demo_res$pin$se_pin))
  cat(sprintf("VPIN Normal : mean = %.4f (%d buckets)\n",
              demo_res$vpin_normal$mean_vpin, demo_res$vpin_normal$n_buckets_completed))
  cat("Price Discovery Shares:\n")
  print(demo_res$discovery$shares[, c("venue", "hasbrouck_lower", "hasbrouck_mid", "hasbrouck_upper", "gonzalo_granger", "modified_is")])
  cat(sprintf("Parzen RK   : %.6e | BV: %.6e | Jump Z_ratio: %.3f\n",
              demo_res$volatility$realized_kernel,
              demo_res$volatility$bipower_variation,
              demo_res$volatility$z_ratio))
}
