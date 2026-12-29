//! Zero-dependency CSV readers and JSON formatting utilities for microstructure datasets.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use crate::error::{MicrostructError, Result};
use crate::linalg::Matrix;

/// Single OHLCV bar (intraday kline or daily bar) with optional exchange-reported buyer volume.
#[derive(Debug, Clone, PartialEq)]
pub struct OhlcvBar {
    /// Timestamp or date string as recorded in the source file.
    pub timestamp: String,
    /// Opening price.
    pub open: f64,
    /// Period high price.
    pub high: f64,
    /// Period low price.
    pub low: f64,
    /// Closing price.
    pub close: f64,
    /// Total traded volume (base units or shares).
    pub volume: f64,
    /// Optional exact buyer-initiated (taker-buy) volume if supplied by the venue feed.
    pub taker_buy_volume: Option<f64>,
}

/// Single row of a multi-asset daily OHLCV panel.
#[derive(Debug, Clone, PartialEq)]
pub struct DailyOhlcvRow {
    /// Asset identifier or ticker symbol.
    pub asset: String,
    /// Trading date label.
    pub date: String,
    /// Opening price.
    pub open: f64,
    /// Daily high price.
    pub high: f64,
    /// Daily low price.
    pub low: f64,
    /// Daily closing price.
    pub close: f64,
    /// Daily trading volume (shares or units).
    pub volume: f64,
}

/// Daily buyer-initiated and seller-initiated trade counts for PIN estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuySellDay {
    /// Number of buyer-initiated trades on the day (`B_t >= 0`).
    pub buys: f64,
    /// Number of seller-initiated trades on the day (`S_t >= 0`).
    pub sells: f64,
}

/// Synchronous multi-venue price matrix for Hasbrouck / Gonzalo-Granger price discovery.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiVenuePrices {
    /// Names of the `N` markets/venues (matching the columns of `prices`).
    pub venue_names: Vec<String>,
    /// Row timestamp labels (length `T`).
    pub timestamps: Vec<String>,
    /// `T x N` matrix of synchronous log-prices (or prices).
    pub prices: Matrix,
}

/// Splits a single RFC-4180 CSV line into trimmed fields, supporting quoted strings and `""` escapes.
pub fn parse_csv_line(line: &str, line_no: usize) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(current.trim().to_string());
                    current.clear();
                }
                '"' if current.trim().is_empty() => {
                    current.clear();
                    in_quotes = true;
                }
                '\r' => {}
                other => current.push(other),
            }
        }
    }
    if in_quotes {
        return Err(MicrostructError::ParseError {
            line: line_no,
            detail: "unterminated quoted CSV field".to_string(),
        });
    }
    fields.push(current.trim().to_string());
    Ok(fields)
}

fn find_col(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for (idx, h) in headers.iter().enumerate() {
        let lower = h.trim_start_matches('\u{feff}').trim().to_ascii_lowercase();
        if candidates.iter().any(|&c| lower == c) {
            return Some(idx);
        }
    }
    None
}

#[inline]
fn split_unquoted_ranges(line: &str, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = line.as_bytes();
    let mut len = bytes.len();
    while len > 0 && (bytes[len - 1] == b'\n' || bytes[len - 1] == b'\r') {
        len -= 1;
    }
    let mut seg_start = 0usize;
    let mut idx = 0usize;
    while idx <= len {
        if idx == len || bytes[idx] == b',' {
            let mut s = seg_start;
            let mut e = idx;
            while s < e && bytes[s].is_ascii_whitespace() {
                s += 1;
            }
            while e > s && bytes[e - 1].is_ascii_whitespace() {
                e -= 1;
            }
            out.push((s, e));
            seg_start = idx + 1;
        }
        idx += 1;
    }
}

#[inline]
fn get_range_field<'a>(line: &'a str, ranges: &[(usize, usize)], col: usize) -> Option<&'a str> {
    ranges.get(col).map(|&(s, e)| &line[s..e])
}

#[inline]
fn parse_f64_str(raw: &str, name: &str, line_no: usize) -> Result<f64> {
    let val = raw
        .parse::<f64>()
        .map_err(|_| MicrostructError::ParseError {
            line: line_no,
            detail: format!("invalid f64 for column '{name}': '{raw}'"),
        })?;
    if !val.is_finite() {
        return Err(MicrostructError::NonFiniteValue {
            context: "io::parse_f64_field",
            index: Some(line_no),
        });
    }
    Ok(val)
}

#[inline]
fn parse_f64_range(
    line: &str,
    ranges: &[(usize, usize)],
    col: usize,
    name: &str,
    line_no: usize,
) -> Result<f64> {
    let raw = get_range_field(line, ranges, col).ok_or_else(|| MicrostructError::ParseError {
        line: line_no,
        detail: format!("missing column '{name}' at index {col}"),
    })?;
    parse_f64_str(raw, name, line_no)
}

#[inline]
fn parse_f64_slice<S: AsRef<str>>(
    fields: &[S],
    col: usize,
    name: &str,
    line_no: usize,
) -> Result<f64> {
    let raw = fields
        .get(col)
        .ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: format!("missing column '{name}' at index {col}"),
        })?;
    parse_f64_str(raw.as_ref(), name, line_no)
}

fn read_first_nonempty_line<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    empty_msg: &str,
) -> Result<usize> {
    let mut line_no = 0usize;
    loop {
        buf.clear();
        let n = reader.read_line(buf)?;
        if n == 0 {
            return Err(MicrostructError::ParseError {
                line: 0,
                detail: empty_msg.to_string(),
            });
        }
        line_no += 1;
        if !buf.trim().is_empty() {
            return Ok(line_no);
        }
    }
}

/// Reads an OHLCV CSV from any buffered reader using zero-allocation reusable line buffers.
pub fn read_ohlcv_csv_reader<R: BufRead>(mut reader: R) -> Result<Vec<OhlcvBar>> {
    let mut line_buf = String::with_capacity(256);
    let mut line_no =
        read_first_nonempty_line(&mut reader, &mut line_buf, "empty OHLCV CSV input")?;
    let headers = parse_csv_line(
        line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]),
        line_no,
    )?;

    let ts_col = find_col(
        &headers,
        &["timestamp", "open_time", "time", "date", "datetime"],
    )
    .ok_or_else(|| MicrostructError::ParseError {
        line: line_no,
        detail: "missing timestamp column (expected timestamp/open_time/time/date)".to_string(),
    })?;
    let open_col =
        find_col(&headers, &["open", "o"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'open' column".to_string(),
        })?;
    let high_col =
        find_col(&headers, &["high", "h"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'high' column".to_string(),
        })?;
    let low_col =
        find_col(&headers, &["low", "l"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'low' column".to_string(),
        })?;
    let close_col =
        find_col(&headers, &["close", "c"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'close' column".to_string(),
        })?;
    let vol_col = find_col(&headers, &["volume", "vol", "v"]).ok_or_else(|| {
        MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'volume' column".to_string(),
        }
    })?;
    let taker_col = find_col(
        &headers,
        &[
            "taker_buy_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_base",
            "buy_volume",
        ],
    );

    let mut out = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        if !line_buf.contains('"') {
            split_unquoted_ranges(&line_buf, &mut ranges);
            let timestamp = get_range_field(&line_buf, &ranges, ts_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing timestamp column at index {ts_col}"),
                })?
                .to_string();
            let open = parse_f64_range(&line_buf, &ranges, open_col, "open", line_no)?;
            let high = parse_f64_range(&line_buf, &ranges, high_col, "high", line_no)?;
            let low = parse_f64_range(&line_buf, &ranges, low_col, "low", line_no)?;
            let close = parse_f64_range(&line_buf, &ranges, close_col, "close", line_no)?;
            let volume = parse_f64_range(&line_buf, &ranges, vol_col, "volume", line_no)?;
            let taker_buy_volume = match taker_col {
                Some(c) => match get_range_field(&line_buf, &ranges, c) {
                    Some(raw) if !raw.is_empty() => {
                        Some(parse_f64_str(raw, "taker_buy_volume", line_no)?)
                    }
                    _ => None,
                },
                None => None,
            };
            out.push(OhlcvBar {
                timestamp,
                open,
                high,
                low,
                close,
                volume,
                taker_buy_volume,
            });
        } else {
            let fields = parse_csv_line(line_buf.trim_end_matches(&['\r', '\n'][..]), line_no)?;
            let timestamp = fields
                .get(ts_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing timestamp column at index {ts_col}"),
                })?
                .clone();
            let open = parse_f64_slice(&fields, open_col, "open", line_no)?;
            let high = parse_f64_slice(&fields, high_col, "high", line_no)?;
            let low = parse_f64_slice(&fields, low_col, "low", line_no)?;
            let close = parse_f64_slice(&fields, close_col, "close", line_no)?;
            let volume = parse_f64_slice(&fields, vol_col, "volume", line_no)?;
            let taker_buy_volume = match taker_col {
                Some(c) => match fields.get(c) {
                    Some(raw) if !raw.is_empty() => {
                        Some(parse_f64_str(raw, "taker_buy_volume", line_no)?)
                    }
                    _ => None,
                },
                None => None,
            };
            out.push(OhlcvBar {
                timestamp,
                open,
                high,
                low,
                close,
                volume,
                taker_buy_volume,
            });
        }
    }
    Ok(out)
}

/// Reads an OHLCV CSV file into a vector of [`OhlcvBar`] records.
///
/// Expected header columns: `timestamp,open,high,low,close,volume` (plus optional
/// `taker_buy_volume` or `taker_buy_base_asset_volume`).
pub fn read_ohlcv_csv(path: &Path) -> Result<Vec<OhlcvBar>> {
    let file = File::open(path)?;
    read_ohlcv_csv_reader(BufReader::with_capacity(1 << 17, file))
}

/// Reads a multi-asset daily panel CSV from any buffered reader.
pub fn read_daily_panel_csv_reader<R: BufRead>(mut reader: R) -> Result<Vec<DailyOhlcvRow>> {
    let mut line_buf = String::with_capacity(256);
    let mut line_no =
        read_first_nonempty_line(&mut reader, &mut line_buf, "empty daily panel CSV input")?;
    let headers = parse_csv_line(
        line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]),
        line_no,
    )?;

    let asset_col = find_col(
        &headers,
        &[
            "asset",
            "symbol",
            "ticker",
            "permno",
            "id",
            "security",
            "index_name",
        ],
    )
    .ok_or_else(|| MicrostructError::ParseError {
        line: line_no,
        detail: "missing asset column (expected asset/symbol/ticker)".to_string(),
    })?;
    let date_col = find_col(&headers, &["date", "timestamp", "time", "day"]).ok_or_else(|| {
        MicrostructError::ParseError {
            line: line_no,
            detail: "missing date column".to_string(),
        }
    })?;
    let open_col =
        find_col(&headers, &["open", "o"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'open' column".to_string(),
        })?;
    let high_col =
        find_col(&headers, &["high", "h"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'high' column".to_string(),
        })?;
    let low_col =
        find_col(&headers, &["low", "l"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'low' column".to_string(),
        })?;
    let close_col =
        find_col(&headers, &["close", "c"]).ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'close' column".to_string(),
        })?;
    let vol_col = find_col(&headers, &["volume", "vol", "v"]).ok_or_else(|| {
        MicrostructError::ParseError {
            line: line_no,
            detail: "missing 'volume' column".to_string(),
        }
    })?;

    let mut out = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        if !line_buf.contains('"') {
            split_unquoted_ranges(&line_buf, &mut ranges);
            let asset = get_range_field(&line_buf, &ranges, asset_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing asset column at index {asset_col}"),
                })?
                .to_string();
            let date = get_range_field(&line_buf, &ranges, date_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing date column at index {date_col}"),
                })?
                .to_string();
            out.push(DailyOhlcvRow {
                asset,
                date,
                open: parse_f64_range(&line_buf, &ranges, open_col, "open", line_no)?,
                high: parse_f64_range(&line_buf, &ranges, high_col, "high", line_no)?,
                low: parse_f64_range(&line_buf, &ranges, low_col, "low", line_no)?,
                close: parse_f64_range(&line_buf, &ranges, close_col, "close", line_no)?,
                volume: parse_f64_range(&line_buf, &ranges, vol_col, "volume", line_no)?,
            });
        } else {
            let fields = parse_csv_line(line_buf.trim_end_matches(&['\r', '\n'][..]), line_no)?;
            let asset = fields
                .get(asset_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing asset column at index {asset_col}"),
                })?
                .clone();
            let date = fields
                .get(date_col)
                .ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing date column at index {date_col}"),
                })?
                .clone();
            out.push(DailyOhlcvRow {
                asset,
                date,
                open: parse_f64_slice(&fields, open_col, "open", line_no)?,
                high: parse_f64_slice(&fields, high_col, "high", line_no)?,
                low: parse_f64_slice(&fields, low_col, "low", line_no)?,
                close: parse_f64_slice(&fields, close_col, "close", line_no)?,
                volume: parse_f64_slice(&fields, vol_col, "volume", line_no)?,
            });
        }
    }
    Ok(out)
}

/// Reads a multi-asset daily panel CSV (`asset,date,open,high,low,close,volume`).
pub fn read_daily_panel_csv(path: &Path) -> Result<Vec<DailyOhlcvRow>> {
    let file = File::open(path)?;
    read_daily_panel_csv_reader(BufReader::with_capacity(1 << 17, file))
}

/// Reads a daily buy/sell trade-count CSV from any buffered reader.
pub fn read_buy_sell_csv_reader<R: BufRead>(mut reader: R) -> Result<Vec<BuySellDay>> {
    let mut line_buf = String::with_capacity(128);
    let mut line_no =
        read_first_nonempty_line(&mut reader, &mut line_buf, "empty buy/sell CSV input")?;
    let headers = parse_csv_line(
        line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]),
        line_no,
    )?;

    let buys_col =
        find_col(&headers, &["buys", "b", "buy", "buy_count", "n_buys"]).ok_or_else(|| {
            MicrostructError::ParseError {
                line: line_no,
                detail: "missing buys column (expected buys/b/buy/buy_count)".to_string(),
            }
        })?;
    let sells_col = find_col(&headers, &["sells", "s", "sell", "sell_count", "n_sells"])
        .ok_or_else(|| MicrostructError::ParseError {
            line: line_no,
            detail: "missing sells column (expected sells/s/sell/sell_count)".to_string(),
        })?;

    let mut out = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        if !line_buf.contains('"') {
            split_unquoted_ranges(&line_buf, &mut ranges);
            let buys = parse_f64_range(&line_buf, &ranges, buys_col, "buys", line_no)?;
            let sells = parse_f64_range(&line_buf, &ranges, sells_col, "sells", line_no)?;
            out.push(BuySellDay { buys, sells });
        } else {
            let fields = parse_csv_line(line_buf.trim_end_matches(&['\r', '\n'][..]), line_no)?;
            let buys = parse_f64_slice(&fields, buys_col, "buys", line_no)?;
            let sells = parse_f64_slice(&fields, sells_col, "sells", line_no)?;
            out.push(BuySellDay { buys, sells });
        }
    }
    Ok(out)
}

/// Reads a daily buy/sell trade-count CSV (`buys,sells` or `date,buys,sells`).
pub fn read_buy_sell_csv(path: &Path) -> Result<Vec<BuySellDay>> {
    let file = File::open(path)?;
    read_buy_sell_csv_reader(BufReader::with_capacity(1 << 16, file))
}

/// Reads a synchronous multi-venue price CSV from any buffered reader.
pub fn read_multi_venue_csv_reader<R: BufRead>(mut reader: R) -> Result<MultiVenuePrices> {
    let mut line_buf = String::with_capacity(256);
    let mut line_no =
        read_first_nonempty_line(&mut reader, &mut line_buf, "empty multi-venue CSV input")?;
    let headers = parse_csv_line(
        line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]),
        line_no,
    )?;

    if headers.len() < 3 {
        return Err(MicrostructError::ParseError {
            line: line_no,
            detail: format!(
                "expected at least 3 columns (timestamp + >= 2 venues), got {}",
                headers.len()
            ),
        });
    }
    let venue_names: Vec<String> = headers[1..]
        .iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();
    let n_venues = venue_names.len();

    let mut timestamps = Vec::new();
    let mut data = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }
        if !line_buf.contains('"') {
            split_unquoted_ranges(&line_buf, &mut ranges);
            if ranges.len() < n_venues + 1 {
                return Err(MicrostructError::ParseError {
                    line: line_no,
                    detail: format!(
                        "expected at least {} columns, got {}",
                        n_venues + 1,
                        ranges.len()
                    ),
                });
            }
            timestamps.push(
                get_range_field(&line_buf, &ranges, 0)
                    .unwrap_or("")
                    .to_string(),
            );
            for (v_idx, name) in venue_names.iter().enumerate() {
                let val = parse_f64_range(&line_buf, &ranges, v_idx + 1, name, line_no)?;
                data.push(val);
            }
        } else {
            let fields = parse_csv_line(line_buf.trim_end_matches(&['\r', '\n'][..]), line_no)?;
            if fields.len() < n_venues + 1 {
                return Err(MicrostructError::ParseError {
                    line: line_no,
                    detail: format!(
                        "expected at least {} columns, got {}",
                        n_venues + 1,
                        fields.len()
                    ),
                });
            }
            timestamps.push(fields[0].clone());
            for (v_idx, name) in venue_names.iter().enumerate() {
                let val = parse_f64_slice(&fields, v_idx + 1, name, line_no)?;
                data.push(val);
            }
        }
    }

    if timestamps.is_empty() {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "io::read_multi_venue_csv_reader",
        });
    }
    let prices = Matrix::from_row_major(timestamps.len(), n_venues, data)?;
    Ok(MultiVenuePrices {
        venue_names,
        timestamps,
        prices,
    })
}

/// Reads a synchronous multi-venue price CSV (`timestamp,venue_1,venue_2,...`).
pub fn read_multi_venue_csv(path: &Path) -> Result<MultiVenuePrices> {
    let file = File::open(path)?;
    read_multi_venue_csv_reader(BufReader::with_capacity(1 << 16, file))
}

/// Contiguous slice range `[start..end]` for a single asset inside a flat buy/sell panel buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetSliceRange {
    /// Asset identifier or ticker symbol.
    pub asset: String,
    /// Inclusive start index in `panel_buy_sell_flat`.
    pub start: usize,
    /// Exclusive end index in `panel_buy_sell_flat`.
    pub end: usize,
}

/// Flexible single-pass loaded microstructure dataset auto-detecting all available columns
/// (single-asset or panel OHLCV, PIN buy/sell trade counts, and/or multi-venue price series).
#[derive(Debug, Clone)]
pub struct FlexibleDataset {
    /// Cleaned header names from the input CSV.
    pub headers: Vec<String>,
    /// Total non-empty data rows read.
    pub n_rows: usize,
    /// Distinct asset labels in order of appearance (empty if no asset column).
    pub assets: Vec<String>,
    /// True if a `volume` column was present in the CSV.
    pub has_volume: bool,
    /// True if a `taker_buy_volume` column was present and populated.
    pub has_taker_buy_volume: bool,
    /// Single-asset OHLCV bars (populated when OHLC columns exist and `assets.len() <= 1`).
    pub single_ohlcv: Vec<OhlcvBar>,
    /// Multi-asset daily OHLCV panel rows (populated when OHLC columns exist and `assets.len() >= 2`).
    pub panel_ohlcv: Vec<DailyOhlcvRow>,
    /// Single-asset PIN buy/sell counts (populated when `buys` and `sells` exist and `assets.len() <= 1`).
    pub single_buy_sell: Vec<BuySellDay>,
    /// Flat contiguous buy/sell observations grouped by asset when `assets.len() >= 2`.
    pub panel_buy_sell_flat: Vec<BuySellDay>,
    /// Per-asset `[start..end]` slices into `panel_buy_sell_flat`.
    pub panel_buy_sell_ranges: Vec<AssetSliceRange>,
    /// Synchronous multi-venue prices (populated when `>= 2` venue columns exist).
    pub multi_venue: Option<MultiVenuePrices>,
    /// Fallback single price/close series when only a `close`/`price`/`value` column exists.
    pub single_close: Vec<f64>,
}

/// Zero-copy-friendly flat Structure-of-Arrays OHLCV storage (no per-row heap `String`s).
#[derive(Debug, Clone, Default)]
pub struct OhlcvSoa {
    /// Opening prices.
    pub opens: Vec<f64>,
    /// High prices.
    pub highs: Vec<f64>,
    /// Low prices.
    pub lows: Vec<f64>,
    /// Closing prices.
    pub closes: Vec<f64>,
    /// Volumes (0.0 when absent).
    pub volumes: Vec<f64>,
    /// Optional exact buyer-initiated volume (populated only when present on every row).
    pub taker_buy: Option<Vec<f64>>,
    /// True if any row had positive volume.
    pub has_positive_volume: bool,
}

/// Flat Structure-of-Arrays dataset returned by [`read_flexible_csv_soa`], eliminating
/// per-row heap `String` allocations and enabling parallel byte-chunk CSV parsing.
#[derive(Debug, Clone)]
pub struct FlexibleSoaDataset {
    /// Total non-empty data rows read.
    pub n_rows: usize,
    /// Distinct asset labels in order of appearance (empty if no asset column).
    pub assets: Vec<String>,
    /// True if a `volume` column was present.
    pub has_volume: bool,
    /// True if a `taker_buy_volume` column was present and populated.
    pub has_taker_buy_volume: bool,
    /// Single-asset OHLCV SoA arrays (populated when OHLC exists and `assets.len() <= 1`).
    pub single_ohlcv: OhlcvSoa,
    /// Multi-asset panel OHLCV SoA arrays grouped contiguously by asset.
    pub panel_ohlcv: OhlcvSoa,
    /// Per-asset `[start..end]` slice ranges into `panel_ohlcv`.
    pub panel_ohlcv_ranges: Vec<AssetSliceRange>,
    /// Single-asset PIN buy/sell counts.
    pub single_buy_sell: Vec<BuySellDay>,
    /// Flat contiguous buy/sell observations grouped by asset.
    pub panel_buy_sell_flat: Vec<BuySellDay>,
    /// Per-asset `[start..end]` slices into `panel_buy_sell_flat`.
    pub panel_buy_sell_ranges: Vec<AssetSliceRange>,
    /// Synchronous multi-venue prices (when `>= 2` venue columns exist).
    pub multi_venue: Option<MultiVenuePrices>,
    /// Fallback single price/close series.
    pub single_close: Vec<f64>,
}

#[inline]
fn is_missing_bytes(raw: &[u8]) -> bool {
    raw.is_empty()
        || raw == b"."
        || raw.eq_ignore_ascii_case(b"na")
        || raw.eq_ignore_ascii_case(b"nan")
}

#[inline]
fn split_unquoted_byte_ranges(line: &[u8], out: &mut Vec<(usize, usize)>) -> bool {
    out.clear();
    let mut len = line.len();
    while len > 0 && (line[len - 1] == b'\n' || line[len - 1] == b'\r') {
        len -= 1;
    }
    let mut seg_start = 0usize;
    let mut idx = 0usize;
    while idx <= len {
        if idx == len {
            let mut s = seg_start;
            let mut e = idx;
            while s < e && line[s].is_ascii_whitespace() {
                s += 1;
            }
            while e > s && line[e - 1].is_ascii_whitespace() {
                e -= 1;
            }
            out.push((s, e));
            break;
        }
        let b = line[idx];
        if b == b'"' {
            return false;
        }
        if b == b',' {
            let mut s = seg_start;
            let mut e = idx;
            while s < e && line[s].is_ascii_whitespace() {
                s += 1;
            }
            while e > s && line[e - 1].is_ascii_whitespace() {
                e -= 1;
            }
            out.push((s, e));
            seg_start = idx + 1;
        }
        idx += 1;
    }
    true
}

#[inline]
fn parse_f64_bytes(raw: &[u8], name: &str, line_no: usize) -> Result<f64> {
    let s = std::str::from_utf8(raw).map_err(|_| MicrostructError::ParseError {
        line: line_no,
        detail: format!("invalid UTF-8 in column '{name}'"),
    })?;
    parse_f64_str(s, name, line_no)
}

#[derive(Default)]
struct SoaChunk<'a> {
    n_rows: usize,
    asset_bytes: Vec<Cow<'a, [u8]>>,
    ohlcv_asset_idx: Vec<usize>,
    opens: Vec<f64>,
    highs: Vec<f64>,
    lows: Vec<f64>,
    closes: Vec<f64>,
    volumes: Vec<f64>,
    taker_buys: Vec<f64>,
    any_taker_buy: bool,
    missing_taker_buy: bool,
    has_pos_volume: bool,
    bs_asset_idx: Vec<usize>,
    buy_sell: Vec<BuySellDay>,
    mv_data: Vec<f64>,
    mv_row_count: usize,
    mv_first_asset: Option<Cow<'a, [u8]>>,
    single_close: Vec<f64>,
}

/// Auto-detects and loads any supported microstructure CSV directly into flat SoA arrays
/// using `std::fs::read` and parallel byte-chunk parsing via `std::thread::scope`.
pub fn read_flexible_csv_soa(path: &Path, num_threads: usize) -> Result<FlexibleSoaDataset> {
    let raw_bytes = fs::read(path)?;
    let bytes = raw_bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .unwrap_or(&raw_bytes);

    // Locate first non-empty header line.
    let mut pos = 0usize;
    let mut header_end = 0usize;
    let mut header_line_no = 0usize;
    let mut found_header = false;
    while pos < bytes.len() {
        let rel_nl = bytes[pos..].iter().position(|&b| b == b'\n');
        let end = match rel_nl {
            Some(off) => pos + off + 1,
            None => bytes.len(),
        };
        header_line_no += 1;
        let line = &bytes[pos..end];
        if line.iter().any(|b| !b.is_ascii_whitespace()) {
            header_end = end;
            found_header = true;
            break;
        }
        pos = end;
    }
    if !found_header {
        return Err(MicrostructError::ParseError {
            line: 0,
            detail: "empty CSV input".to_string(),
        });
    }

    let header_str =
        std::str::from_utf8(&bytes[pos..header_end]).map_err(|_| MicrostructError::ParseError {
            line: header_line_no,
            detail: "non-UTF-8 CSV header".to_string(),
        })?;
    let raw_headers = parse_csv_line(
        header_str.trim_end_matches(&['\r', '\n'][..]),
        header_line_no,
    )?;
    let headers: Vec<String> = raw_headers
        .iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();

    let asset_col = find_col(
        &headers,
        &[
            "asset",
            "symbol",
            "ticker",
            "permno",
            "id",
            "security",
            "index_name",
            "firm",
        ],
    );
    let open_col = find_col(&headers, &["open", "o"]);
    let high_col = find_col(&headers, &["high", "h"]);
    let low_col = find_col(&headers, &["low", "l"]);
    let close_col = find_col(
        &headers,
        &[
            "close",
            "c",
            "price",
            "adj_close",
            "value",
            "sp500_price_nominal",
        ],
    );
    let vol_col = find_col(&headers, &["volume", "vol", "v"]);
    let taker_col = find_col(
        &headers,
        &[
            "taker_buy_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_base",
            "buy_volume",
        ],
    );
    let buys_col = find_col(&headers, &["buys", "b", "buy", "buy_count", "n_buys"]);
    let sells_col = find_col(&headers, &["sells", "s", "sell", "sell_count", "n_sells"]);

    let has_ohlc = high_col.is_some() && low_col.is_some() && close_col.is_some();
    let has_bs = buys_col.is_some() && sells_col.is_some();

    let mut explicit_venue_cols: Vec<(usize, String)> = Vec::new();
    for (idx, h) in headers.iter().enumerate() {
        let low = h.to_ascii_lowercase();
        if low.starts_with("venue")
            || low.starts_with("mkt_")
            || low.starts_with("market_")
            || low.starts_with("log_price_")
        {
            explicit_venue_cols.push((idx, h.clone()));
        }
    }
    let venue_cols: Vec<(usize, String)> = if explicit_venue_cols.len() >= 2 {
        explicit_venue_cols
    } else if !has_ohlc && !has_bs && asset_col.is_none() && headers.len() >= 3 {
        headers[1..]
            .iter()
            .enumerate()
            .map(|(i, h)| (i + 1, h.clone()))
            .collect()
    } else {
        Vec::new()
    };

    if !has_ohlc && !has_bs && venue_cols.len() < 2 && close_col.is_none() {
        return Err(MicrostructError::ParseError {
            line: 1,
            detail: format!(
                "unrecognized CSV schema: headers {:?} lack OHLC, buys/sells, close/price, or >=2 venue columns",
                headers
            ),
        });
    }

    let body = &bytes[header_end..];
    let resolved = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .max(1);

    let n_chunks =
        if resolved == 1 || body.len() < 262_144 || (asset_col.is_some() && !has_ohlc && !has_bs) {
            1
        } else {
            resolved.min((body.len() / 131_072).max(1)).max(1)
        };

    let mut chunk_bounds = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    let target = body.len().div_ceil(n_chunks);
    for c in 0..n_chunks {
        if start >= body.len() {
            break;
        }
        let end = if c + 1 == n_chunks || start + target >= body.len() {
            body.len()
        } else {
            let approx = start + target;
            match body[approx..].iter().position(|&b| b == b'\n') {
                Some(off) => approx + off + 1,
                None => body.len(),
            }
        };
        chunk_bounds.push((start, end));
        start = end;
    }

    let venue_ref = &venue_cols;
    let parse_chunk = |(c_start, c_end): (usize, usize)| -> Result<SoaChunk<'_>> {
        let slice = &body[c_start..c_end];
        let est_rows = slice.len() / 80 + 16;
        let mut ch = SoaChunk::default();
        if has_ohlc {
            ch.opens.reserve(est_rows);
            ch.highs.reserve(est_rows);
            ch.lows.reserve(est_rows);
            ch.closes.reserve(est_rows);
            ch.volumes.reserve(est_rows);
            if taker_col.is_some() {
                ch.taker_buys.reserve(est_rows);
            }
            if asset_col.is_some() {
                ch.ohlcv_asset_idx.reserve(est_rows);
            }
        }
        if has_bs {
            ch.buy_sell.reserve(est_rows);
            if asset_col.is_some() {
                ch.bs_asset_idx.reserve(est_rows);
            }
        }

        let mut asset_map: HashMap<Cow<'_, [u8]>, usize> = HashMap::new();
        let mut last_sym_idx: Option<usize> = None;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);
        let mut row_vals: Vec<f64> = Vec::with_capacity(venue_ref.len());
        let mut line_no = header_line_no;
        let mut p = 0usize;

        while p < slice.len() {
            let rel_nl = slice[p..].iter().position(|&b| b == b'\n');
            let e = match rel_nl {
                Some(off) => p + off + 1,
                None => slice.len(),
            };
            let line = &slice[p..e];
            p = e;
            line_no += 1;

            let quoted_opt: Option<Vec<String>> = if split_unquoted_byte_ranges(line, &mut ranges) {
                if ranges.len() == 1 && ranges[0].0 == ranges[0].1 {
                    continue;
                }
                None
            } else {
                if !line.iter().any(|b| !b.is_ascii_whitespace()) {
                    continue;
                }
                let s = std::str::from_utf8(line).map_err(|_| MicrostructError::ParseError {
                    line: line_no,
                    detail: "non-UTF-8 CSV row".to_string(),
                })?;
                Some(parse_csv_line(
                    s.trim_end_matches(&['\r', '\n'][..]),
                    line_no,
                )?)
            };

            let get_bytes = |col: usize| -> Option<&[u8]> {
                match &quoted_opt {
                    None => ranges.get(col).map(|&(s, e)| &line[s..e]),
                    Some(qf) => qf.get(col).map(|s| s.as_bytes()),
                }
            };

            let curr_asset_idx = if let Some(ac) = asset_col {
                let sym = get_bytes(ac).ok_or_else(|| MicrostructError::ParseError {
                    line: line_no,
                    detail: format!("missing asset column at index {ac}"),
                })?;
                let make_cow = || -> Cow<'_, [u8]> {
                    match &quoted_opt {
                        None => match ranges.get(ac) {
                            Some(&(s, e)) => Cow::Borrowed(&line[s..e]),
                            None => Cow::Owned(sym.to_vec()),
                        },
                        Some(_) => Cow::Owned(sym.to_vec()),
                    }
                };
                if let Some(prev_idx) = last_sym_idx {
                    if ch.asset_bytes[prev_idx].as_ref() == sym {
                        Some(prev_idx)
                    } else if let Some(&existing) = asset_map.get(sym) {
                        last_sym_idx = Some(existing);
                        Some(existing)
                    } else {
                        let new_idx = ch.asset_bytes.len();
                        let cow = make_cow();
                        ch.asset_bytes.push(cow.clone());
                        asset_map.insert(cow, new_idx);
                        last_sym_idx = Some(new_idx);
                        Some(new_idx)
                    }
                } else {
                    let new_idx = ch.asset_bytes.len();
                    let cow = make_cow();
                    ch.asset_bytes.push(cow.clone());
                    asset_map.insert(cow, new_idx);
                    last_sym_idx = Some(new_idx);
                    Some(new_idx)
                }
            } else {
                None
            };

            if has_ohlc {
                let hc = high_col.unwrap_or(0);
                let lc = low_col.unwrap_or(0);
                let cc = close_col.unwrap_or(0);
                let h_raw = get_bytes(hc).unwrap_or(b"");
                let l_raw = get_bytes(lc).unwrap_or(b"");
                let c_raw = get_bytes(cc).unwrap_or(b"");
                if !is_missing_bytes(h_raw) && !is_missing_bytes(l_raw) && !is_missing_bytes(c_raw)
                {
                    let high = parse_f64_bytes(h_raw, "high", line_no)?;
                    let low = parse_f64_bytes(l_raw, "low", line_no)?;
                    let close = parse_f64_bytes(c_raw, "close", line_no)?;
                    let open = match open_col.and_then(get_bytes) {
                        Some(raw) if !is_missing_bytes(raw) => {
                            parse_f64_bytes(raw, "open", line_no)?
                        }
                        _ => close,
                    };
                    let volume = match vol_col.and_then(get_bytes) {
                        Some(raw) if !is_missing_bytes(raw) => {
                            let v = parse_f64_bytes(raw, "volume", line_no)?;
                            if v > 0.0 {
                                ch.has_pos_volume = true;
                            }
                            v
                        }
                        _ => 0.0,
                    };
                    if let Some(tc) = taker_col {
                        match get_bytes(tc) {
                            Some(raw) if !is_missing_bytes(raw) => {
                                ch.any_taker_buy = true;
                                ch.taker_buys.push(parse_f64_bytes(
                                    raw,
                                    "taker_buy_volume",
                                    line_no,
                                )?);
                            }
                            _ => {
                                ch.missing_taker_buy = true;
                                ch.taker_buys.push(f64::NAN);
                            }
                        }
                    }
                    ch.opens.push(open);
                    ch.highs.push(high);
                    ch.lows.push(low);
                    ch.closes.push(close);
                    ch.volumes.push(volume);
                    if let Some(a_idx) = curr_asset_idx {
                        ch.ohlcv_asset_idx.push(a_idx);
                    }
                }
            } else if let Some(cc) = close_col {
                if venue_ref.len() < 2 {
                    if let Some(raw) = get_bytes(cc) {
                        if !raw.is_empty() {
                            ch.single_close
                                .push(parse_f64_bytes(raw, "close", line_no)?);
                        }
                    }
                }
            }

            if has_bs {
                let bc = buys_col.unwrap_or(0);
                let sc = sells_col.unwrap_or(0);
                if let (Some(rb), Some(rs)) = (get_bytes(bc), get_bytes(sc)) {
                    if !rb.is_empty() && !rs.is_empty() {
                        ch.buy_sell.push(BuySellDay {
                            buys: parse_f64_bytes(rb, "buys", line_no)?,
                            sells: parse_f64_bytes(rs, "sells", line_no)?,
                        });
                        if let Some(a_idx) = curr_asset_idx {
                            ch.bs_asset_idx.push(a_idx);
                        }
                    }
                }
            }

            if venue_ref.len() >= 2 {
                let first_ok = match (asset_col, curr_asset_idx) {
                    (None, _) => true,
                    (Some(_), Some(idx)) => {
                        let sym = ch.asset_bytes[idx].as_ref();
                        if let Some(ref first) = ch.mv_first_asset {
                            first.as_ref() == sym
                        } else {
                            ch.mv_first_asset = Some(ch.asset_bytes[idx].clone());
                            true
                        }
                    }
                    _ => false,
                };
                if first_ok {
                    row_vals.clear();
                    let mut all_present = true;
                    for (col_idx, vname) in venue_ref {
                        match get_bytes(*col_idx) {
                            Some(raw) if !raw.is_empty() => {
                                row_vals.push(parse_f64_bytes(raw, vname, line_no)?);
                            }
                            _ => {
                                all_present = false;
                                break;
                            }
                        }
                    }
                    if all_present {
                        ch.mv_data.extend_from_slice(&row_vals);
                        ch.mv_row_count += 1;
                    }
                }
            }

            ch.n_rows += 1;
        }
        Ok(ch)
    };

    let chunks: Vec<SoaChunk<'_>> = if chunk_bounds.len() <= 1 {
        let mut v = Vec::with_capacity(1);
        if let Some(&b) = chunk_bounds.first() {
            v.push(parse_chunk(b)?);
        }
        v
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_bounds.len());
            for &b in &chunk_bounds {
                handles.push(scope.spawn(move || parse_chunk(b)));
            }
            let mut out = Vec::with_capacity(chunk_bounds.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res?),
                    Err(_) => {
                        return Err(MicrostructError::NumericalInstability {
                            context: "io::read_flexible_csv_soa",
                            detail: "worker thread terminated unexpectedly".to_string(),
                        });
                    }
                }
            }
            Ok(out)
        })?
    };

    // Merge global asset dictionary preserving first-seen order across chunks.
    let mut n_rows = 0usize;
    let mut asset_order: Vec<String> = Vec::new();
    let mut global_asset_map: HashMap<&[u8], usize> = HashMap::new();
    let mut chunk_asset_remap: Vec<Vec<usize>> = Vec::with_capacity(chunks.len());
    let mut any_taker_buy = false;
    let mut missing_taker_buy = false;
    let mut has_pos_volume = false;
    let mut total_ohlcv = 0usize;
    let mut total_bs = 0usize;
    let mut total_close = 0usize;

    for ch in &chunks {
        n_rows += ch.n_rows;
        any_taker_buy |= ch.any_taker_buy;
        missing_taker_buy |= ch.missing_taker_buy;
        has_pos_volume |= ch.has_pos_volume;
        total_ohlcv += ch.closes.len();
        total_bs += ch.buy_sell.len();
        total_close += ch.single_close.len();

        let mut remap = Vec::with_capacity(ch.asset_bytes.len());
        for sym_cow in &ch.asset_bytes {
            let sym_bytes = sym_cow.as_ref();
            let g_idx = if let Some(&existing) = global_asset_map.get(sym_bytes) {
                existing
            } else {
                let s =
                    std::str::from_utf8(sym_bytes).map_err(|_| MicrostructError::ParseError {
                        line: 0,
                        detail: "non-UTF-8 asset symbol".to_string(),
                    })?;
                let idx = asset_order.len();
                asset_order.push(s.to_string());
                global_asset_map.insert(sym_bytes, idx);
                idx
            };
            remap.push(g_idx);
        }
        chunk_asset_remap.push(remap);
    }

    if n_rows == 0 {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "io::read_flexible_csv_soa",
        });
    }

    let n_assets = asset_order.len();
    let mut single_ohlcv = OhlcvSoa::default();
    let mut panel_ohlcv = OhlcvSoa::default();
    let mut panel_ohlcv_ranges = Vec::new();

    if has_ohlc && total_ohlcv > 0 {
        if n_assets <= 1 {
            single_ohlcv.opens.reserve(total_ohlcv);
            single_ohlcv.highs.reserve(total_ohlcv);
            single_ohlcv.lows.reserve(total_ohlcv);
            single_ohlcv.closes.reserve(total_ohlcv);
            single_ohlcv.volumes.reserve(total_ohlcv);
            single_ohlcv.has_positive_volume = has_pos_volume;
            let keep_taker = any_taker_buy && !missing_taker_buy;
            if keep_taker {
                let mut tb = Vec::with_capacity(total_ohlcv);
                for ch in &chunks {
                    tb.extend_from_slice(&ch.taker_buys);
                }
                single_ohlcv.taker_buy = Some(tb);
            }
            for ch in &chunks {
                single_ohlcv.opens.extend_from_slice(&ch.opens);
                single_ohlcv.highs.extend_from_slice(&ch.highs);
                single_ohlcv.lows.extend_from_slice(&ch.lows);
                single_ohlcv.closes.extend_from_slice(&ch.closes);
                single_ohlcv.volumes.extend_from_slice(&ch.volumes);
            }
        } else {
            let mut counts = vec![0usize; n_assets];
            for (ch, remap) in chunks.iter().zip(chunk_asset_remap.iter()) {
                for &la in &ch.ohlcv_asset_idx {
                    counts[remap[la]] += 1;
                }
            }
            let mut offsets = vec![0usize; n_assets + 1];
            for i in 0..n_assets {
                offsets[i + 1] = offsets[i] + counts[i];
            }
            // Fast linear concatenation path when chunks are already grouped by global asset order.
            let mut is_sorted_grouped = true;
            let mut prev_ga = 0usize;
            for (ch, remap) in chunks.iter().zip(chunk_asset_remap.iter()) {
                for &la in &ch.ohlcv_asset_idx {
                    let ga = remap[la];
                    if ga < prev_ga {
                        is_sorted_grouped = false;
                        break;
                    }
                    prev_ga = ga;
                }
                if !is_sorted_grouped {
                    break;
                }
            }
            panel_ohlcv.has_positive_volume = has_pos_volume;
            if is_sorted_grouped {
                panel_ohlcv.opens.reserve(total_ohlcv);
                panel_ohlcv.highs.reserve(total_ohlcv);
                panel_ohlcv.lows.reserve(total_ohlcv);
                panel_ohlcv.closes.reserve(total_ohlcv);
                panel_ohlcv.volumes.reserve(total_ohlcv);
                for ch in &chunks {
                    panel_ohlcv.opens.extend_from_slice(&ch.opens);
                    panel_ohlcv.highs.extend_from_slice(&ch.highs);
                    panel_ohlcv.lows.extend_from_slice(&ch.lows);
                    panel_ohlcv.closes.extend_from_slice(&ch.closes);
                    panel_ohlcv.volumes.extend_from_slice(&ch.volumes);
                }
            } else {
                panel_ohlcv.opens = vec![0.0; total_ohlcv];
                panel_ohlcv.highs = vec![0.0; total_ohlcv];
                panel_ohlcv.lows = vec![0.0; total_ohlcv];
                panel_ohlcv.closes = vec![0.0; total_ohlcv];
                panel_ohlcv.volumes = vec![0.0; total_ohlcv];
                let mut cursors = offsets[..n_assets].to_vec();
                for (ch, remap) in chunks.iter().zip(chunk_asset_remap.iter()) {
                    for i in 0..ch.closes.len() {
                        let ga = remap[ch.ohlcv_asset_idx[i]];
                        let p_idx = cursors[ga];
                        panel_ohlcv.opens[p_idx] = ch.opens[i];
                        panel_ohlcv.highs[p_idx] = ch.highs[i];
                        panel_ohlcv.lows[p_idx] = ch.lows[i];
                        panel_ohlcv.closes[p_idx] = ch.closes[i];
                        panel_ohlcv.volumes[p_idx] = ch.volumes[i];
                        cursors[ga] = p_idx + 1;
                    }
                }
            }
            for (i, sym) in asset_order.iter().enumerate() {
                if offsets[i + 1] > offsets[i] {
                    panel_ohlcv_ranges.push(AssetSliceRange {
                        asset: sym.clone(),
                        start: offsets[i],
                        end: offsets[i + 1],
                    });
                }
            }
        }
    }

    let mut single_buy_sell = Vec::new();
    let mut panel_buy_sell_flat = Vec::new();
    let mut panel_buy_sell_ranges = Vec::new();
    if has_bs && total_bs > 0 {
        if n_assets <= 1 {
            single_buy_sell.reserve(total_bs);
            for ch in &chunks {
                single_buy_sell.extend_from_slice(&ch.buy_sell);
            }
        } else {
            let mut counts = vec![0usize; n_assets];
            for (ch, remap) in chunks.iter().zip(chunk_asset_remap.iter()) {
                for &la in &ch.bs_asset_idx {
                    counts[remap[la]] += 1;
                }
            }
            let mut offsets = vec![0usize; n_assets + 1];
            for i in 0..n_assets {
                offsets[i + 1] = offsets[i] + counts[i];
            }
            panel_buy_sell_flat = vec![
                BuySellDay {
                    buys: 0.0,
                    sells: 0.0
                };
                total_bs
            ];
            let mut cursors = offsets[..n_assets].to_vec();
            for (ch, remap) in chunks.iter().zip(chunk_asset_remap.iter()) {
                for i in 0..ch.buy_sell.len() {
                    let ga = remap[ch.bs_asset_idx[i]];
                    let p_idx = cursors[ga];
                    panel_buy_sell_flat[p_idx] = ch.buy_sell[i];
                    cursors[ga] = p_idx + 1;
                }
            }
            for (i, sym) in asset_order.iter().enumerate() {
                if offsets[i + 1] > offsets[i] {
                    panel_buy_sell_ranges.push(AssetSliceRange {
                        asset: sym.clone(),
                        start: offsets[i],
                        end: offsets[i + 1],
                    });
                }
            }
        }
    }

    let multi_venue = if venue_cols.len() >= 2 {
        let mut mv_rows = 0usize;
        let mut mv_data = Vec::new();
        for ch in &chunks {
            if asset_col.is_some() {
                if let Some(ref sym0) = ch.mv_first_asset {
                    if global_asset_map.get(sym0.as_ref()) != Some(&0) {
                        continue;
                    }
                }
            }
            mv_rows += ch.mv_row_count;
            mv_data.extend_from_slice(&ch.mv_data);
        }
        if mv_rows > 0 {
            let vnames: Vec<String> = venue_cols.into_iter().map(|(_, n)| n).collect();
            let prices = Matrix::from_row_major(mv_rows, vnames.len(), mv_data)?;
            Some(MultiVenuePrices {
                venue_names: vnames,
                timestamps: Vec::new(),
                prices,
            })
        } else {
            None
        }
    } else {
        None
    };

    let mut single_close = Vec::with_capacity(total_close);
    for ch in &chunks {
        single_close.extend_from_slice(&ch.single_close);
    }

    Ok(FlexibleSoaDataset {
        n_rows,
        assets: asset_order,
        has_volume: vol_col.is_some(),
        has_taker_buy_volume: any_taker_buy,
        single_ohlcv,
        panel_ohlcv,
        panel_ohlcv_ranges,
        single_buy_sell,
        panel_buy_sell_flat,
        panel_buy_sell_ranges,
        multi_venue,
        single_close,
    })
}

/// Auto-detects and loads any supported microstructure CSV schema in one streaming pass.
pub fn read_flexible_csv(path: &Path) -> Result<FlexibleDataset> {
    let file = File::open(path)?;
    read_flexible_csv_reader(BufReader::with_capacity(1 << 17, file))
}

/// Auto-detects and loads any supported microstructure CSV schema from a buffered reader.
pub fn read_flexible_csv_reader<R: BufRead>(mut reader: R) -> Result<FlexibleDataset> {
    let mut line_buf = String::with_capacity(256);
    let mut line_no = read_first_nonempty_line(&mut reader, &mut line_buf, "empty CSV input")?;
    let raw_headers = parse_csv_line(
        line_buf
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..]),
        line_no,
    )?;
    let headers: Vec<String> = raw_headers
        .iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();

    let asset_col = find_col(
        &headers,
        &[
            "asset",
            "symbol",
            "ticker",
            "permno",
            "id",
            "security",
            "index_name",
            "firm",
        ],
    );
    let ts_col = find_col(
        &headers,
        &[
            "timestamp",
            "open_time",
            "time",
            "date",
            "datetime",
            "day",
            "obs_date",
            "period",
        ],
    );
    let open_col = find_col(&headers, &["open", "o"]);
    let high_col = find_col(&headers, &["high", "h"]);
    let low_col = find_col(&headers, &["low", "l"]);
    let close_col = find_col(
        &headers,
        &[
            "close",
            "c",
            "price",
            "adj_close",
            "value",
            "sp500_price_nominal",
        ],
    );
    let vol_col = find_col(&headers, &["volume", "vol", "v"]);
    let taker_col = find_col(
        &headers,
        &[
            "taker_buy_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_base",
            "buy_volume",
        ],
    );
    let buys_col = find_col(&headers, &["buys", "b", "buy", "buy_count", "n_buys"]);
    let sells_col = find_col(&headers, &["sells", "s", "sell", "sell_count", "n_sells"]);

    let has_ohlc = high_col.is_some() && low_col.is_some() && close_col.is_some();
    let has_bs = buys_col.is_some() && sells_col.is_some();

    let mut explicit_venue_cols: Vec<(usize, String)> = Vec::new();
    for (idx, h) in headers.iter().enumerate() {
        let low = h.to_ascii_lowercase();
        if low.starts_with("venue")
            || low.starts_with("mkt_")
            || low.starts_with("market_")
            || low.starts_with("log_price_")
        {
            explicit_venue_cols.push((idx, h.clone()));
        }
    }
    let venue_cols: Vec<(usize, String)> = if explicit_venue_cols.len() >= 2 {
        explicit_venue_cols
    } else if !has_ohlc && !has_bs && asset_col.is_none() && headers.len() >= 3 {
        headers[1..]
            .iter()
            .enumerate()
            .map(|(i, h)| (i + 1, h.clone()))
            .collect()
    } else {
        Vec::new()
    };

    if !has_ohlc && !has_bs && venue_cols.len() < 2 && close_col.is_none() {
        return Err(MicrostructError::ParseError {
            line: 1,
            detail: format!(
                "unrecognized CSV schema: headers {:?} lack OHLC, buys/sells, close/price, or >=2 venue columns",
                headers
            ),
        });
    }

    let mut n_rows = 0usize;
    let mut asset_order: Vec<String> = Vec::new();
    let mut asset_map: HashMap<String, usize> = HashMap::new();
    let mut last_asset_idx: Option<usize> = None;

    let mut temp_ohlcv_with_asset: Vec<(usize, OhlcvBar)> = Vec::new();
    let mut single_ohlcv: Vec<OhlcvBar> = Vec::new();
    let mut single_buy_sell: Vec<BuySellDay> = Vec::new();
    let mut temp_bs_with_asset: Vec<(usize, BuySellDay)> = Vec::new();
    let mut mv_timestamps: Vec<String> = Vec::new();
    let mut mv_data: Vec<f64> = Vec::new();
    let mut single_close: Vec<f64> = Vec::new();
    let mut any_taker_buy = false;

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(headers.len() + 2);
    let mut row_vals: Vec<f64> = Vec::with_capacity(venue_cols.len());

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.trim().is_empty() {
            continue;
        }

        let quoted_opt: Option<Vec<String>> = if !line_buf.contains('"') {
            split_unquoted_ranges(&line_buf, &mut ranges);
            None
        } else {
            Some(parse_csv_line(
                line_buf.trim_end_matches(&['\r', '\n'][..]),
                line_no,
            )?)
        };

        let get_col = |c: usize| -> Option<&str> {
            match &quoted_opt {
                None => get_range_field(&line_buf, &ranges, c),
                Some(qf) => qf.get(c).map(String::as_str),
            }
        };

        let ts_str = match ts_col.and_then(get_col) {
            Some(s) => s,
            None => get_col(0).unwrap_or(""),
        };

        let curr_asset_idx = if let Some(ac) = asset_col {
            let sym = get_col(ac).ok_or_else(|| MicrostructError::ParseError {
                line: line_no,
                detail: format!("missing asset column at index {ac}"),
            })?;
            if let Some(prev_idx) = last_asset_idx {
                if asset_order[prev_idx] == sym {
                    Some(prev_idx)
                } else if let Some(&existing) = asset_map.get(sym) {
                    last_asset_idx = Some(existing);
                    Some(existing)
                } else {
                    let new_idx = asset_order.len();
                    asset_order.push(sym.to_string());
                    asset_map.insert(sym.to_string(), new_idx);
                    last_asset_idx = Some(new_idx);
                    Some(new_idx)
                }
            } else {
                let new_idx = asset_order.len();
                asset_order.push(sym.to_string());
                asset_map.insert(sym.to_string(), new_idx);
                last_asset_idx = Some(new_idx);
                Some(new_idx)
            }
        } else {
            None
        };

        if has_ohlc {
            let hc = high_col.unwrap_or(0);
            let lc = low_col.unwrap_or(0);
            let cc = close_col.unwrap_or(0);
            let is_missing = |raw: &str| {
                raw.is_empty()
                    || raw.eq_ignore_ascii_case("na")
                    || raw.eq_ignore_ascii_case("nan")
                    || raw == "."
            };
            let h_raw = get_col(hc).unwrap_or("");
            let l_raw = get_col(lc).unwrap_or("");
            let c_raw = get_col(cc).unwrap_or("");
            if !is_missing(h_raw) && !is_missing(l_raw) && !is_missing(c_raw) {
                let high = parse_f64_str(h_raw, "high", line_no)?;
                let low = parse_f64_str(l_raw, "low", line_no)?;
                let close = parse_f64_str(c_raw, "close", line_no)?;
                let open = match open_col.and_then(get_col) {
                    Some(raw) if !is_missing(raw) => parse_f64_str(raw, "open", line_no)?,
                    _ => close,
                };
                let volume = match vol_col.and_then(get_col) {
                    Some(raw) if !is_missing(raw) => parse_f64_str(raw, "volume", line_no)?,
                    _ => 0.0,
                };
                let taker_buy_volume = match taker_col.and_then(get_col) {
                    Some(raw) if !is_missing(raw) => {
                        any_taker_buy = true;
                        Some(parse_f64_str(raw, "taker_buy_volume", line_no)?)
                    }
                    _ => None,
                };
                let bar = OhlcvBar {
                    timestamp: ts_str.to_string(),
                    open,
                    high,
                    low,
                    close,
                    volume,
                    taker_buy_volume,
                };
                if let Some(a_idx) = curr_asset_idx {
                    temp_ohlcv_with_asset.push((a_idx, bar));
                } else {
                    single_ohlcv.push(bar);
                }
            }
        } else if let Some(cc) = close_col {
            if venue_cols.len() < 2 {
                if let Some(raw) = get_col(cc) {
                    if !raw.is_empty() {
                        single_close.push(parse_f64_str(raw, "close", line_no)?);
                    }
                }
            }
        }

        if has_bs {
            let bc = buys_col.unwrap_or(0);
            let sc = sells_col.unwrap_or(0);
            if let (Some(rb), Some(rs)) = (get_col(bc), get_col(sc)) {
                if !rb.is_empty() && !rs.is_empty() {
                    let day = BuySellDay {
                        buys: parse_f64_str(rb, "buys", line_no)?,
                        sells: parse_f64_str(rs, "sells", line_no)?,
                    };
                    if let Some(a_idx) = curr_asset_idx {
                        temp_bs_with_asset.push((a_idx, day));
                    } else {
                        single_buy_sell.push(day);
                    }
                }
            }
        }

        if venue_cols.len() >= 2 && curr_asset_idx.unwrap_or(0) == 0 {
            row_vals.clear();
            let mut all_present = true;
            for (col_idx, vname) in &venue_cols {
                match get_col(*col_idx) {
                    Some(raw) if !raw.is_empty() => {
                        row_vals.push(parse_f64_str(raw, vname, line_no)?);
                    }
                    _ => {
                        all_present = false;
                        break;
                    }
                }
            }
            if all_present {
                mv_timestamps.push(ts_str.to_string());
                mv_data.extend_from_slice(&row_vals);
            }
        }

        n_rows += 1;
    }

    if n_rows == 0 {
        return Err(MicrostructError::InsufficientObservations {
            required: 1,
            actual: 0,
            context: "io::read_flexible_csv_reader",
        });
    }

    let mut panel_ohlcv = Vec::new();
    if !temp_ohlcv_with_asset.is_empty() {
        if asset_order.len() <= 1 {
            single_ohlcv.reserve(temp_ohlcv_with_asset.len());
            for (_, bar) in temp_ohlcv_with_asset {
                single_ohlcv.push(bar);
            }
        } else {
            panel_ohlcv.reserve(temp_ohlcv_with_asset.len());
            for (a_idx, bar) in temp_ohlcv_with_asset {
                panel_ohlcv.push(DailyOhlcvRow {
                    asset: asset_order[a_idx].clone(),
                    date: bar.timestamp,
                    open: bar.open,
                    high: bar.high,
                    low: bar.low,
                    close: bar.close,
                    volume: bar.volume,
                });
            }
        }
    }

    let mut panel_buy_sell_flat = Vec::new();
    let mut panel_buy_sell_ranges = Vec::new();
    if has_bs && !temp_bs_with_asset.is_empty() {
        if asset_order.len() <= 1 {
            single_buy_sell.reserve(temp_bs_with_asset.len());
            for (_, day) in temp_bs_with_asset {
                single_buy_sell.push(day);
            }
        } else {
            let n_assets = asset_order.len();
            let mut counts = vec![0usize; n_assets];
            for &(a_idx, _) in &temp_bs_with_asset {
                counts[a_idx] += 1;
            }
            let mut offsets = vec![0usize; n_assets + 1];
            for i in 0..n_assets {
                offsets[i + 1] = offsets[i] + counts[i];
            }
            panel_buy_sell_flat = vec![
                BuySellDay {
                    buys: 0.0,
                    sells: 0.0
                };
                offsets[n_assets]
            ];
            let mut cursors = offsets[..n_assets].to_vec();
            for (a_idx, day) in temp_bs_with_asset {
                let pos = cursors[a_idx];
                panel_buy_sell_flat[pos] = day;
                cursors[a_idx] += 1;
            }
            for i in 0..n_assets {
                if offsets[i + 1] > offsets[i] {
                    panel_buy_sell_ranges.push(AssetSliceRange {
                        asset: asset_order[i].clone(),
                        start: offsets[i],
                        end: offsets[i + 1],
                    });
                }
            }
        }
    }

    let multi_venue = if venue_cols.len() >= 2 && !mv_timestamps.is_empty() {
        let vnames: Vec<String> = venue_cols.into_iter().map(|(_, n)| n).collect();
        let prices = Matrix::from_row_major(mv_timestamps.len(), vnames.len(), mv_data)?;
        Some(MultiVenuePrices {
            venue_names: vnames,
            timestamps: mv_timestamps,
            prices,
        })
    } else {
        None
    };

    Ok(FlexibleDataset {
        headers,
        n_rows,
        assets: asset_order,
        has_volume: vol_col.is_some(),
        has_taker_buy_volume: any_taker_buy,
        single_ohlcv,
        panel_ohlcv,
        single_buy_sell,
        panel_buy_sell_flat,
        panel_buy_sell_ranges,
        multi_venue,
        single_close,
    })
}

/// Writes a JSON payload string cleanly to `path`, creating parent directories if needed.
pub fn write_json_file(path: &Path, json_payload: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut f = File::create(path)?;
    f.write_all(json_payload.as_bytes())?;
    if !json_payload.ends_with('\n') {
        f.write_all(b"\n")?;
    }
    f.flush()?;
    Ok(())
}

/// Escapes a string literal for safe JSON serialization.
pub fn escape_json_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats an `f64` for valid JSON (`null` for `NaN`/`±Inf`, full 17-significant-digit IEEE-754
/// round-trip precision for finite values).
pub fn format_json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.16e}")
    } else {
        "null".to_string()
    }
}

/// Formats an `Option<f64>` as JSON (`null` when `None` or non-finite).
pub fn format_json_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format_json_f64(v),
        None => "null".to_string(),
    }
}

/// Formats a slice of `f64` values as a compact JSON array.
pub fn format_json_f64_array(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_json_f64(v));
    }
    out.push(']');
    out
}

/// Minimal zero-dependency JSON object serializer for structured CLI and diagnostic output.
#[derive(Debug, Default, Clone)]
pub struct JsonObject {
    fields: Vec<(String, String)>,
}

impl JsonObject {
    /// Creates an empty JSON object builder.
    pub fn new() -> Self {
        Self { fields: Vec::new() }
    }

    /// Inserts a pre-formatted raw JSON value for `key`.
    pub fn field_raw(&mut self, key: &str, raw_json: String) -> &mut Self {
        self.fields.push((key.to_string(), raw_json));
        self
    }

    /// Inserts a JSON string value for `key`.
    pub fn field_str(&mut self, key: &str, value: &str) -> &mut Self {
        self.field_raw(key, escape_json_string(value))
    }

    /// Inserts a JSON `f64` value for `key`.
    pub fn field_f64(&mut self, key: &str, value: f64) -> &mut Self {
        self.field_raw(key, format_json_f64(value))
    }

    /// Inserts a JSON `Option<f64>` value for `key`.
    pub fn field_opt_f64(&mut self, key: &str, value: Option<f64>) -> &mut Self {
        self.field_raw(key, format_json_opt_f64(value))
    }

    /// Inserts a JSON integer value for `key`.
    pub fn field_usize(&mut self, key: &str, value: usize) -> &mut Self {
        self.field_raw(key, value.to_string())
    }

    /// Inserts a JSON boolean value for `key`.
    pub fn field_bool(&mut self, key: &str, value: bool) -> &mut Self {
        self.field_raw(key, if value { "true" } else { "false" }.to_string())
    }

    /// Serializes the object to compact single-line JSON.
    pub fn to_compact_json(&self) -> String {
        let mut out = String::from("{");
        for (i, (k, v)) in self.fields.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&escape_json_string(k));
            out.push(':');
            out.push_str(v);
        }
        out.push('}');
        out
    }

    /// Serializes the object to pretty-printed JSON with 2-space indentation, properly indenting
    /// nested multi-line objects or arrays.
    pub fn to_pretty_json(&self) -> String {
        if self.fields.is_empty() {
            return "{}".to_string();
        }
        let mut out = String::from("{\n");
        for (i, (k, v)) in self.fields.iter().enumerate() {
            out.push_str("  ");
            out.push_str(&escape_json_string(k));
            out.push_str(": ");
            let mut lines = v.lines();
            if let Some(first) = lines.next() {
                out.push_str(first);
                for rest in lines {
                    out.push('\n');
                    out.push_str("  ");
                    out.push_str(rest);
                }
            }
            if i + 1 < self.fields.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push('}');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_read_ohlcv_and_buysell_and_multivenue() -> Result<()> {
        let ohlcv_csv =
            "\u{feff}timestamp,open,high,low,close,volume,taker_buy_base_asset_volume\n\
                         2026-01-01T00:00:00Z,100.0,101.5,99.5,101.0,250.0,140.0\n\
                         2026-01-01T00:01:00Z,101.0,102.0,100.5,101.5,300.0,160.0\n";
        let bars = read_ohlcv_csv_reader(Cursor::new(ohlcv_csv))?;
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].taker_buy_volume, Some(140.0));
        assert!((bars[1].close - 101.5).abs() < 1e-15);

        let bs_csv = "date,buys,sells\n2026-01-01,120,95\n2026-01-02,150,110\n";
        let days = read_buy_sell_csv_reader(Cursor::new(bs_csv))?;
        assert_eq!(days.len(), 2);
        assert_eq!(days[0].buys, 120.0);
        assert_eq!(days[1].sells, 110.0);

        let mv_csv = "timestamp,NYSE,NASDAQ\n09:30,4.6051,4.6052\n09:31,4.6055,4.6054\n";
        let mv = read_multi_venue_csv_reader(Cursor::new(mv_csv))?;
        assert_eq!(mv.venue_names, vec!["NYSE", "NASDAQ"]);
        assert_eq!(mv.prices.rows(), 2);
        assert_eq!(mv.prices.cols(), 2);
        assert!((mv.prices.get(1, 1)? - 4.6054).abs() < 1e-15);

        let mut obj = JsonObject::new();
        obj.field_str("name", "pin\"test")
            .field_f64("val", 0.25)
            .field_opt_f64("missing", None)
            .field_bool("ok", true);
        let json = obj.to_compact_json();
        assert!(json.contains("\"pin\\\"test\""));
        assert!(json.contains("\"missing\":null"));
        Ok(())
    }
}
