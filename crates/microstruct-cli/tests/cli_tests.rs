//! End-to-end CLI integration tests for `microstruct`.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, specialized estimator subcommands,
//! `--output` JSON serialization, and invalid-argument non-zero exit codes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use microstruct_core::rng::Rng;

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> std::io::Result<Self> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("microstruct_cli_test_{pid}_{id}_{tag}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_microstruct")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to execute {}: {e}", bin_path()))
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn write_ohlcv_fixture(path: &Path, n_rows: usize) -> std::io::Result<()> {
    let mut rng = Rng::from_seed(10101);
    let mut csv = String::from("timestamp,open,high,low,close,volume,taker_buy_volume\n");
    let mut p = 100.0_f64;
    for i in 0..n_rows {
        let open = p;
        let dp = 0.25 * rng.standard_normal();
        p = (p + dp).max(10.0);
        let high = open.max(p) + 0.15 * rng.next_f64() + 0.02;
        let low = (open.min(p) - 0.15 * rng.next_f64() - 0.02).max(1.0);
        let vol = 200.0 + 100.0 * rng.next_f64();
        let tb = vol * (0.3 + 0.4 * rng.next_f64());
        csv.push_str(&format!(
            "2026-01-01T00:{:02}:{:02}Z,{open:.6},{high:.6},{low:.6},{p:.6},{vol:.6},{tb:.6}\n",
            i / 60,
            i % 60
        ));
    }
    fs::write(path, csv)
}

fn write_panel_fixture(path: &Path, n_assets: usize, n_days: usize) -> std::io::Result<()> {
    let mut rng = Rng::from_seed(20202);
    let mut csv = String::from("asset,date,open,high,low,close,volume\n");
    for a in 0..n_assets {
        let mut p = 40.0 + (a as f64) * 5.0;
        for d in 0..n_days {
            let open = p;
            p = (p * (0.012 * rng.standard_normal()).exp()).max(1.0);
            let high = open.max(p) * (1.0 + 0.008 * rng.next_f64() + 0.002);
            let low = open.min(p) * (1.0 - 0.008 * rng.next_f64() - 0.002);
            let vol = 15_000.0 + 10_000.0 * rng.next_f64();
            csv.push_str(&format!(
                "AST{a:02},2025-01-{:03},{open:.6},{high:.6},{low:.6},{p:.6},{vol:.2}\n",
                d + 1
            ));
        }
    }
    fs::write(path, csv)
}

fn write_buysell_fixture(path: &Path, n_days: usize) -> std::io::Result<()> {
    let mut rng = Rng::from_seed(30303);
    let mut csv = String::from("date,buys,sells\n");
    for d in 0..n_days {
        let u = rng.next_f64();
        let (lb, ls) = if u < 0.65 {
            (80.0, 75.0)
        } else if u < 0.80 {
            (80.0, 125.0)
        } else {
            (130.0, 75.0)
        };
        let b = rng.poisson(lb).unwrap_or(80);
        let s = rng.poisson(ls).unwrap_or(75);
        csv.push_str(&format!("2025-02-{:03},{b},{s}\n", d + 1));
    }
    fs::write(path, csv)
}

fn write_multivenue_fixture(path: &Path, n_rows: usize) -> std::io::Result<()> {
    let mut rng = Rng::from_seed(40404);
    let mut csv = String::from("timestamp,NYSE,NASDAQ,BATS\n");
    let mut p = [4.6_f64; 3];
    for t in 0..n_rows {
        let e0 = 0.002 * rng.standard_normal();
        let s12 = p[0] - p[1];
        let s13 = p[0] - p[2];
        p[0] += e0;
        p[1] += 0.35 * e0 + 0.45 * s12 + 0.0005 * rng.standard_normal();
        p[2] += 0.15 * e0 + 0.55 * s13 + 0.0005 * rng.standard_normal();
        csv.push_str(&format!(
            "2026-01-01T{:02}:{:02}:00Z,{:.12},{:.12},{:.12}\n",
            t / 60,
            t % 60,
            p[0],
            p[1],
            p[2]
        ));
    }
    fs::write(path, csv)
}

#[test]
fn cli_demo_text_and_json_modes() -> std::io::Result<()> {
    let tmp = TempDir::new("demo")?;
    let json_out = tmp.file("demo.json");

    let text_res = run_cli(&["demo", "--threads", "2"]);
    assert!(
        text_res.status.success(),
        "demo text failed: {}",
        stderr_str(&text_res)
    );
    let text = stdout_str(&text_res);
    assert!(text.contains("1. PIN MLE"));
    assert!(text.contains("2. VPIN"));
    assert!(text.contains("3. Liquidity Spreads"));
    assert!(text.contains("4. Price Discovery VECM"));
    assert!(text.contains("5. High-Frequency Volatility"));

    let json_out_str = json_out.to_string_lossy();
    let json_res = run_cli(&[
        "demo",
        "--json",
        "--threads",
        "2",
        "--output",
        &json_out_str,
    ]);
    assert!(
        json_res.status.success(),
        "demo --json failed: {}",
        stderr_str(&json_res)
    );
    let stdout_json = stdout_str(&json_res);
    assert!(stdout_json.contains("\"command\": \"demo\""));
    assert!(stdout_json.contains("\"pin\":"));
    assert!(stdout_json.contains("\"vpin_normal\":"));
    assert!(stdout_json.contains("\"vpin_student_t\":"));
    assert!(stdout_json.contains("\"discovery\":"));
    assert!(stdout_json.contains("\"volatility\":"));

    let file_json = fs::read_to_string(&json_out)?;
    assert!(file_json.contains("\"command\": \"demo\""));
    Ok(())
}

#[test]
fn cli_estimate_across_all_schemas_and_filters() -> std::io::Result<()> {
    let tmp = TempDir::new("estimate")?;
    let ohlcv = tmp.file("ohlcv.csv");
    let panel = tmp.file("panel.csv");
    let buysell = tmp.file("buysell.csv");
    let multivenue = tmp.file("multivenue.csv");
    let out_json = tmp.file("estimate_out.json");

    write_ohlcv_fixture(&ohlcv, 300)?;
    write_panel_fixture(&panel, 4, 40)?;
    write_buysell_fixture(&buysell, 60)?;
    write_multivenue_fixture(&multivenue, 250)?;

    // 1. Single-asset OHLCV (liquidity + volatility + vpin + exact taker)
    let r1 = run_cli(&[
        "estimate",
        "--input",
        &ohlcv.to_string_lossy(),
        "--output",
        &out_json.to_string_lossy(),
        "--threads",
        "2",
    ]);
    assert!(r1.status.success(), "{}", stderr_str(&r1));
    let s1 = stdout_str(&r1);
    assert!(s1.contains("\"command\": \"estimate\""));
    assert!(s1.contains("\"liquidity\":"));
    assert!(s1.contains("\"volatility\":"));
    assert!(s1.contains("\"vpin\":"));
    assert!(s1.contains("\"exact_taker_mean_vpin\":"));
    assert!(out_json.exists());

    // 2. Estimator filter: volatility only
    let r1_vol = run_cli(&[
        "estimate",
        "--input",
        &ohlcv.to_string_lossy(),
        "--estimator",
        "volatility",
        "--bandwidth",
        "8",
    ]);
    assert!(r1_vol.status.success(), "{}", stderr_str(&r1_vol));
    let s1_vol = stdout_str(&r1_vol);
    assert!(s1_vol.contains("\"volatility\":"));
    assert!(!s1_vol.contains("\"liquidity\":"));

    // 3. Multi-asset daily panel
    let r2 = run_cli(&[
        "estimate",
        "--input",
        &panel.to_string_lossy(),
        "--threads",
        "2",
    ]);
    assert!(r2.status.success(), "{}", stderr_str(&r2));
    let s2 = stdout_str(&r2);
    assert!(s2.contains("\"panel_liquidity\":"));
    assert!(s2.contains("\"n_assets\": 4"));

    // 4. Buy/sell PIN series
    let r3 = run_cli(&[
        "estimate",
        "--input",
        &buysell.to_string_lossy(),
        "--threads",
        "2",
    ]);
    assert!(r3.status.success(), "{}", stderr_str(&r3));
    let s3 = stdout_str(&r3);
    assert!(s3.contains("\"pin\":"));
    assert!(s3.contains("\"log_likelihood\":"));

    // 5. Multi-venue discovery
    let r4 = run_cli(&[
        "estimate",
        "--input",
        &multivenue.to_string_lossy(),
        "--lags",
        "1",
        "--threads",
        "2",
    ]);
    assert!(r4.status.success(), "{}", stderr_str(&r4));
    let s4 = stdout_str(&r4);
    assert!(s4.contains("\"discovery\":"));
    assert!(s4.contains("\"hasbrouck_mid\":"));
    Ok(())
}

#[test]
fn cli_parity_suite_outputs_parity_fields() -> std::io::Result<()> {
    let tmp = TempDir::new("parity")?;
    let ohlcv = tmp.file("hf.csv");
    let mv = tmp.file("mv.csv");
    let panel = tmp.file("panel.csv");
    let out_hf = tmp.file("parity_hf.json");
    let out_mv = tmp.file("parity_mv.json");
    let out_panel = tmp.file("parity_panel.json");

    write_ohlcv_fixture(&ohlcv, 300)?;
    write_multivenue_fixture(&mv, 200)?;
    write_panel_fixture(&panel, 3, 30)?;

    let r_hf = run_cli(&[
        "parity",
        "--input",
        &ohlcv.to_string_lossy(),
        "--output",
        &out_hf.to_string_lossy(),
        "--threads",
        "2",
    ]);
    assert!(r_hf.status.success(), "{}", stderr_str(&r_hf));
    let s_hf = fs::read_to_string(&out_hf)?;
    assert!(s_hf.contains("\"command\": \"parity\""));
    assert!(s_hf.contains("\"roll_spread_biased\":"));
    assert!(s_hf.contains("\"corwin_schultz_no_overnight\":"));
    assert!(s_hf.contains("\"parzen_rk_h10\":"));
    assert!(s_hf.contains("\"bartlett_rk_h10\":"));
    assert!(s_hf.contains("\"student_t_df025_mean_vpin\":"));

    let r_mv = run_cli(&[
        "parity",
        "--input",
        &mv.to_string_lossy(),
        "--output",
        &out_mv.to_string_lossy(),
        "--lags",
        "1",
    ]);
    assert!(r_mv.status.success(), "{}", stderr_str(&r_mv));
    let s_mv = fs::read_to_string(&out_mv)?;
    assert!(s_mv.contains("\"alpha_flat\":"));
    assert!(s_mv.contains("\"omega_flat\":"));

    let r_panel = run_cli(&[
        "parity",
        "--input",
        &panel.to_string_lossy(),
        "--output",
        &out_panel.to_string_lossy(),
    ]);
    assert!(r_panel.status.success(), "{}", stderr_str(&r_panel));
    let s_panel = fs::read_to_string(&out_panel)?;
    assert!(s_panel.contains("\"assets\":"));
    assert!(s_panel.contains("\"AST00\""));
    Ok(())
}

#[test]
fn cli_bench_cold_and_warm_timings() -> std::io::Result<()> {
    let tmp = TempDir::new("bench")?;
    let ohlcv = tmp.file("bench_hf.csv");
    let out_json = tmp.file("bench.json");
    write_ohlcv_fixture(&ohlcv, 250)?;

    let res = run_cli(&[
        "bench",
        "--input",
        &ohlcv.to_string_lossy(),
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &out_json.to_string_lossy(),
    ]);
    assert!(res.status.success(), "{}", stderr_str(&res));
    let out = stdout_str(&res);
    assert!(out.contains("\"command\": \"bench\""));
    assert!(out.contains("\"runs\": 2"));
    assert!(out.contains("\"io_ms\":"));
    assert!(out.contains("\"cold_compute_ms\":"));
    assert!(out.contains("\"cold_e2e_ms\":"));
    assert!(out.contains("\"warm_runs_ms\":"));
    assert!(out.contains("\"median_warm_ms\":"));
    assert!(out.contains("\"median_e2e_ms\":"));
    assert!(out_json.exists());
    Ok(())
}

#[test]
fn cli_specialized_subcommands_help_and_version() -> std::io::Result<()> {
    let tmp = TempDir::new("subcmds")?;
    let ohlcv = tmp.file("ohlcv.csv");
    let panel = tmp.file("panel.csv");
    let buysell = tmp.file("buysell.csv");
    let mv = tmp.file("mv.csv");
    write_ohlcv_fixture(&ohlcv, 250)?;
    write_panel_fixture(&panel, 3, 30)?;
    write_buysell_fixture(&buysell, 50)?;
    write_multivenue_fixture(&mv, 200)?;

    let help = run_cli(&["help"]);
    assert!(help.status.success());
    assert!(stdout_str(&help).contains("USAGE:"));

    let ver = run_cli(&["version"]);
    assert!(ver.status.success());
    assert!(stdout_str(&ver).contains("microstruct 0.1.0"));

    let pin = run_cli(&[
        "pin",
        "--input",
        &buysell.to_string_lossy(),
        "--symmetric",
        "--no-se",
        "--threads",
        "1",
    ]);
    assert!(pin.status.success(), "{}", stderr_str(&pin));
    assert!(stdout_str(&pin).contains("\"se_pin\": null"));

    let vpin = run_cli(&[
        "vpin",
        "--input",
        &ohlcv.to_string_lossy(),
        "--bucket-volume",
        "1000",
        "--window",
        "10",
        "--df",
        "0.25",
        "--mode",
        "time-bar",
        "--open-to-close",
    ]);
    assert!(vpin.status.success(), "{}", stderr_str(&vpin));
    assert!(stdout_str(&vpin).contains("\"mean_vpin\":"));

    let liq_single = run_cli(&[
        "liquidity",
        "--input",
        &ohlcv.to_string_lossy(),
        "--overnight",
        "multiplicative",
    ]);
    assert!(liq_single.status.success(), "{}", stderr_str(&liq_single));
    assert!(stdout_str(&liq_single).contains("\"corwin_schultz_spread\":"));

    let liq_panel = run_cli(&[
        "liquidity",
        "--input",
        &panel.to_string_lossy(),
        "--panel",
        "--threads",
        "2",
    ]);
    assert!(liq_panel.status.success(), "{}", stderr_str(&liq_panel));
    assert!(stdout_str(&liq_panel).contains("\"AST02\""));

    let disc = run_cli(&[
        "discovery",
        "--input",
        &mv.to_string_lossy(),
        "--aic",
        "3",
        "--no-intercept",
        "--mle-dof",
    ]);
    assert!(disc.status.success(), "{}", stderr_str(&disc));
    assert!(stdout_str(&disc).contains("\"gonzalo_granger\":"));

    let vol = run_cli(&[
        "volatility",
        "--input",
        &ohlcv.to_string_lossy(),
        "--kernel",
        "bartlett",
        "--bandwidth",
        "5",
        "--jitter",
        "2",
    ]);
    assert!(vol.status.success(), "{}", stderr_str(&vol));
    assert!(stdout_str(&vol).contains("\"realized_kernel\":"));
    Ok(())
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() -> std::io::Result<()> {
    let tmp = TempDir::new("errors")?;
    let buysell = tmp.file("buysell.csv");
    let ohlcv = tmp.file("ohlcv.csv");
    write_buysell_fixture(&buysell, 20)?;
    write_ohlcv_fixture(&ohlcv, 30)?;

    let cases: Vec<Vec<String>> = vec![
        vec!["unknown_cmd".to_string()],
        vec!["estimate".to_string()], // missing --input
        vec!["parity".to_string()],   // missing --input
        vec!["bench".to_string()],    // missing --input
        vec!["estimate".to_string(), "--input".to_string()], // dangling flag
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            "/tmp/definitely_missing_microstruct_input_99999.csv".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--estimator".to_string(),
            "bogus".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--threads".to_string(),
            "not_an_int".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--bandwidth".to_string(),
            "NaN".to_string(),
        ],
        vec![
            "bench".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--runs".to_string(),
            "0".to_string(),
        ],
        vec![
            "estimate".to_string(),
            "--input".to_string(),
            buysell.to_string_lossy().into_owned(),
            "--estimator".to_string(),
            "discovery".to_string(),
        ],
        vec![
            "vpin".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--mode".to_string(),
            "bad-mode".to_string(),
        ],
        vec![
            "liquidity".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--overnight".to_string(),
            "bad-ov".to_string(),
        ],
        vec![
            "volatility".to_string(),
            "--input".to_string(),
            ohlcv.to_string_lossy().into_owned(),
            "--kernel".to_string(),
            "bad-kernel".to_string(),
        ],
    ];

    for case in &cases {
        let refs: Vec<&str> = case.iter().map(String::as_str).collect();
        let out = run_cli(&refs);
        assert!(
            !out.status.success(),
            "expected non-zero exit for args {:?}, got success with stdout: {}",
            case,
            stdout_str(&out)
        );
        assert!(
            !stderr_str(&out).trim().is_empty(),
            "expected error message on stderr for args {:?}",
            case
        );
    }
    Ok(())
}
