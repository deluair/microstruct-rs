*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for microstruct-rs
*!
*! Uses ONLY built-in StataNow 19.5 SE commands (import delimited, tsset, vec,
*! constraint, timer, file) and built-in Mata (zero external SSC packages).
*!
*! Implements the exact mathematical specifications in docs/MATH_SPEC.md and
*! benchmarks/bench_python.py:
*!   1. Roll (1984), Corwin & Schultz (2012), Abdi & Ranaldo (2017), and
*!      Amihud (2002) liquidity estimators (single-asset and multi-asset panel).
*!   2. EKOP (1996) / Yan & Zhang (2012) PIN MLE with Lin & Ke (2011) log-sum-exp
*!      factorization, 125-point moment-matched grid, Stirling-shifted objective,
*!      exact analytical gradient, bounded BFGS + damped Newton polish, and
*!      Louis (1982) observed Hessian delta-method standard errors.
*!   3. ELO (2012) VPIN bulk-volume classification (Normal, Student-t df=0.25,
*!      and exact taker-buy volume) with proportional volume bucketing.
*!   4. Hasbrouck (1995) upper/lower/mid/mean Information Shares across all N!
*!      permutations, Gonzalo & Granger (1995) Permanent-Transitory Component
*!      Shares, and Lien & Shrestha (2009) Modified Information Shares via
*!      cointegrated VECM with BIC lag selection (plus Stata vec cross-check).
*!   5. BNHLS (2008/2009) Parzen/Bartlett Realized Kernel (optimal plug-in &
*!      fixed bandwidth) and BNS (2004/2006) Bipower Variation, Tri-Power
*!      Quarticity, and Huang & Tauchen (2005) jump tests.
*!
*! Writes clean valid JSON to benchmarks/stata_results.json.

version 19.5
clear all
set more off
set seed 42
set type double
timer clear

timer on 99

* ---------------------------------------------------------------------------
* Resolve Paths (supports running from repo root or benchmarks/ directory)
* ---------------------------------------------------------------------------
local _data_dir "benchmarks/data"
local _out_json "benchmarks/stata_results.json"
capture confirm file "`_data_dir'/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local _data_dir "data"
        local _out_json "stata_results.json"
    }
    else {
        display as error "ERROR: Cannot find benchmarks/data/parity.csv"
        exit 601
    }
}

* ---------------------------------------------------------------------------
* Mata Library: Special Helpers, JSON Builder, and All 5 Estimator Families
* ---------------------------------------------------------------------------
quietly {
mata:
mata clear

struct SumStats {
    real scalar count
    real scalar mean
    real scalar median
    real scalar std
    real scalar min
    real scalar max
}

struct RollRes {
    real scalar spread
    real scalar harris_signed
    real scalar autocov
    real scalar n_return_pairs
}

struct CsRes {
    real scalar mean_spread
    real scalar mean_untruncated
    real scalar mean_vol
    real scalar frac_neg
}

struct ArRes {
    real scalar spread_two_day
    real scalar spread_pooled
    real scalar mean_var_proxy
    real scalar frac_neg
}

struct AmihudRes {
    real scalar illiq
    real scalar raw
    real scalar median
    real scalar n_valid_days
    real scalar n_zero_volume_days
}

struct PinRes {
    real scalar pin
    real scalar se_pin
    real scalar alpha
    real scalar delta
    real scalar mu
    real scalar eps_b
    real scalar eps_s
    real colvector se_params
    real scalar has_se_params
    real scalar log_likelihood
    real scalar kernel_ll
    real scalar aic
    real scalar bic
    real scalar n_days
    real scalar n_starts_total
    real scalar n_starts_feasible
    real scalar n_starts_converged
    real scalar best_iterations
    real scalar at_boundary
}

struct VecmRes {
    real scalar n_venues
    real scalar lags
    real scalar t_eff
    real scalar n_regressors
    real matrix alpha
    real matrix gamma_sum
    real colvector intercept
    real scalar has_intercept
    real matrix omega
    real scalar aic
    real scalar bic
    real scalar hqic
}

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

void jb_init(struct JsonBuf scalar jb)
{
    jb.cap = 512
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
}

void jb_push(struct JsonBuf scalar jb, string scalar line)
{
    string colvector tmp
    if (jb.n >= jb.cap) {
        tmp = J(jb.cap * 2, 1, "")
        tmp[1..jb.n] = jb.lines[1..jb.n]
        jb.lines = tmp
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar jb_ind(real scalar level)
{
    real scalar i
    string scalar s
    s = ""
    for (i = 1; i <= level; i++) {
        s = s + "  "
    }
    return(s)
}

string scalar json_esc(string scalar s)
{
    string scalar q, b, r
    q = char(34)
    b = char(92)
    r = subinstr(s, b, b + b, .)
    r = subinstr(r, q, b + q, .)
    r = subinstr(r, char(10), b + "n", .)
    r = subinstr(r, char(13), b + "r", .)
    r = subinstr(r, char(9), b + "t", .)
    return(q + r + q)
}

string scalar json_num(real scalar x)
{
    string scalar s
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    s = strtrim(strofreal(x, "%25.16e"))
    if (substr(s, 1, 1) == ".") s = "0" + s
    else if (substr(s, 1, 2) == "-.") s = "-0." + substr(s, 3, .)
    return(s)
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%21.0f")))
}

string scalar json_bool(real scalar b)
{
    return(b ? "true" : "false")
}

string scalar json_vec_num(real colvector v)
{
    real scalar i, n
    string scalar s
    n = rows(v)
    if (n == 0) return("[]")
    s = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) s = s + ", "
        s = s + json_num(v[i])
    }
    return(s + "]")
}

void jb_kv_raw(struct JsonBuf scalar jb, real scalar ind, string scalar k,
               string scalar v, real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc(k) + ": " + v + c)
}

real scalar safe_ln1p(real scalar x)
{
    real scalar y
    y = 1.0 + x
    if (y == 1.0) return(x)
    return(x * ln(y) / (y - 1.0))
}

real scalar log_sigmoid(real scalar u)
{
    if (u >= 0.0) {
        return(-safe_ln1p(exp(-u)))
    }
    return(u - safe_ln1p(exp(u)))
}

real scalar ms_median(real colvector x)
{
    real scalar n, mid
    real colvector s
    n = rows(x)
    if (n == 0) return(.)
    s = sort(x, 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    mid = n / 2
    return(0.5 * (s[mid] + s[mid + 1]))
}

struct SumStats scalar calc_sum_stats(real colvector x)
{
    struct SumStats scalar res
    res.count = rows(x)
    if (res.count == 0) {
        res.mean = .
        res.median = .
        res.std = .
        res.min = .
        res.max = .
        return(res)
    }
    res.mean = quadsum(x) / res.count
    res.median = ms_median(x)
    res.std = (res.count >= 2) ? sqrt(quadvariance(x)) : 0.0
    res.min = min(x)
    res.max = max(x)
    return(res)
}

void jb_write_sumstats(struct JsonBuf scalar jb, real scalar ind,
                       string scalar name, struct SumStats scalar ss,
                       real scalar comma)
{
    string scalar c
    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc(name) + ": {")
    jb_kv_raw(jb, ind + 1, "count", json_int(ss.count), (ss.count > 0))
    if (ss.count > 0) {
        jb_kv_raw(jb, ind + 1, "mean", json_num(ss.mean), 1)
        jb_kv_raw(jb, ind + 1, "median", json_num(ss.median), 1)
        jb_kv_raw(jb, ind + 1, "std", json_num(ss.std), 1)
        jb_kv_raw(jb, ind + 1, "min", json_num(ss.min), 1)
        jb_kv_raw(jb, ind + 1, "max", json_num(ss.max), 0)
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * 1. Liquidity & Spreads: Roll, Corwin-Schultz, Abdi-Ranaldo, Amihud
 * ------------------------------------------------------------------------- */

struct RollRes scalar est_roll(real colvector closes, real scalar biased)
{
    struct RollRes scalar out
    real scalar n, t_ret, n_pairs, m1, m0, m, cov_val
    real colvector log_c, ret, r1, r0

    n = rows(closes)
    log_c = ln(closes)
    ret = log_c[2..n] - log_c[1..(n - 1)]
    t_ret = rows(ret)
    n_pairs = t_ret - 1
    r1 = ret[2..t_ret]
    r0 = ret[1..(t_ret - 1)]
    if (!biased) {
        m1 = quadsum(r1) / n_pairs
        m0 = quadsum(r0) / n_pairs
        cov_val = quadsum((r1 :- m1) :* (r0 :- m0)) / (n_pairs - 1)
    }
    else {
        m = quadsum(ret) / t_ret
        cov_val = quadsum((r1 :- m) :* (r0 :- m)) / t_ret
    }
    out.spread = (cov_val < 0.0) ? (2.0 * sqrt(-cov_val)) : 0.0
    if (cov_val < 0.0) {
        out.harris_signed = 2.0 * sqrt(-cov_val)
    }
    else if (cov_val > 0.0) {
        out.harris_signed = -2.0 * sqrt(cov_val)
    }
    else {
        out.harris_signed = 0.0
    }
    out.autocov = cov_val
    out.n_return_pairs = n_pairs
    return(out)
}

struct CsRes scalar est_cs(real colvector highs, real colvector lows,
                           real colvector closes, real scalar overnight_mode)
{
    struct CsRes scalar out
    real scalar n, sqrt2_p1, vol_denom, n1
    real colvector log_hl, hl_sq, beta, h_t, l_t, c_prev
    real colvector h_star, l_star, gap_up, gap_dn, no_gap
    real colvector h2, l2, gamma, sb, sg, alpha, s_raw, s_trunc, v_raw, vol

    n = rows(highs)
    n1 = n - 1
    log_hl = ln(highs :/ lows)
    hl_sq = log_hl :* log_hl
    beta = hl_sq[1..n1] + hl_sq[2..n]

    h_t = highs[2..n]
    l_t = lows[2..n]
    c_prev = closes[1..n1]
    if (overnight_mode == 0) {
        h_star = h_t
        l_star = l_t
    }
    else if (overnight_mode == 1) {
        gap_up = (l_t :> c_prev)
        gap_dn = (h_t :< c_prev)
        no_gap = !(gap_up :| gap_dn)
        h_star = gap_up :* (h_t - (l_t - c_prev)) + gap_dn :* c_prev + no_gap :* h_t
        l_star = gap_up :* c_prev + gap_dn :* (l_t + (c_prev - h_t)) + no_gap :* l_t
    }
    else {
        gap_up = (l_t :> c_prev)
        gap_dn = (h_t :< c_prev)
        no_gap = !(gap_up :| gap_dn)
        h_star = gap_up :* (h_t :* (c_prev :/ l_t)) + gap_dn :* c_prev + no_gap :* h_t
        l_star = gap_up :* c_prev + gap_dn :* (l_t :* (c_prev :/ h_t)) + no_gap :* l_t
    }

    h2 = rowmax((highs[1..n1], h_star))
    l2 = rowmin((lows[1..n1], l_star))
    gamma = ln(h2 :/ l2) :^ 2.0

    sqrt2_p1 = sqrt(2.0) + 1.0
    vol_denom = sqrt(8.0 * ln(2.0))
    sb = sqrt(beta)
    sg = sqrt(gamma)
    alpha = sqrt2_p1 :* (sb - sg)
    s_raw = 2.0 :* tanh(0.5 :* alpha)
    s_trunc = (s_raw :> 0.0) :* s_raw
    v_raw = sqrt2_p1 :* (sqrt(2.0 :* gamma) - sb) :/ vol_denom
    vol = (v_raw :> 0.0) :* v_raw

    out.mean_spread = quadsum(s_trunc) / n1
    out.mean_untruncated = quadsum(s_raw) / n1
    out.mean_vol = quadsum(vol) / n1
    out.frac_neg = quadsum(s_raw :< 0.0) / n1
    return(out)
}

struct ArRes scalar est_ar(real colvector highs, real colvector lows,
                           real colvector closes)
{
    struct ArRes scalar out
    real scalar n, n1, mean_v
    real colvector eta, c, v, daily_s

    n = rows(highs)
    n1 = n - 1
    eta = 0.5 :* (ln(highs) + ln(lows))
    c = ln(closes)
    v = 4.0 :* (c[1..n1] - eta[1..n1]) :* (c[1..n1] - eta[2..n])
    daily_s = sqrt((v :> 0.0) :* v)
    mean_v = quadsum(v) / n1
    out.spread_two_day = quadsum(daily_s) / n1
    out.spread_pooled = (mean_v > 0.0) ? sqrt(mean_v) : 0.0
    out.mean_var_proxy = mean_v
    out.frac_neg = quadsum(v :< 0.0) / n1
    return(out)
}

struct AmihudRes scalar est_amihud(real colvector closes,
                                   real colvector volumes, real scalar scale)
{
    struct AmihudRes scalar out
    real scalar n, n1, n_valid
    real colvector r, dvol, idx, ratios

    n = rows(closes)
    n1 = n - 1
    r = (closes[2..n] - closes[1..n1]) :/ closes[1..n1]
    dvol = closes[2..n] :* volumes[2..n]
    idx = selectindex(dvol :> 0.0)
    n_valid = rows(idx)
    out.n_valid_days = n_valid
    out.n_zero_volume_days = n1 - n_valid
    if (n_valid == 0) {
        out.raw = 0.0
        out.illiq = 0.0
        out.median = 0.0
        return(out)
    }
    ratios = abs(r[idx]) :/ dvol[idx]
    out.raw = quadsum(ratios) / n_valid
    out.illiq = scale * out.raw
    out.median = ms_median(scale :* ratios)
    return(out)
}

void find_asset_groups(string colvector assets, real colvector starts,
                       real colvector ends, string colvector labels)
{
    real scalar n
    real colvector chg

    n = rows(assets)
    if (n == 0) {
        starts = J(0, 1, 0)
        ends = J(0, 1, 0)
        labels = J(0, 1, "")
        return
    }
    if (n == 1) {
        starts = (1)
        ends = (1)
        labels = (assets[1])
        return
    }
    chg = selectindex(assets[2..n] :!= assets[1..(n - 1)]) :+ 1
    if (rows(chg) == 0) {
        starts = (1)
        ends = (n)
        labels = (assets[1])
    }
    else {
        starts = 1 \ chg
        ends = (chg :- 1) \ n
        labels = assets[starts]
    }
}

void jb_write_single_liq(struct JsonBuf scalar jb, real scalar ind,
                         real colvector highs, real colvector lows,
                         real colvector closes, real colvector volumes,
                         real scalar parity_mode, real scalar comma)
{
    struct RollRes scalar r_u, r_b
    struct CsRes scalar cs_a, cs_n
    struct ArRes scalar ar
    struct AmihudRes scalar am
    real scalar has_vol
    string scalar c

    r_u = est_roll(closes, 0)
    cs_a = est_cs(highs, lows, closes, 1)
    ar = est_ar(highs, lows, closes)
    has_vol = (quadsum((volumes :> 0.0) :* volumes) > 0.0)
    c = comma ? "," : ""

    jb_push(jb, jb_ind(ind) + json_esc("liquidity") + ": {")
    jb_kv_raw(jb, ind + 1, "n_obs", json_int(rows(closes)), 1)
    jb_kv_raw(jb, ind + 1, "roll_spread", json_num(r_u.spread), 1)
    jb_kv_raw(jb, ind + 1, "roll_harris_signed", json_num(r_u.harris_signed), 1)
    jb_kv_raw(jb, ind + 1, "roll_autocov", json_num(r_u.autocov), 1)
    jb_kv_raw(jb, ind + 1, "corwin_schultz_spread", json_num(cs_a.mean_spread), 1)
    jb_kv_raw(jb, ind + 1, "corwin_schultz_untruncated", json_num(cs_a.mean_untruncated), 1)
    jb_kv_raw(jb, ind + 1, "corwin_schultz_vol", json_num(cs_a.mean_vol), 1)
    jb_kv_raw(jb, ind + 1, "corwin_schultz_frac_neg", json_num(cs_a.frac_neg), 1)
    jb_kv_raw(jb, ind + 1, "abdi_ranaldo_two_day", json_num(ar.spread_two_day), 1)
    jb_kv_raw(jb, ind + 1, "abdi_ranaldo_pooled", json_num(ar.spread_pooled), 1)
    jb_kv_raw(jb, ind + 1, "abdi_ranaldo_mean_var_proxy", json_num(ar.mean_var_proxy), 1)
    jb_kv_raw(jb, ind + 1, "abdi_ranaldo_frac_neg", json_num(ar.frac_neg),
              (parity_mode | has_vol))
    if (parity_mode) {
        r_b = est_roll(closes, 1)
        cs_n = est_cs(highs, lows, closes, 0)
        jb_kv_raw(jb, ind + 1, "roll_spread_biased", json_num(r_b.spread), 1)
        jb_kv_raw(jb, ind + 1, "roll_autocov_biased", json_num(r_b.autocov), 1)
        jb_kv_raw(jb, ind + 1, "corwin_schultz_no_overnight", json_num(cs_n.mean_spread),
                  has_vol)
    }
    if (has_vol) {
        am = est_amihud(closes, volumes, 1e6)
        jb_kv_raw(jb, ind + 1, "amihud_illiq", json_num(am.illiq), 1)
        jb_kv_raw(jb, ind + 1, "amihud_raw", json_num(am.raw), 1)
        jb_kv_raw(jb, ind + 1, "amihud_median", json_num(am.median), 1)
        jb_kv_raw(jb, ind + 1, "amihud_valid_days", json_int(am.n_valid_days), 1)
        jb_kv_raw(jb, ind + 1, "amihud_zero_volume_days", json_int(am.n_zero_volume_days), 0)
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

void run_panel_liq(string colvector assets, real colvector highs,
                   real colvector lows, real colvector closes,
                   real colvector volumes, real scalar include_details,
                   struct JsonBuf scalar jb, real scalar ind, real scalar comma)
{
    real colvector starts, ends, roll_v, cs_v, ar2_v, arp_v, am_v
    real matrix det_mat
    string colvector labels
    real scalar g, i, s, e
    struct RollRes scalar r
    struct CsRes scalar cs
    struct ArRes scalar ar
    struct AmihudRes scalar am
    struct SumStats scalar ss_r, ss_cs, ss_ar2, ss_arp, ss_am
    string scalar c, ac

    find_asset_groups(assets, starts, ends, labels)
    g = rows(starts)
    roll_v = J(g, 1, 0.0)
    cs_v = J(g, 1, 0.0)
    ar2_v = J(g, 1, 0.0)
    arp_v = J(g, 1, 0.0)
    am_v = J(g, 1, 0.0)
    if (include_details) {
        det_mat = J(g, 13, 0.0)
    }

    for (i = 1; i <= g; i++) {
        s = starts[i]
        e = ends[i]
        r = est_roll(closes[s..e], 0)
        cs = est_cs(highs[s..e], lows[s..e], closes[s..e], 1)
        ar = est_ar(highs[s..e], lows[s..e], closes[s..e])
        am = est_amihud(closes[s..e], volumes[s..e], 1e6)

        roll_v[i] = r.spread
        cs_v[i] = cs.mean_spread
        ar2_v[i] = ar.spread_two_day
        arp_v[i] = ar.spread_pooled
        am_v[i] = am.illiq

        if (include_details) {
            det_mat[i, 1] = e - s + 1
            det_mat[i, 2] = r.spread
            det_mat[i, 3] = r.harris_signed
            det_mat[i, 4] = r.autocov
            det_mat[i, 5] = cs.mean_spread
            det_mat[i, 6] = cs.mean_untruncated
            det_mat[i, 7] = cs.mean_vol
            det_mat[i, 8] = ar.spread_two_day
            det_mat[i, 9] = ar.spread_pooled
            det_mat[i, 10] = ar.mean_var_proxy
            det_mat[i, 11] = am.illiq
            det_mat[i, 12] = am.median
            det_mat[i, 13] = am.n_valid_days
        }
    }

    ss_r = calc_sum_stats(roll_v)
    ss_cs = calc_sum_stats(cs_v)
    ss_ar2 = calc_sum_stats(ar2_v)
    ss_arp = calc_sum_stats(arp_v)
    ss_am = calc_sum_stats(am_v)

    if (jb.cap == 0) return

    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("panel_liquidity") + ": {")
    jb_kv_raw(jb, ind + 1, "n_assets", json_int(g), 1)
    jb_write_sumstats(jb, ind + 1, "roll_spread_summary", ss_r, 1)
    jb_write_sumstats(jb, ind + 1, "corwin_schultz_summary", ss_cs, 1)
    jb_write_sumstats(jb, ind + 1, "abdi_ranaldo_two_day_summary", ss_ar2, 1)
    jb_write_sumstats(jb, ind + 1, "abdi_ranaldo_pooled_summary", ss_arp, 1)
    jb_write_sumstats(jb, ind + 1, "amihud_illiq_summary", ss_am, include_details)

    if (include_details) {
        jb_push(jb, jb_ind(ind + 1) + json_esc("assets") + ": [")
        for (i = 1; i <= g; i++) {
            ac = (i < g) ? "," : ""
            jb_push(jb, jb_ind(ind + 2) + "{")
            jb_kv_raw(jb, ind + 3, "asset", json_esc(labels[i]), 1)
            jb_kv_raw(jb, ind + 3, "n_days", json_int(det_mat[i, 1]), 1)
            jb_kv_raw(jb, ind + 3, "roll_spread", json_num(det_mat[i, 2]), 1)
            jb_kv_raw(jb, ind + 3, "roll_harris_signed", json_num(det_mat[i, 3]), 1)
            jb_kv_raw(jb, ind + 3, "roll_autocov", json_num(det_mat[i, 4]), 1)
            jb_kv_raw(jb, ind + 3, "corwin_schultz_spread", json_num(det_mat[i, 5]), 1)
            jb_kv_raw(jb, ind + 3, "corwin_schultz_untruncated", json_num(det_mat[i, 6]), 1)
            jb_kv_raw(jb, ind + 3, "corwin_schultz_vol", json_num(det_mat[i, 7]), 1)
            jb_kv_raw(jb, ind + 3, "abdi_ranaldo_two_day", json_num(det_mat[i, 8]), 1)
            jb_kv_raw(jb, ind + 3, "abdi_ranaldo_pooled", json_num(det_mat[i, 9]), 1)
            jb_kv_raw(jb, ind + 3, "abdi_ranaldo_mean_var_proxy", json_num(det_mat[i, 10]), 1)
            jb_kv_raw(jb, ind + 3, "amihud_illiq", json_num(det_mat[i, 11]), 1)
            jb_kv_raw(jb, ind + 3, "amihud_median", json_num(det_mat[i, 12]), 1)
            jb_kv_raw(jb, ind + 3, "amihud_valid_days", json_int(det_mat[i, 13]), 0)
            jb_push(jb, jb_ind(ind + 2) + "}" + ac)
        }
        jb_push(jb, jb_ind(ind + 1) + "]")
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * 2. PIN MLE: EKOP (1996) / Yan & Zhang (2012) / Lin & Ke (2011)
 * ------------------------------------------------------------------------- */

void pin_neg_ll_grad_u(real colvector u, real colvector buys,
                       real colvector sells, real scalar sum_b,
                       real scalar sum_s, real scalar n_days,
                       real scalar stirling_const, real scalar f_val,
                       real colvector g_vec)
{
    real scalar u0, u1, u2, u3, u4
    real scalar alpha, delta, one_m_delta, ln_a, ln_1m_a, ln_d, ln_1m_d
    real scalar mu, eps_b, eps_s, phi_b, phi_s, mu_eb, mu_es, ln_mu_eb, ln_mu_es
    real scalar s_r1, s_r2, r1_s, r2_b, mu_over_es, mu_over_eb
    real colvector bp, sp, a0, a1, a2, m, e0, e1, e2, esum, inv_esum, r1, r2
    real scalar ll, g0, g1, g2, g3, g4

    u0 = u[1]; u1 = u[2]; u2 = u[3]; u3 = u[4]; u4 = u[5]
    if (missing(u) | abs(u0) > 40.0 | abs(u1) > 40.0 |
        u2 > 35.0 | u2 < -40.0 | u3 > 35.0 | u3 < -40.0 |
        u4 > 35.0 | u4 < -40.0) {
        f_val = 1e300
        g_vec = J(5, 1, 0.0)
        return
    }

    alpha = invlogit(u0)
    delta = invlogit(u1)
    one_m_delta = invlogit(-u1)
    ln_a = log_sigmoid(u0)
    ln_1m_a = log_sigmoid(-u0)
    ln_d = log_sigmoid(u1)
    ln_1m_d = log_sigmoid(-u1)

    mu = exp(u2)
    eps_b = exp(u3)
    eps_s = exp(u4)

    phi_b = safe_ln1p(mu / eps_b)
    phi_s = safe_ln1p(mu / eps_s)
    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    ln_mu_eb = ln(mu_eb)
    ln_mu_es = ln(mu_es)

    bp = buys :* phi_b
    sp = sells :* phi_s
    a0 = ln_1m_a :- bp :- sp
    a1 = (ln_a + ln_d - mu) :- bp
    a2 = (ln_a + ln_1m_d - mu) :- sp

    m = rowmax((a0, a1, a2))
    e0 = exp(a0 - m)
    e1 = exp(a1 - m)
    e2 = exp(a2 - m)
    esum = e0 + e1 + e2
    inv_esum = 1.0 :/ esum
    r1 = e1 :* inv_esum
    r2 = e2 :* inv_esum

    ll = sum_b * ln_mu_eb + sum_s * ln_mu_es - n_days * (eps_b + eps_s) -
         stirling_const + sum(m + ln(esum))

    s_r1 = sum(r1)
    s_r2 = sum(r2)
    r1_s = cross(r1, sells)
    r2_b = cross(r2, buys)
    mu_over_es = mu / mu_es
    mu_over_eb = mu / mu_eb

    g0 = (s_r1 + s_r2) - n_days * alpha
    g1 = one_m_delta * s_r1 - delta * s_r2
    g2 = mu_over_es * r1_s + mu_over_eb * r2_b - mu * (s_r1 + s_r2)
    g3 = sum_b - mu_over_eb * r2_b - n_days * eps_b
    g4 = sum_s - mu_over_es * r1_s - n_days * eps_s

    f_val = -ll
    g_vec = (-g0 \ -g1 \ -g2 \ -g3 \ -g4)
}

real matrix pin_neg_hess_u(real colvector u, real colvector buys,
                           real colvector sells)
{
    real scalar alpha, one_m_alpha, delta, one_m_delta, mu, eps_b, eps_s
    real scalar mu_eb, mu_es, phi_b, phi_s, ln_a, ln_1ma, ln_d, ln_1md
    real scalar inv_a, inv_1ma, inv_d, inv_1md, h_mu_eb, h_mu_es, t_len
    real colvector a0, a1, a2, m, e0, e1, e2, inv_esum, r0, r1, r2
    real colvector b_eb, s_es, b_mueb, s_mues, g_th, d1, d2, z_col
    real matrix h_th, g0, g1, g2, g_bar, df0, df1, df2, h_u

    if (missing(u) | abs(u[1]) > 35.0 | abs(u[2]) > 35.0 |
        u[3] > 35.0 | u[3] < -40.0 | u[4] > 35.0 | u[4] < -40.0 |
        u[5] > 35.0 | u[5] < -40.0) {
        return(J(0, 0, .))
    }

    alpha = invlogit(u[1])
    one_m_alpha = invlogit(-u[1])
    delta = invlogit(u[2])
    one_m_delta = invlogit(-u[2])
    mu = exp(u[3])
    eps_b = exp(u[4])
    eps_s = exp(u[5])
    if (alpha <= 0.0 | one_m_alpha <= 0.0 | delta <= 0.0 | one_m_delta <= 0.0 |
        mu <= 0.0 | eps_b <= 0.0 | eps_s <= 0.0) {
        return(J(0, 0, .))
    }
    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    phi_b = safe_ln1p(mu / eps_b)
    phi_s = safe_ln1p(mu / eps_s)
    ln_a = log_sigmoid(u[1])
    ln_1ma = log_sigmoid(-u[1])
    ln_d = log_sigmoid(u[2])
    ln_1md = log_sigmoid(-u[2])

    a0 = ln_1ma :- buys :* phi_b :- sells :* phi_s
    a1 = (ln_a + ln_d - mu) :- buys :* phi_b
    a2 = (ln_a + ln_1md - mu) :- sells :* phi_s
    m = rowmax((a0, a1, a2))
    e0 = exp(a0 - m)
    e1 = exp(a1 - m)
    e2 = exp(a2 - m)
    inv_esum = 1.0 :/ (e0 + e1 + e2)
    r0 = e0 :* inv_esum
    r1 = e1 :* inv_esum
    r2 = e2 :* inv_esum

    inv_a = 1.0 / alpha
    inv_1ma = 1.0 / one_m_alpha
    inv_d = 1.0 / delta
    inv_1md = 1.0 / one_m_delta
    b_eb = buys :/ eps_b :- 1.0
    s_es = sells :/ eps_s :- 1.0
    b_mueb = buys :/ mu_eb :- 1.0
    s_mues = sells :/ mu_es :- 1.0

    g_th = (quadsum((r1 + r2) :* inv_a - r0 :* inv_1ma) \
            quadsum(r1 :* inv_d - r2 :* inv_1md) \
            quadsum(r1 :* s_mues + r2 :* b_mueb) \
            quadsum((r0 + r1) :* b_eb + r2 :* b_mueb) \
            quadsum((r0 + r2) :* s_es + r1 :* s_mues))

    h_th = J(5, 5, 0.0)
    h_th[1, 1] = quadsum(-r0 :* (inv_1ma * inv_1ma) - (r1 + r2) :* (inv_a * inv_a))
    h_th[2, 2] = quadsum(-r1 :* (inv_d * inv_d) - r2 :* (inv_1md * inv_1md))
    h_mu_eb = quadsum(-r2 :* buys :/ (mu_eb * mu_eb))
    h_mu_es = quadsum(-r1 :* sells :/ (mu_es * mu_es))
    h_th[3, 3] = h_mu_eb + h_mu_es
    h_th[3, 4] = h_mu_eb
    h_th[4, 3] = h_mu_eb
    h_th[3, 5] = h_mu_es
    h_th[5, 3] = h_mu_es
    h_th[4, 4] = quadsum(-(r0 + r1) :* buys :/ (eps_b * eps_b)) + h_mu_eb
    h_th[5, 5] = quadsum(-(r0 + r2) :* sells :/ (eps_s * eps_s)) + h_mu_es

    t_len = rows(buys)
    z_col = J(t_len, 1, 0.0)
    g0 = (J(t_len, 1, -inv_1ma), z_col, z_col, b_eb, s_es)
    g1 = (J(t_len, 1, inv_a), J(t_len, 1, inv_d), s_mues, b_eb, s_mues)
    g2 = (J(t_len, 1, inv_a), J(t_len, 1, -inv_1md), b_mueb, b_mueb, s_es)
    g_bar = (r0 :* g0) + (r1 :* g1) + (r2 :* g2)

    df0 = g0 - g_bar
    df1 = g1 - g_bar
    df2 = g2 - g_bar
    h_th = h_th + quadcross(r0 :* df0, df0) + quadcross(r1 :* df1, df1) +
           quadcross(r2 :* df2, df2)

    d1 = (alpha * one_m_alpha \ delta * one_m_delta \ mu \ eps_b \ eps_s)
    d2 = (alpha * one_m_alpha * (one_m_alpha - alpha) \
          delta * one_m_delta * (one_m_delta - delta) \ mu \ eps_b \ eps_s)
    h_u = -(h_th :* (d1 * d1') + diag(g_th :* d2))
    return(0.5 * (h_u + h_u'))
}

void pin_bfgs_u(real colvector u0, real colvector buys, real colvector sells,
                real scalar sum_b, real scalar sum_s, real scalar n_days,
                real scalar stirling_const,
                real colvector u_out, real scalar f_out, real scalar nit_out,
                real scalar conv_out)
{
    real colvector lb, ub, u, g, pg, pg_try, d, u_try, g_try, s, y, u_best
    real matrix H, V, I5
    real scalar f_val, f_try, f_best, it, ls, alpha_ls, slope, accepted
    real scalar sy, rho, j, reset_used

    lb = (-40.0 \ -40.0 \ -40.0 \ -40.0 \ -40.0)
    ub = (40.0 \ 40.0 \ 35.0 \ 35.0 \ 35.0)
    I5 = I(5)
    u = rowmin((ub, rowmax((lb, u0))))
    f_val = .
    g = J(5, 1, 0.0)
    pin_neg_ll_grad_u(u, buys, sells, sum_b, sum_s, n_days, stirling_const, f_val, g)
    u_best = u
    f_best = f_val
    H = I5
    nit_out = 0
    conv_out = 0
    reset_used = 0

    for (it = 1; it <= 500; it++) {
        pg = g
        for (j = 1; j <= 5; j++) {
            if ((u[j] <= lb[j] + 1e-12 & g[j] > 0.0) |
                (u[j] >= ub[j] - 1e-12 & g[j] < 0.0)) {
                pg[j] = 0.0
            }
        }
        if (max(abs(pg)) <= 1e-10) {
            conv_out = 1
            break
        }

        d = -H * g
        for (j = 1; j <= 5; j++) {
            if ((u[j] <= lb[j] + 1e-12 & d[j] < 0.0) |
                (u[j] >= ub[j] - 1e-12 & d[j] > 0.0)) {
                d[j] = 0.0
            }
        }
        if (cross(d, g) >= 0.0) {
            H = I5
            d = -pg
        }

        alpha_ls = 1.0
        accepted = 0
        f_try = .
        g_try = J(5, 1, 0.0)
        u_try = u
        s = J(5, 1, 0.0)
        for (ls = 1; ls <= 30; ls++) {
            u_try = rowmin((ub, rowmax((lb, u + alpha_ls * d))))
            s = u_try - u
            slope = cross(g, s)
            if (slope >= 0.0) {
                alpha_ls = alpha_ls * 0.5
                continue
            }
            pin_neg_ll_grad_u(u_try, buys, sells, sum_b, sum_s, n_days, stirling_const, f_try, g_try)
            if (!missing(f_try) & f_try <= f_val + 1e-4 * slope) {
                accepted = 1
                break
            }
            alpha_ls = alpha_ls * 0.5
        }

        if (!accepted) {
            if (!reset_used) {
                H = I5
                reset_used = 1
                continue
            }
            break
        }

        reset_used = 0
        nit_out = nit_out + 1
        y = g_try - g
        sy = cross(s, y)
        if (sy > 1e-12 * sqrt(cross(s, s) * cross(y, y))) {
            rho = 1.0 / sy
            V = I5 - rho * (s * y')
            H = V * H * V' + rho * (s * s')
            H = 0.5 * (H + H')
        }
        if (abs(f_val - f_try) <= 1e-13 * max((1.0, abs(f_val), abs(f_try)))) {
            pg_try = g_try
            for (j = 1; j <= 5; j++) {
                if ((u_try[j] <= lb[j] + 1e-12 & g_try[j] > 0.0) |
                    (u_try[j] >= ub[j] - 1e-12 & g_try[j] < 0.0)) {
                    pg_try[j] = 0.0
                }
            }
            if (max(abs(pg_try)) <= 1e-5 | it >= 20) {
                u = u_try
                f_val = f_try
                g = g_try
                if (f_val < f_best) {
                    f_best = f_val
                    u_best = u
                }
                conv_out = 1
                break
            }
        }
        u = u_try
        f_val = f_try
        g = g_try
        if (f_val < f_best) {
            f_best = f_val
            u_best = u
        }
    }

    u_out = u_best
    f_out = f_best
}

void pin_newton_polish_u(real colvector u_init, real colvector buys,
                         real colvector sells, real scalar sum_b,
                         real scalar sum_s, real scalar n_days,
                         real scalar stirling_const, real colvector u_out,
                         real scalar f_out, real scalar iters_out)
{
    real colvector u, g, lams, step, u_try, g_try, y_sol
    real matrix h_u, l_chol, I5
    real scalar f_val, alpha0, delta0, mu0, g_norm, step_k, li, ls_k
    real scalar alpha_ls, accepted, f_scale, f_try, g_try_norm, imp_f, imp_g

    u = u_init
    f_val = .
    g = J(5, 1, 0.0)
    pin_neg_ll_grad_u(u, buys, sells, sum_b, sum_s, n_days, stirling_const, f_val, g)
    alpha0 = invlogit(u[1])
    delta0 = invlogit(u[2])
    mu0 = exp(u[3])
    if (alpha0 <= 1e-8 | alpha0 >= 1.0 - 1e-8 |
        delta0 <= 1e-8 | delta0 >= 1.0 - 1e-8 | mu0 <= 1e-8) {
        u_out = u
        f_out = f_val
        iters_out = 0
        return
    }

    g_norm = sqrt(cross(g, g))
    iters_out = 0
    lams = (0.0 \ 1e-12 \ 1e-10 \ 1e-8 \ 1e-6 \ 1e-4 \ 1e-2 \ 1.0)
    I5 = I(5)

    for (step_k = 1; step_k <= 15; step_k++) {
        if (max(abs(g)) <= 1e-11) break
        h_u = pin_neg_hess_u(u, buys, sells)
        if (rows(h_u) == 0) break
        step = J(0, 1, 0.0)
        for (li = 1; li <= rows(lams); li++) {
            l_chol = cholesky(h_u + lams[li] * I5)
            if (!missing(l_chol)) {
                y_sol = solvelower(l_chol, -g)
                step = solveupper(l_chol', y_sol)
                break
            }
        }
        if (rows(step) == 0) break

        alpha_ls = 1.0
        accepted = 0
        f_scale = max((1.0, abs(f_val)))
        for (ls_k = 1; ls_k <= 20; ls_k++) {
            u_try = u + alpha_ls * step
            f_try = .
            g_try = J(5, 1, 0.0)
            pin_neg_ll_grad_u(u_try, buys, sells, sum_b, sum_s, n_days, stirling_const, f_try, g_try)
            g_try_norm = sqrt(cross(g_try, g_try))
            imp_f = f_try < f_val - 1e-12 * f_scale
            imp_g = (g_try_norm < g_norm) & (f_try <= f_val + 1e-11 * f_scale)
            if (!missing(f_try) & !missing(g_try_norm) & (imp_f | imp_g)) {
                u = u_try
                f_val = f_try
                g = g_try
                g_norm = g_try_norm
                iters_out = iters_out + 1
                accepted = 1
                break
            }
            alpha_ls = alpha_ls * 0.5
        }
        if (!accepted) break
    }

    u_out = u
    f_out = f_val
}

void pin_obs_hess_se(real colvector buys, real colvector sells,
                     real scalar alpha, real scalar delta, real scalar mu,
                     real scalar eps_b, real scalar eps_s,
                     real scalar se_pin, real colvector se_params,
                     real scalar has_se)
{
    real scalar mu_eb, mu_es, phi_b, phi_s, inv_a, inv_1ma, inv_d, inv_1md
    real scalar h_mu_eb, h_mu_es, t_len, d_val, d2_val, eps_sum, am, var_pin
    real colvector a0, a1, a2, m, e0, e1, e2, inv_esum, r0, r1, r2
    real colvector b_eb, s_es, b_mueb, s_mues, z_col, diag_cov, grad_pin
    real matrix h, g0, g1, g2, g_bar, df0, df1, df2, info, l_info, l_inv, cov_mat

    has_se = 0
    se_pin = .
    se_params = J(5, 1, .)
    if (alpha <= 0.0 | alpha >= 1.0 | delta <= 0.0 | delta >= 1.0) return

    mu_eb = mu + eps_b
    mu_es = mu + eps_s
    phi_b = safe_ln1p(mu / eps_b)
    phi_s = safe_ln1p(mu / eps_s)
    a0 = safe_ln1p(-alpha) :- buys :* phi_b :- sells :* phi_s
    a1 = (ln(alpha) + ln(delta) - mu) :- buys :* phi_b
    a2 = (ln(alpha) + safe_ln1p(-delta) - mu) :- sells :* phi_s
    m = rowmax((a0, a1, a2))
    e0 = exp(a0 - m)
    e1 = exp(a1 - m)
    e2 = exp(a2 - m)
    inv_esum = 1.0 :/ (e0 + e1 + e2)
    r0 = e0 :* inv_esum
    r1 = e1 :* inv_esum
    r2 = e2 :* inv_esum

    inv_a = 1.0 / alpha
    inv_1ma = 1.0 / (1.0 - alpha)
    inv_d = 1.0 / delta
    inv_1md = 1.0 / (1.0 - delta)

    h = J(5, 5, 0.0)
    h[1, 1] = quadsum(-r0 :* (inv_1ma * inv_1ma) - (r1 + r2) :* (inv_a * inv_a))
    h[2, 2] = quadsum(-r1 :* (inv_d * inv_d) - r2 :* (inv_1md * inv_1md))
    h_mu_eb = quadsum(-r2 :* buys :/ (mu_eb * mu_eb))
    h_mu_es = quadsum(-r1 :* sells :/ (mu_es * mu_es))
    h[3, 3] = h_mu_eb + h_mu_es
    h[3, 4] = h_mu_eb
    h[4, 3] = h_mu_eb
    h[3, 5] = h_mu_es
    h[5, 3] = h_mu_es
    h[4, 4] = quadsum(-(r0 + r1) :* buys :/ (eps_b * eps_b) -
                      r2 :* buys :/ (mu_eb * mu_eb))
    h[5, 5] = quadsum(-(r0 + r2) :* sells :/ (eps_s * eps_s) -
                      r1 :* sells :/ (mu_es * mu_es))

    b_eb = buys :/ eps_b :- 1.0
    s_es = sells :/ eps_s :- 1.0
    b_mueb = buys :/ mu_eb :- 1.0
    s_mues = sells :/ mu_es :- 1.0

    t_len = rows(buys)
    z_col = J(t_len, 1, 0.0)
    g0 = (J(t_len, 1, -inv_1ma), z_col, z_col, b_eb, s_es)
    g1 = (J(t_len, 1, inv_a), J(t_len, 1, inv_d), s_mues, b_eb, s_mues)
    g2 = (J(t_len, 1, inv_a), J(t_len, 1, -inv_1md), b_mueb, b_mueb, s_es)
    g_bar = (r0 :* g0) + (r1 :* g1) + (r2 :* g2)

    df0 = g0 - g_bar
    df1 = g1 - g_bar
    df2 = g2 - g_bar
    h = h + quadcross(r0 :* df0, df0) + quadcross(r1 :* df1, df1) +
        quadcross(r2 :* df2, df2)
    h = 0.5 * (h + h')

    info = -h
    l_info = cholesky(info)
    if (missing(l_info)) return
    l_inv = solvelower(l_info, I(5))
    cov_mat = l_inv' * l_inv
    cov_mat = 0.5 * (cov_mat + cov_mat')
    diag_cov = diagonal(cov_mat)
    if (missing(diag_cov) | min(diag_cov) < 0.0) return

    se_params = sqrt(diag_cov)
    d_val = alpha * mu + eps_b + eps_s
    d2_val = d_val * d_val
    eps_sum = eps_b + eps_s
    am = alpha * mu
    grad_pin = (mu * eps_sum / d2_val \ 0.0 \ alpha * eps_sum / d2_val \
                -am / d2_val \ -am / d2_val)
    var_pin = quadsum(grad_pin :* (cov_mat * grad_pin))
    if (!missing(var_pin) & var_pin >= 0.0) {
        se_pin = sqrt(var_pin)
        has_se = 1
    }
}

real colvector stirling_minus_lngamma_p1(real colvector k)
{
    real scalar n, i, ki, inv_k, inv_k2, series
    real colvector out
    n = rows(k)
    out = J(n, 1, 0.0)
    for (i = 1; i <= n; i++) {
        ki = k[i]
        if (ki <= 0.0) {
            out[i] = 0.0
        }
        else if (ki < 50.0) {
            out[i] = (ki * ln(ki) - ki) - lngamma(ki + 1.0)
        }
        else {
            inv_k = 1.0 / ki
            inv_k2 = inv_k * inv_k
            series = inv_k * (1.0 / 12.0 +
                inv_k2 * (-1.0 / 360.0 + inv_k2 * (1.0 / 1260.0 - inv_k2 / 1680.0)))
            out[i] = -(0.5 * ln(2.0 * pi() * ki) + series)
        }
    }
    return(out)
}

struct PinRes scalar est_pin_single(real colvector buys, real colvector sells)
{
    struct PinRes scalar out
    real scalar sum_b, sum_s, b_bar, s_bar, max_obs, i, j, k, ns, eb, mu, es
    real scalar eb_s, es_s, mu_s, best_neg_ll, best_nit, n_conv
    real scalar cur_f, cur_nit, cur_conv, pol_nit, stirling_const, stirling_minus_fact
    real scalar alpha, delta, eps_b, eps_s, ll, kernel_ll, denom, pin, n_days, btol
    real scalar se_pin, has_se
    real colvector lv, fb_lv, ln_buys, ln_sells, u0, u_opt, best_u, se_params
    real matrix starts

    n_days = rows(buys)
    sum_b = quadsum(buys)
    sum_s = quadsum(sells)
    b_bar = sum_b / n_days
    s_bar = sum_s / n_days
    max_obs = max((max(buys), max(sells)))

    lv = (0.1 \ 0.3 \ 0.5 \ 0.7 \ 0.9)
    starts = J(125, 5, 0.0)
    ns = 0
    for (i = 1; i <= 5; i++) {
        for (j = 1; j <= 5; j++) {
            for (k = 1; k <= 5; k++) {
                eb = lv[k] * b_bar
                mu = (b_bar - eb) / (lv[i] * (1.0 - lv[j]))
                es = s_bar - lv[i] * lv[j] * mu
                if (eb > 0.0 & es > 0.0 & mu >= 0.0 & mu <= max_obs) {
                    ns = ns + 1
                    starts[ns, .] = (lv[i], lv[j], max((mu, 1e-6)), eb, es)
                }
            }
        }
    }
    if (ns == 0) {
        eb_s = max((b_bar, 1e-3))
        es_s = max((s_bar, 1e-3))
        mu_s = min((max((0.25 * (b_bar + s_bar), 1e-2)), max((max_obs, 1.0))))
        fb_lv = (0.2 \ 0.5 \ 0.8)
        for (i = 1; i <= 3; i++) {
            for (j = 1; j <= 3; j++) {
                ns = ns + 1
                starts[ns, .] = (fb_lv[i], fb_lv[j], mu_s, 0.8 * eb_s, 0.8 * es_s)
            }
        }
    }
    starts = starts[1..ns, .]

    ln_buys = (buys :> 0.0) :* ln(rowmax((buys, J(n_days, 1, 1.0))))
    ln_sells = (sells :> 0.0) :* ln(rowmax((sells, J(n_days, 1, 1.0))))
    stirling_const = quadsum((buys :* ln_buys - buys) + (sells :* ln_sells - sells))

    best_neg_ll = .
    best_u = J(5, 1, 0.0)
    best_nit = 0
    n_conv = 0

    for (i = 1; i <= ns; i++) {
        u0 = (logit(min((max((starts[i, 1], 1e-12)), 1.0 - 1e-12))) \
              logit(min((max((starts[i, 2], 1e-12)), 1.0 - 1e-12))) \
              ln(max((starts[i, 3], 1e-10))) \
              ln(max((starts[i, 4], 1e-10))) \
              ln(max((starts[i, 5], 1e-10))))
        u_opt = J(5, 1, 0.0)
        cur_f = .
        cur_nit = 0
        cur_conv = 0
        pin_bfgs_u(u0, buys, sells, sum_b, sum_s, n_days, stirling_const,
                   u_opt, cur_f, cur_nit, cur_conv)
        if (cur_conv) n_conv = n_conv + 1
        if (!missing(cur_f) & (missing(best_neg_ll) | cur_f < best_neg_ll)) {
            best_neg_ll = cur_f
            best_u = u_opt
            best_nit = cur_nit
        }
    }

    pol_nit = 0
    pin_newton_polish_u(best_u, buys, sells, sum_b, sum_s, n_days, stirling_const,
                        u_opt, cur_f, pol_nit)
    best_u = u_opt
    best_neg_ll = cur_f
    best_nit = best_nit + pol_nit

    alpha = invlogit(best_u[1])
    delta = invlogit(best_u[2])
    mu = exp(best_u[3])
    eps_b = exp(best_u[4])
    eps_s = exp(best_u[5])

    stirling_minus_fact = quadsum(stirling_minus_lngamma_p1(buys) +
                                  stirling_minus_lngamma_p1(sells))
    kernel_ll = (-best_neg_ll) + stirling_const
    ll = (-best_neg_ll) + stirling_minus_fact
    denom = alpha * mu + eps_b + eps_s
    pin = (denom > 0.0) ? ((alpha * mu) / denom) : 0.0

    btol = 1e-6
    out.at_boundary = (alpha <= btol | alpha >= 1.0 - btol |
                       delta <= btol | delta >= 1.0 - btol | mu <= btol)

    se_pin = .
    se_params = J(5, 1, .)
    has_se = 0
    if (!out.at_boundary) {
        pin_obs_hess_se(buys, sells, alpha, delta, mu, eps_b, eps_s,
                        se_pin, se_params, has_se)
    }

    out.pin = pin
    out.se_pin = se_pin
    out.alpha = alpha
    out.delta = delta
    out.mu = mu
    out.eps_b = eps_b
    out.eps_s = eps_s
    out.se_params = se_params
    out.has_se_params = has_se
    out.log_likelihood = ll
    out.kernel_ll = kernel_ll
    out.aic = 10.0 - 2.0 * ll
    out.bic = 5.0 * ln(n_days) - 2.0 * ll
    out.n_days = n_days
    out.n_starts_total = 125
    out.n_starts_feasible = ns
    out.n_starts_converged = n_conv
    out.best_iterations = best_nit
    return(out)
}

void jb_write_pin_fields(struct JsonBuf scalar jb, real scalar ind,
                         struct PinRes scalar p, string scalar asset_lbl,
                         real scalar has_asset)
{
    jb_kv_raw(jb, ind, "pin", json_num(p.pin), 1)
    jb_kv_raw(jb, ind, "se_pin", json_num(p.se_pin), 1)
    jb_kv_raw(jb, ind, "alpha", json_num(p.alpha), 1)
    jb_kv_raw(jb, ind, "delta", json_num(p.delta), 1)
    jb_kv_raw(jb, ind, "mu", json_num(p.mu), 1)
    jb_kv_raw(jb, ind, "eps_b", json_num(p.eps_b), 1)
    jb_kv_raw(jb, ind, "eps_s", json_num(p.eps_s), 1)
    if (p.has_se_params) {
        jb_kv_raw(jb, ind, "se_params", json_vec_num(p.se_params), 1)
    }
    else {
        jb_kv_raw(jb, ind, "se_params", "null", 1)
    }
    jb_kv_raw(jb, ind, "log_likelihood", json_num(p.log_likelihood), 1)
    jb_kv_raw(jb, ind, "kernel_log_likelihood", json_num(p.kernel_ll), 1)
    jb_kv_raw(jb, ind, "aic", json_num(p.aic), 1)
    jb_kv_raw(jb, ind, "bic", json_num(p.bic), 1)
    jb_kv_raw(jb, ind, "n_days", json_int(p.n_days), 1)
    jb_kv_raw(jb, ind, "n_starts_total", json_int(p.n_starts_total), 1)
    jb_kv_raw(jb, ind, "n_starts_feasible", json_int(p.n_starts_feasible), 1)
    jb_kv_raw(jb, ind, "n_starts_converged", json_int(p.n_starts_converged), 1)
    jb_kv_raw(jb, ind, "best_iterations", json_int(p.best_iterations), 1)
    jb_kv_raw(jb, ind, "at_boundary", json_bool(p.at_boundary), has_asset)
    if (has_asset) {
        jb_kv_raw(jb, ind, "asset", json_esc(asset_lbl), 0)
    }
}

void run_panel_pin(string colvector assets, real colvector buys,
                   real colvector sells, real scalar include_details,
                   struct JsonBuf scalar jb, real scalar ind, real scalar comma)
{
    real colvector starts, ends, pin_v, ll_v
    string colvector labels
    struct PinRes colvector dets
    struct SumStats scalar ss_pin, ss_ll
    real scalar g, i
    string scalar c, ac

    find_asset_groups(assets, starts, ends, labels)
    g = rows(starts)
    pin_v = J(g, 1, 0.0)
    ll_v = J(g, 1, 0.0)
    dets = PinRes(g, 1)

    for (i = 1; i <= g; i++) {
        dets[i] = est_pin_single(buys[starts[i]..ends[i]],
                                 sells[starts[i]..ends[i]])
        pin_v[i] = dets[i].pin
        ll_v[i] = dets[i].log_likelihood
    }

    ss_pin = calc_sum_stats(pin_v)
    ss_ll = calc_sum_stats(ll_v)
    c = comma ? "," : ""

    jb_push(jb, jb_ind(ind) + json_esc("panel_pin") + ": {")
    jb_kv_raw(jb, ind + 1, "n_assets", json_int(g), 1)
    jb_write_sumstats(jb, ind + 1, "pin_summary", ss_pin, 1)
    jb_write_sumstats(jb, ind + 1, "log_likelihood_summary", ss_ll, include_details)
    if (include_details) {
        jb_push(jb, jb_ind(ind + 1) + json_esc("assets") + ": [")
        for (i = 1; i <= g; i++) {
            ac = (i < g) ? "," : ""
            jb_push(jb, jb_ind(ind + 2) + "{")
            jb_write_pin_fields(jb, ind + 3, dets[i], labels[i], 1)
            jb_push(jb, jb_ind(ind + 2) + "}" + ac)
        }
        jb_push(jb, jb_ind(ind + 1) + "]")
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * 3. Price Discovery: VECM (Householder QR), Hasbrouck IS, GG, MIS
 * ------------------------------------------------------------------------- */

struct VecmRes scalar fit_vecm(real matrix prices, real scalar lags,
                               real scalar inc_int, real scalar fs_dof)
{
    struct VecmRes scalar out
    real scalar t_tot, n, p_reg, t_eff, k, off, dof, logdet, n_params
    real matrix dp_all, y, p_tm1, z, x, b_hat, resids, ete, omega_mle, f_mle
    real matrix gamma_sum

    t_tot = rows(prices)
    n = cols(prices)
    p_reg = (n - 1) + lags * n + (inc_int ? 1 : 0)
    t_eff = t_tot - lags - 1

    dp_all = prices[2..t_tot, .] - prices[1..(t_tot - 1), .]
    y = dp_all[(lags + 1)..(t_tot - 1), .]
    p_tm1 = prices[(lags + 1)..(t_tot - 1), .]
    z = p_tm1[., 1] :- p_tm1[., 2..n]
    x = z
    for (k = 1; k <= lags; k++) {
        x = x, dp_all[(lags + 1 - k)..(t_tot - 1 - k), .]
    }
    if (inc_int) {
        x = x, J(t_eff, 1, 1.0)
    }

    b_hat = qrsolve(x, y)
    resids = y - x * b_hat
    ete = quadcross(resids, resids)
    ete = 0.5 * (ete + ete')
    omega_mle = ete :/ t_eff
    dof = fs_dof ? (t_eff - p_reg) : t_eff
    out.omega = ete :/ dof

    f_mle = cholesky(omega_mle)
    logdet = 2.0 * quadsum(ln(diagonal(f_mle)))
    n_params = n * p_reg
    out.aic = logdet + 2.0 * n_params / t_eff
    out.bic = logdet + n_params * ln(t_eff) / t_eff
    out.hqic = (ln(t_eff) > 0.0) ?
        (logdet + 2.0 * n_params * ln(ln(t_eff)) / t_eff) : out.aic

    out.n_venues = n
    out.lags = lags
    out.t_eff = t_eff
    out.n_regressors = p_reg
    out.alpha = b_hat[1..(n - 1), .]'
    gamma_sum = J(n, n, 0.0)
    for (k = 1; k <= lags; k++) {
        off = (n - 1) + (k - 1) * n
        gamma_sum = gamma_sum + b_hat[(off + 1)..(off + n), .]'
    }
    out.gamma_sum = gamma_sum
    out.has_intercept = inc_int
    out.intercept = inc_int ? b_hat[p_reg, .]' : J(0, 1, 0.0)
    return(out)
}

void run_discovery(real matrix prices, string colvector venue_names,
                   real scalar max_lags, real scalar inc_mats,
                   struct JsonBuf scalar jb, real scalar ind, real scalar comma)
{
    real scalar t_tot, n, best_k, best_bic, k, a0, a1, nm, perm_var
    real scalar i, j, n_perms, idx_heap, tmp_sw
    struct VecmRes scalar est_k, vecm
    real colvector alpha_perp, gamma_ones, psi, omega_psi, gg, first_pos, last_pos
    real colvector min_is, max_is, sum_is, idx, c_heap, g_chol, shares, d_diag, psi_fs, mis
    real colvector s_svd
    real rowvector lam_eig
    real matrix u_svd, vt_svd, omega_inv, f_chol, corr, g_eig, r_sqrt, f_star
    string scalar c, sc

    t_tot = rows(prices)
    n = cols(prices)
    best_k = 0
    best_bic = .
    for (k = 0; k <= max_lags; k++) {
        if (t_tot - max_lags - 1 <= (n - 1) + k * n + 1) continue
        est_k = fit_vecm(prices[(max_lags - k + 1)..t_tot, .], k, 1, 0)
        if (missing(best_bic) | est_k.bic < best_bic) {
            best_bic = est_k.bic
            best_k = k
        }
    }

    vecm = fit_vecm(prices, best_k, 1, 1)
    st_numscalar("_vec_best_k", best_k)
    st_numscalar("_vec_n_venues", n)

    if (n == 2) {
        a0 = vecm.alpha[1, 1]
        a1 = vecm.alpha[2, 1]
        nm = sqrt(a0 * a0 + a1 * a1)
        alpha_perp = (a1 / nm \ -a0 / nm)
    }
    else {
        u_svd = J(n, n, 0.0)
        s_svd = J(n - 1, 1, 0.0)
        vt_svd = J(n - 1, n - 1, 0.0)
        fullsvd(vecm.alpha, u_svd, s_svd, vt_svd)
        alpha_perp = u_svd[., n]
        alpha_perp = alpha_perp :/ sqrt(quadsum(alpha_perp :* alpha_perp))
    }

    gamma_ones = J(n, 1, 1.0) - quadrowsum(vecm.gamma_sum)
    psi = alpha_perp :/ quadsum(alpha_perp :* gamma_ones)
    omega_psi = vecm.omega * psi
    perm_var = quadsum(psi :* omega_psi)
    gg = psi :/ quadsum(psi)

    omega_inv = invsym(vecm.omega)
    first_pos = (omega_psi :* omega_psi) :/ (diagonal(vecm.omega) :* perm_var)
    last_pos = (psi :* psi) :/ (diagonal(omega_inv) :* perm_var)

    /* Exact Hasbrouck IS bounds across all N! permutations via Heap algorithm */
    min_is = J(n, 1, .)
    max_is = J(n, 1, .)
    sum_is = J(n, 1, 0.0)
    idx = (1::n)
    c_heap = J(n, 1, 1)
    n_perms = 0

    f_chol = cholesky(vecm.omega[idx, idx])
    g_chol = f_chol' * psi[idx]
    shares = (g_chol :* g_chol) :/ perm_var
    for (j = 1; j <= n; j++) {
        min_is[idx[j]] = shares[j]
        max_is[idx[j]] = shares[j]
        sum_is[idx[j]] = sum_is[idx[j]] + shares[j]
    }
    n_perms = 1

    idx_heap = 1
    while (idx_heap <= n) {
        if (c_heap[idx_heap] < idx_heap) {
            if (mod(idx_heap, 2) == 1) {
                tmp_sw = idx[1]
                idx[1] = idx[idx_heap]
                idx[idx_heap] = tmp_sw
            }
            else {
                tmp_sw = idx[c_heap[idx_heap]]
                idx[c_heap[idx_heap]] = idx[idx_heap]
                idx[idx_heap] = tmp_sw
            }
            f_chol = cholesky(vecm.omega[idx, idx])
            g_chol = f_chol' * psi[idx]
            shares = (g_chol :* g_chol) :/ perm_var
            for (j = 1; j <= n; j++) {
                if (shares[j] < min_is[idx[j]]) min_is[idx[j]] = shares[j]
                if (shares[j] > max_is[idx[j]]) max_is[idx[j]] = shares[j]
                sum_is[idx[j]] = sum_is[idx[j]] + shares[j]
            }
            n_perms = n_perms + 1
            c_heap[idx_heap] = c_heap[idx_heap] + 1
            idx_heap = 1
        }
        else {
            c_heap[idx_heap] = 1
            idx_heap = idx_heap + 1
        }
    }

    /* Lien & Shrestha (2009) Modified Information Shares */
    d_diag = sqrt(diagonal(vecm.omega))
    corr = vecm.omega :/ (d_diag * d_diag')
    for (i = 1; i <= n; i++) corr[i, i] = 1.0
    corr = 0.5 * (corr + corr')
    g_eig = J(n, n, 0.0)
    lam_eig = J(1, n, 0.0)
    symeigensystem(corr, g_eig, lam_eig)
    r_sqrt = (g_eig :* sqrt(colmax((J(1, n, 0.0) \ lam_eig)))) * g_eig'
    f_star = d_diag :* r_sqrt
    psi_fs = f_star' * psi
    mis = (psi_fs :* psi_fs) :/ perm_var

    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("discovery") + ": {")
    jb_kv_raw(jb, ind + 1, "n_venues", json_int(n), 1)
    jb_kv_raw(jb, ind + 1, "lags", json_int(best_k), 1)
    jb_kv_raw(jb, ind + 1, "t_eff", json_int(vecm.t_eff), 1)
    jb_kv_raw(jb, ind + 1, "n_regressors", json_int(vecm.n_regressors), 1)
    jb_kv_raw(jb, ind + 1, "permanent_variance", json_num(perm_var), 1)
    jb_kv_raw(jb, ind + 1, "aic", json_num(vecm.aic), 1)
    jb_kv_raw(jb, ind + 1, "bic", json_num(vecm.bic), 1)
    jb_kv_raw(jb, ind + 1, "hqic", json_num(vecm.hqic), 1)
    jb_kv_raw(jb, ind + 1, "exact_permutations", json_bool(1), 1)
    jb_kv_raw(jb, ind + 1, "n_permutations_evaluated", json_int(n_perms), 1)
    jb_kv_raw(jb, ind + 1, "alpha_perp", json_vec_num(alpha_perp), 1)
    jb_kv_raw(jb, ind + 1, "psi", json_vec_num(psi), 1)
    jb_push(jb, jb_ind(ind + 1) + json_esc("shares") + ": [")
    for (i = 1; i <= n; i++) {
        sc = (i < n) ? "," : ""
        jb_push(jb, jb_ind(ind + 2) + "{")
        jb_kv_raw(jb, ind + 3, "venue_index", json_int(i - 1), 1)
        jb_kv_raw(jb, ind + 3, "venue", json_esc(venue_names[i]), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_lower", json_num(min_is[i]), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_upper", json_num(max_is[i]), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_mid", json_num(0.5 * (min_is[i] + max_is[i])), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_mean", json_num(sum_is[i] / n_perms), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_first_pos", json_num(first_pos[i]), 1)
        jb_kv_raw(jb, ind + 3, "hasbrouck_last_pos", json_num(last_pos[i]), 1)
        jb_kv_raw(jb, ind + 3, "gonzalo_granger", json_num(gg[i]), 1)
        jb_kv_raw(jb, ind + 3, "modified_is", json_num(mis[i]), 0)
        jb_push(jb, jb_ind(ind + 2) + "}" + sc)
    }
    if (inc_mats) {
        jb_push(jb, jb_ind(ind + 1) + "],")
        jb_kv_raw(jb, ind + 1, "alpha_flat", json_vec_num(vec(vecm.alpha')), 1)
        jb_kv_raw(jb, ind + 1, "omega_flat", json_vec_num(vec(vecm.omega')),
                  vecm.has_intercept)
        if (vecm.has_intercept) {
            jb_kv_raw(jb, ind + 1, "intercept", json_vec_num(vecm.intercept), 0)
        }
    }
    else {
        jb_push(jb, jb_ind(ind + 1) + "]")
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * 4. High-Frequency Realized Kernel & Bipower Variation
 * ------------------------------------------------------------------------- */

real scalar kernel_wt(real scalar ktype, real scalar x)
{
    real scalar ax, d
    ax = abs(x)
    if (ktype == 0) {
        /* Parzen */
        if (ax <= 0.5) return(1.0 - 6.0 * ax * ax + 6.0 * ax * ax * ax)
        if (ax < 1.0) {
            d = 1.0 - ax
            return(2.0 * d * d * d)
        }
        return(0.0)
    }
    /* Bartlett */
    return((ax < 1.0) ? (1.0 - ax) : 0.0)
}

void est_rk(real colvector log_p, real scalar ktype, real scalar fixed_bw,
            real scalar n_ret_out, real scalar rv_out, real scalar rk_out,
            real scalar bw_out, real scalar max_lag_out, real scalar omega_out,
            real scalar iv_out, real scalar xi_out)
{
    real scalar n_p, n, step_s, off, k_sub, n_sp, h_raw, cap, h, w, ac, wsum
    real scalar c_star
    real colvector ret, idx, sub, d, sp_rvs

    n_p = rows(log_p)
    ret = log_p[2..n_p] - log_p[1..(n_p - 1)]
    n = rows(ret)
    rv_out = quadsum(ret :* ret)
    n_ret_out = n

    if (!missing(fixed_bw)) {
        bw_out = fixed_bw
        omega_out = .
        iv_out = .
        xi_out = .
    }
    else {
        omega_out = rv_out / (2.0 * n)
        step_s = max((1, min((20, floor(n / 20)))))
        sp_rvs = J(step_s, 1, 0.0)
        n_sp = 0
        for (off = 1; off <= step_s; off++) {
            k_sub = floor((n_p - off) / step_s) + 1
            if (k_sub >= 2) {
                idx = off :+ (0::(k_sub - 1)) :* step_s
                sub = log_p[idx]
                d = sub[2..k_sub] - sub[1..(k_sub - 1)]
                n_sp = n_sp + 1
                sp_rvs[n_sp] = quadsum(d :* d)
            }
        }
        iv_out = (n_sp > 0) ? (quadsum(sp_rvs[1..n_sp]) / n_sp) : rv_out
        if (iv_out <= 0.0 | omega_out <= 0.0) {
            xi_out = 0.0
            h_raw = 0.0
        }
        else {
            xi_out = omega_out / iv_out
            c_star = (80640.0 / 151.0)^0.2
            h_raw = c_star * (xi_out^0.4) * (n^0.6)
        }
        cap = min((floor(n / 2), max((0, n - 1))))
        bw_out = max((0.0, min((cap, h_raw))))
    }

    if (bw_out <= 0.0 | n <= 1) {
        max_lag_out = 0
        rk_out = rv_out
    }
    else {
        max_lag_out = min((n - 1, max((0, ceil(bw_out + 1.0) - 1))))
        wsum = 0.0
        for (h = 1; h <= max_lag_out; h++) {
            w = kernel_wt(ktype, h / (bw_out + 1.0))
            if (w != 0.0) {
                ac = quadsum(ret[(h + 1)..n] :* ret[1..(n - h)])
                wsum = wsum + 2.0 * w * ac
            }
        }
        rk_out = rv_out + wsum
        if (rk_out < 0.0 & rk_out > -1e-13 * max((rv_out, 1e-30))) {
            rk_out = 0.0
        }
    }
}

void jb_write_vol_suite(struct JsonBuf scalar jb, real scalar ind,
                        real colvector log_p, real scalar parity_mode,
                        real scalar comma)
{
    real scalar n_ret, rv, rk, bw, max_lag, omega_sq, iv_est, xi_sq
    real scalar rk_p10, rk_b10, d1, d2, d3, d4, d5, d6, d7
    real scalar bv, bv_stag, tpq, tpq_raw, jv, cv, rj, z_lin, z_rat, z_log, p_val
    real scalar bns_theta, mu_4_3, ratio_iq, denom, ac1
    real colvector ret, abs_r, a43
    string scalar c

    est_rk(log_p, 0, ., n_ret, rv, rk, bw, max_lag, omega_sq, iv_est, xi_sq)
    ret = log_p[2..rows(log_p)] - log_p[1..(rows(log_p) - 1)]
    abs_r = abs(ret)
    bv = 0.5 * pi() * (n_ret / (n_ret - 1.0)) *
         quadsum(abs_r[2..n_ret] :* abs_r[1..(n_ret - 1)])
    bv_stag = 0.5 * pi() * (n_ret / (n_ret - 2.0)) *
              quadsum(abs_r[3..n_ret] :* abs_r[1..(n_ret - 2)])
    a43 = abs_r :^ (4.0 / 3.0)
    tpq_raw = quadsum(a43[3..n_ret] :* a43[2..(n_ret - 1)] :* a43[1..(n_ret - 2)])
    mu_4_3 = (2.0^(2.0 / 3.0)) * exp(lngamma(7.0 / 6.0)) / sqrt(pi())
    tpq = n_ret * (mu_4_3^(-3.0)) * (n_ret / (n_ret - 2.0)) * tpq_raw
    jv = max((0.0, rv - bv))
    cv = rv - jv
    rj = (rv > 0.0) ? ((rv - bv) / rv) : 0.0
    bns_theta = (pi() * pi()) / 4.0 + pi() - 5.0
    z_lin = (tpq > 0.0) ? ((rv - bv) / sqrt((bns_theta / n_ret) * tpq)) : .
    if (rv > 0.0 & bv > 0.0) {
        ratio_iq = max((1.0, tpq / (bv * bv)))
        denom = sqrt((bns_theta / n_ret) * ratio_iq)
        z_rat = ((rv - bv) / rv) / denom
        z_log = (ln(rv) - ln(bv)) / denom
        p_val = normal(-z_rat)
    }
    else {
        z_rat = .
        z_log = .
        p_val = .
    }

    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("volatility") + ": {")
    jb_kv_raw(jb, ind + 1, "n_returns", json_int(n_ret), 1)
    jb_kv_raw(jb, ind + 1, "realized_variance", json_num(rv), 1)
    jb_kv_raw(jb, ind + 1, "realized_kernel", json_num(rk), 1)
    jb_kv_raw(jb, ind + 1, "bandwidth", json_num(bw), 1)
    jb_kv_raw(jb, ind + 1, "max_lag_used", json_int(max_lag), 1)
    jb_kv_raw(jb, ind + 1, "noise_variance_est", json_num(omega_sq), 1)
    jb_kv_raw(jb, ind + 1, "preliminary_iv_est", json_num(iv_est), 1)
    jb_kv_raw(jb, ind + 1, "xi_squared", json_num(xi_sq), 1)
    jb_kv_raw(jb, ind + 1, "bipower_variation", json_num(bv), 1)
    jb_kv_raw(jb, ind + 1, "staggered_bipower_variation", json_num(bv_stag), 1)
    jb_kv_raw(jb, ind + 1, "tri_power_quarticity", json_num(tpq), 1)
    jb_kv_raw(jb, ind + 1, "jump_variation", json_num(jv), 1)
    jb_kv_raw(jb, ind + 1, "continuous_variation", json_num(cv), 1)
    jb_kv_raw(jb, ind + 1, "relative_jump", json_num(rj), 1)
    jb_kv_raw(jb, ind + 1, "z_linear", json_num(z_lin), 1)
    jb_kv_raw(jb, ind + 1, "z_ratio", json_num(z_rat), 1)
    jb_kv_raw(jb, ind + 1, "z_log_ratio", json_num(z_log), 1)
    jb_kv_raw(jb, ind + 1, "p_value_ratio", json_num(p_val), parity_mode)
    if (parity_mode) {
        ac1 = quadsum(ret[2..n_ret] :* ret[1..(n_ret - 1)])
        est_rk(log_p, 0, 10.0, d1, d2, rk_p10, d3, d4, d5, d6, d7)
        est_rk(log_p, 1, 10.0, d1, d2, rk_b10, d3, d4, d5, d6, d7)
        jb_kv_raw(jb, ind + 1, "lag1_autocovariance", json_num(ac1), 1)
        jb_kv_raw(jb, ind + 1, "parzen_rk_h10", json_num(rk_p10), 1)
        jb_kv_raw(jb, ind + 1, "bartlett_rk_h10", json_num(rk_b10), 0)
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * 5. VPIN: ELO (2012) Bulk Volume Classification & Exact Taker-Buy Volume
 * ------------------------------------------------------------------------- */

real colvector bucket_vpin(real colvector volumes, real colvector buy_fracs,
                         real scalar bucket_vol, real scalar win_b,
                         real scalar k_out, real scalar trail_out)
{
    real scalar tol, n_bars, max_est, k, curr_b, curr_s, curr_v, i
    real scalar tot, bf, sf, rem, need, exact_m, take, b_f, s_f, denom, n_v
    real colvector ois, csum, vpins

    tol = 1e-12 * bucket_vol
    n_bars = rows(volumes)
    max_est = floor(quadsum((volumes :> 0.0) :* volumes) / bucket_vol) + 16
    ois = J(max((16, max_est)), 1, 0.0)
    k = 0
    curr_b = 0.0
    curr_s = 0.0
    curr_v = 0.0

    for (i = 1; i <= n_bars; i++) {
        tot = volumes[i]
        if (tot <= 0.0) continue
        bf = buy_fracs[i]
        sf = 1.0 - bf
        rem = tot
        while (rem > 0.0) {
            need = bucket_vol - curr_v
            if (rem < need - tol) {
                curr_b = curr_b + rem * bf
                curr_s = curr_s + rem * sf
                curr_v = curr_v + rem
                break
            }
            exact_m = (abs(rem - need) <= tol)
            take = exact_m ? rem : need
            b_f = curr_b + take * bf
            s_f = curr_s + take * sf
            k = k + 1
            if (k > rows(ois)) {
                ois = ois \ J(rows(ois), 1, 0.0)
            }
            ois[k] = abs(b_f - s_f)
            curr_b = 0.0
            curr_s = 0.0
            curr_v = 0.0
            if (exact_m) break
            rem = rem - need
        }
    }

    k_out = k
    trail_out = curr_v
    ois = ois[1..k]
    csum = 0.0 \ runningsum(ois)
    denom = win_b * bucket_vol
    n_v = k - win_b + 1
    vpins = (csum[(win_b + 1)..(k + 1)] - csum[1..n_v]) :/ denom
    vpins = rowmin((J(n_v, 1, 1.0), rowmax((J(n_v, 1, 0.0), vpins))))
    return(vpins)
}

void jb_write_vpin_suite(struct JsonBuf scalar jb, real scalar ind,
                         real colvector closes, real colvector volumes,
                         real colvector taker_buy, real scalar has_taker,
                         real scalar parity_mode, real scalar comma)
{
    real scalar n, total_vol, bucket_vol, est_b, win_b, sigma_dp
    real scalar k, trail, k_t, tr_t, k_e, tr_e, n_v, ii
    real colvector dps, z, p_norm, vpins, p_t, vt, tb, bf_ex, vex
    real colvector cdf_full, cdf_exp
    string scalar c

    n = rows(closes)
    total_vol = quadsum((volumes :> 0.0) :* volumes)
    bucket_vol = max((total_vol / 200.0, 1e-6))
    est_b = floor(total_vol / bucket_vol)
    win_b = max((1, min((est_b, 50))))

    dps = closes[2..n] - closes[1..(n - 1)]
    sigma_dp = sqrt(quadvariance(dps))
    z = dps :/ sigma_dp
    p_norm = normal(z)
    k = 0; trail = 0.0
    vpins = bucket_vpin(volumes[2..n], p_norm, bucket_vol, win_b, k, trail)
    n_v = rows(vpins)
    cdf_full = J(n_v, 1, 0.0)
    cdf_exp = J(n_v, 1, 0.0)
    for (ii = 1; ii <= n_v; ii++) {
        cdf_full[ii] = quadsum(vpins :<= vpins[ii]) / n_v
        cdf_exp[ii] = quadsum(vpins[1..ii] :<= vpins[ii]) / ii
    }

    c = comma ? "," : ""
    jb_push(jb, jb_ind(ind) + json_esc("vpin") + ": {")
    jb_kv_raw(jb, ind + 1, "bucket_volume", json_num(bucket_vol), 1)
    jb_kv_raw(jb, ind + 1, "window_buckets", json_int(win_b), 1)
    jb_kv_raw(jb, ind + 1, "sigma_dp", json_num(sigma_dp), 1)
    jb_kv_raw(jb, ind + 1, "n_bars_processed", json_int(n), 1)
    jb_kv_raw(jb, ind + 1, "n_buckets_completed", json_int(k), 1)
    jb_kv_raw(jb, ind + 1, "trailing_volume_discarded", json_num(trail), 1)
    jb_kv_raw(jb, ind + 1, "n_vpin_obs", json_int(n_v), 1)
    jb_kv_raw(jb, ind + 1, "mean_vpin", json_num(quadsum(vpins) / n_v), 1)
    jb_kv_raw(jb, ind + 1, "std_vpin",
              json_num((n_v >= 2) ? sqrt(quadvariance(vpins)) : 0.0), 1)
    jb_kv_raw(jb, ind + 1, "min_vpin", json_num(min(vpins)), 1)
    jb_kv_raw(jb, ind + 1, "max_vpin", json_num(max(vpins)), 1)
    jb_kv_raw(jb, ind + 1, "first_vpin", json_num(vpins[1]), 1)
    jb_kv_raw(jb, ind + 1, "last_vpin", json_num(vpins[n_v]), 1)
    jb_kv_raw(jb, ind + 1, "last_cdf_full", json_num(cdf_full[n_v]), 1)
    jb_kv_raw(jb, ind + 1, "last_cdf_expanding", json_num(cdf_exp[n_v]),
              (parity_mode | has_taker))
    if (parity_mode) {
        p_t = t(0.25, z)
        k_t = 0; tr_t = 0.0
        vt = bucket_vpin(volumes[2..n], p_t, bucket_vol, win_b, k_t, tr_t)
        jb_kv_raw(jb, ind + 1, "student_t_df025_mean_vpin",
                  json_num(quadsum(vt) / rows(vt)), 1)
        jb_kv_raw(jb, ind + 1, "student_t_df025_max_vpin",
                  json_num(max(vt)), has_taker)
    }
    if (has_taker) {
        tb = rowmin((taker_buy, volumes))
        bf_ex = (volumes :> 0.0) :* (tb :/ (volumes :+ (volumes :<= 0.0)))
        k_e = 0; tr_e = 0.0
        vex = bucket_vpin(volumes, bf_ex, bucket_vol, win_b, k_e, tr_e)
        jb_kv_raw(jb, ind + 1, "exact_taker_mean_vpin",
                  json_num(quadsum(vex) / rows(vex)), 1)
        jb_kv_raw(jb, ind + 1, "exact_taker_max_vpin",
                  json_num(max(vex)), 0)
    }
    jb_push(jb, jb_ind(ind) + "}" + c)
}

/* -------------------------------------------------------------------------
 * Dataset Dispatch Helpers (reading active Stata dataset into Mata)
 * ------------------------------------------------------------------------- */

void run_parity_mata(struct JsonBuf scalar jb_par, string scalar venue_csv)
{
    string colvector assets
    real colvector highs, lows, closes, volumes, buys, sells, idx_first
    real matrix prices
    string rowvector vnames
    string colvector vnames_col
    real scalar i

    assets = st_isstrvar("asset") ? st_sdata(., "asset") :
             strofreal(st_data(., "asset"))
    highs = st_data(., "high")
    lows = st_data(., "low")
    closes = st_data(., "close")
    volumes = st_data(., "volume")
    buys = st_data(., "buys")
    sells = st_data(., "sells")

    vnames = tokens(venue_csv)
    vnames_col = vnames'
    idx_first = selectindex(assets :== assets[1])
    prices = st_data(idx_first, vnames)

    jb_init(jb_par)
    jb_push(jb_par, "  " + json_esc("parity_metrics") + ": {")
    run_panel_liq(assets, highs, lows, closes, volumes, 1, jb_par, 2, 1)
    run_panel_pin(assets, buys, sells, 1, jb_par, 2, 1)
    run_discovery(prices, vnames_col, 10, 1, jb_par, 2, 0)
    jb_push(jb_par, "  },")
}

void load_scale_mata(string colvector s_assets, real colvector s_highs,
                     real colvector s_lows, real colvector s_closes,
                     real colvector s_volumes)
{
    s_assets = st_isstrvar("asset") ? st_sdata(., "asset") :
               strofreal(st_data(., "asset"))
    s_highs = st_data(., "high")
    s_lows = st_data(., "low")
    s_closes = st_data(., "close")
    s_volumes = st_data(., "volume")
}

void run_hf_mata(struct JsonBuf scalar jb_ds, real scalar has_taker,
                 real scalar io_ms, real scalar comp_ms)
{
    real colvector highs, lows, closes, volumes, taker_buy

    highs = st_data(., "high")
    lows = st_data(., "low")
    closes = st_data(., "close")
    volumes = st_data(., "volume")
    taker_buy = has_taker ? st_data(., "taker_buy_volume") : J(0, 1, 0.0)

    if (jb_ds.n > 0) {
        jb_ds.lines[jb_ds.n] = jb_ds.lines[jb_ds.n] + ","
    }
    jb_push(jb_ds, "    " + json_esc("parity_hf.csv") + ": {")
    jb_kv_raw(jb_ds, 3, "io_ms", json_num(io_ms), 1)
    jb_kv_raw(jb_ds, 3, "compute_ms", json_num(comp_ms), 1)
    jb_push(jb_ds, "      " + json_esc("estimates") + ": {")
    jb_write_single_liq(jb_ds, 4, highs, lows, closes, volumes, 1, 1)
    jb_write_vol_suite(jb_ds, 4, ln(closes), 1, 1)
    jb_write_vpin_suite(jb_ds, 4, closes, volumes, taker_buy, has_taker, 1, 0)
    jb_push(jb_ds, "      }")
    jb_push(jb_ds, "    }")
}

void run_disc_only_mata(struct JsonBuf scalar jb_ds, string scalar venue_csv,
                        real scalar io_ms, real scalar comp_ms)
{
    string rowvector vnames
    real matrix prices

    vnames = tokens(venue_csv)
    prices = st_data(., vnames)
    if (jb_ds.n > 0) {
        jb_ds.lines[jb_ds.n] = jb_ds.lines[jb_ds.n] + ","
    }
    jb_push(jb_ds, "    " + json_esc("parity_discovery.csv") + ": {")
    jb_kv_raw(jb_ds, 3, "io_ms", json_num(io_ms), 1)
    jb_kv_raw(jb_ds, 3, "compute_ms", json_num(comp_ms), 1)
    jb_push(jb_ds, "      " + json_esc("estimates") + ": {")
    run_discovery(prices, vnames', 10, 1, jb_ds, 4, 0)
    jb_push(jb_ds, "      }")
    jb_push(jb_ds, "    }")
}

void assemble_all_json(struct JsonBuf scalar jb_all,
                       struct JsonBuf scalar jb_par,
                       struct JsonBuf scalar jb_scale,
                       struct JsonBuf scalar jb_ds,
                       string scalar stata_ver,
                       real scalar parity_ms,
                       real scalar parity_io_ms,
                       real scalar parity_comp_ms,
                       real scalar scale_ms_med,
                       string scalar scale_runs_json,
                       real scalar scale_io_ms,
                       real scalar scale_n,
                       string scalar scale_note,
                       real scalar total_ms)
{
    real scalar k

    jb_init(jb_all)
    jb_push(jb_all, "{")
    jb_kv_raw(jb_all, 1, "engine", json_esc("StataNow 19.5 SE"), 1)
    jb_kv_raw(jb_all, 1, "stata_version", json_esc(stata_ver), 1)
    jb_kv_raw(jb_all, 1, "parity_ms", json_num(parity_ms), 1)
    jb_kv_raw(jb_all, 1, "parity_io_ms", json_num(parity_io_ms), 1)
    jb_kv_raw(jb_all, 1, "parity_compute_ms", json_num(parity_comp_ms), 1)
    jb_kv_raw(jb_all, 1, "scale_ms_median", json_num(scale_ms_med), 1)
    jb_kv_raw(jb_all, 1, "scale_runs_ms", scale_runs_json, 1)
    jb_kv_raw(jb_all, 1, "scale_io_ms", json_num(scale_io_ms), 1)
    jb_kv_raw(jb_all, 1, "scale_n", json_int(scale_n), 1)
    if (scale_note != "") {
        jb_kv_raw(jb_all, 1, "scale_note", json_esc(scale_note), 1)
    }
    else {
        jb_kv_raw(jb_all, 1, "scale_note", "null", 1)
    }

    for (k = 1; k <= jb_par.n; k++) {
        jb_push(jb_all, jb_par.lines[k])
    }

    jb_push(jb_all, "  " + json_esc("scale_metrics") + ": {")
    for (k = 1; k <= jb_scale.n; k++) {
        jb_push(jb_all, jb_scale.lines[k])
    }
    jb_push(jb_all, "  },")

    if (jb_ds.n > 0) {
        jb_push(jb_all, "  " + json_esc("datasets") + ": {")
        for (k = 1; k <= jb_ds.n; k++) {
            jb_push(jb_all, jb_ds.lines[k])
        }
        jb_push(jb_all, "  },")
    }
    else {
        jb_push(jb_all, "  " + json_esc("datasets") + ": {},")
    }

    jb_kv_raw(jb_all, 1, "total_elapsed_ms", json_num(total_ms), 0)
    jb_push(jb_all, "}")
    st_numscalar("_json_nlines", jb_all.n)
}

void write_json_file(struct JsonBuf scalar jb, string scalar path)
{
    real scalar fh, k
    if (fileexists(path)) {
        unlink(path)
    }
    fh = fopen(path, "w")
    for (k = 1; k <= jb.n; k++) {
        fput(fh, jb.lines[k])
    }
    fclose(fh)
}

end
}

* ---------------------------------------------------------------------------
* 1. Parity Run on benchmarks/data/parity.csv (timed with timer 1)
* ---------------------------------------------------------------------------
display as text "[run] parity.csv (`_data_dir'/parity.csv) ..."
timer on 1
timer on 11
import delimited using "`_data_dir'/parity.csv", clear varnames(1) case(preserve)
timer off 11

* Detect venue columns matching bench_python.py schema rules
local _venue_cols ""
foreach v of varlist _all {
    local _vl = lower("`v'")
    if regexm("`_vl'", "^(venue|mkt_|market_|log_price_)") {
        local _venue_cols "`_venue_cols' `v'"
    }
}
local _venue_cols = strtrim("`_venue_cols'")

timer on 12
mata:
    _jb_par = JsonBuf()
    run_parity_mata(_jb_par, st_local("_venue_cols"))
end
timer off 12
timer off 1

* Optional post-timing cross-check of discovery VECM using built-in Stata vec
if "`_venue_cols'" != "" {
    preserve
    capture confirm string variable asset
    if _rc == 0 {
        local _first_a = asset[1]
        quietly keep if asset == `"`_first_a'"'
    }
    else {
        local _first_a = asset[1]
        quietly keep if asset == `_first_a'
    }
    gen long _t_vec = _n
    quietly tsset _t_vec
    local _veclags = scalar(_vec_best_k) + 1
    local _vecrank = scalar(_vec_n_venues) - 1
    local _cidx = 0
    local _clist ""
    constraint drop _all
    forvalues _r = 1/`_vecrank' {
        local _other = `_r' + 1
        forvalues _c = 1/`=scalar(_vec_n_venues)' {
            local _vname : word `_c' of `_venue_cols'
            local _cidx = `_cidx' + 1
            if `_c' == 1 {
                constraint `_cidx' [_ce`_r']`_vname' = 1
            }
            else if `_c' == `_other' {
                constraint `_cidx' [_ce`_r']`_vname' = -1
            }
            else {
                constraint `_cidx' [_ce`_r']`_vname' = 0
            }
            local _clist "`_clist' `_cidx'"
        }
    }
    capture quietly vec `_venue_cols', lags(`_veclags') rank(`_vecrank') ///
        bconstraints(`_clist') noetable nodots
    constraint drop _all
    restore
}

quietly timer list 1
local _parity_ms = r(t1) * 1000
quietly timer list 11
local _parity_io_ms = r(t11) * 1000
quietly timer list 12
local _parity_comp_ms = r(t12) * 1000
display as text "  parity: io=" %9.2f `_parity_io_ms' " ms | compute=" %9.2f `_parity_comp_ms' " ms | total=" %9.2f `_parity_ms' " ms"

* ---------------------------------------------------------------------------
* 2. Scale Benchmark on benchmarks/data/scale.csv (timed with timer 2)
* ---------------------------------------------------------------------------
display as text "[run] scale.csv (`_data_dir'/scale.csv) ..."
timer on 21
import delimited using "`_data_dir'/scale.csv", clear varnames(1) case(preserve)
timer off 21
quietly timer list 21
local _scale_io_ms = r(t21) * 1000
local _scale_n = _N
local _scale_note ""

mata:
    _s_assets = J(0, 1, "")
    _s_highs = J(0, 1, 0.0)
    _s_lows = J(0, 1, 0.0)
    _s_closes = J(0, 1, 0.0)
    _s_volumes = J(0, 1, 0.0)
    load_scale_mata(_s_assets, _s_highs, _s_lows, _s_closes, _s_volumes)
    _scale_runs = J(0, 1, 0.0)
    _jb_scale = JsonBuf()
    _jb_scale.cap = 0
end

* Run 1 (up to 3 total; cap iterations cleanly only if >15s or >45s total budget)
timer clear 2
timer on 2
mata:
    _jb_scale.cap = 0
    run_panel_liq(_s_assets, _s_highs, _s_lows, _s_closes, _s_volumes, 0, _jb_scale, 2, 0)
end
timer off 2
quietly timer list 2
local _r1_ms = r(t2) * 1000
mata: _scale_runs = _scale_runs \ `_r1_ms'

local _max_runs = 3
if `_r1_ms' > 15000 {
    local _max_runs = 1
    local _scale_note "Capped to 1 iteration because run 1 exceeded 15000 ms (60s timeout guard)"
}

if `_max_runs' > 1 {
    forvalues _ri = 2/`_max_runs' {
        timer off 99
        quietly timer list 99
        local _el_s = r(t99)
        timer on 99
        if `_el_s' > 45 {
            local _scale_note "Capped iterations at `=`_ri' - 1' to stay under 60s timeout"
            continue, break
        }
        timer clear 2
        timer on 2
        mata: _jb_scale.cap = 0
        mata: run_panel_liq(_s_assets, _s_highs, _s_lows, _s_closes, _s_volumes, 0, _jb_scale, 2, 0)
        timer off 2
        quietly timer list 2
        local _ri_ms = r(t2) * 1000
        mata: _scale_runs = _scale_runs \ `_ri_ms'
    }
}

* Populate scale_metrics JSON summary once from full 500,000-row run
mata:
    jb_init(_jb_scale)
    run_panel_liq(_s_assets, _s_highs, _s_lows, _s_closes, _s_volumes, 0, _jb_scale, 2, 0)
    _scale_med_ms = ms_median(_scale_runs)
    st_numscalar("_sc_med_ms", _scale_med_ms)
    st_local("_sc_runs_json", json_vec_num(_scale_runs))
    /* Free 500k vectors */
    _s_assets = J(0, 1, "")
    _s_highs = J(0, 1, 0.0)
    _s_lows = J(0, 1, 0.0)
    _s_closes = J(0, 1, 0.0)
    _s_volumes = J(0, 1, 0.0)
end
local _scale_ms_median = scalar(_sc_med_ms)
display as text "  scale (n=`_scale_n'): io=" %9.2f `_scale_io_ms' " ms | median_compute=" %9.2f `_scale_ms_median' " ms"

* ---------------------------------------------------------------------------
* 3. Optional Parity Cross-Checks on Real HF & Discovery CSVs (if < 48s)
* ---------------------------------------------------------------------------
mata:
    _jb_ds = JsonBuf()
    jb_init(_jb_ds)
end

local _has_hf = 0
local _has_disc = 0
capture confirm file "`_data_dir'/parity_hf.csv"
if _rc == 0 local _has_hf = 1
capture confirm file "`_data_dir'/parity_discovery.csv"
if _rc == 0 local _has_disc = 1

timer off 99
quietly timer list 99
local _el_now = r(t99)
timer on 99

if `_has_hf' == 1 & `_el_now' < 48 {
    display as text "[run] parity_hf.csv (`_data_dir'/parity_hf.csv) ..."
    timer clear 31
    timer on 31
    import delimited using "`_data_dir'/parity_hf.csv", clear varnames(1) case(preserve)
    timer off 31
    quietly timer list 31
    local _hf_io_ms = r(t31) * 1000

    local _has_tb = 0
    capture confirm variable taker_buy_volume
    if _rc == 0 local _has_tb = 1

    timer clear 32
    timer on 32
    mata: _hf_comp_line = _jb_ds.n + 3
    mata: run_hf_mata(_jb_ds, `_has_tb', `_hf_io_ms', 0.0)
    timer off 32
    quietly timer list 32
    local _hf_comp_ms = r(t32) * 1000
    mata: _jb_ds.lines[_hf_comp_line] = "      " + json_esc("compute_ms") + ": " + json_num(`_hf_comp_ms') + ","
    display as text "  parity_hf: io=" %9.2f `_hf_io_ms' " ms | compute=" %9.2f `_hf_comp_ms' " ms"
}

timer off 99
quietly timer list 99
local _el_now = r(t99)
timer on 99

if `_has_disc' == 1 & `_el_now' < 52 {
    display as text "[run] parity_discovery.csv (`_data_dir'/parity_discovery.csv) ..."
    timer clear 41
    timer on 41
    import delimited using "`_data_dir'/parity_discovery.csv", clear varnames(1) case(preserve)
    timer off 41
    quietly timer list 41
    local _dc_io_ms = r(t41) * 1000

    local _dc_vcols ""
    foreach v of varlist _all {
        local _vl = lower("`v'")
        if regexm("`_vl'", "^(venue|mkt_|market_|log_price_)") {
            local _dc_vcols "`_dc_vcols' `v'"
        }
    }
    local _dc_vcols = strtrim("`_dc_vcols'")

    timer clear 42
    timer on 42
    mata: _dc_comp_line = _jb_ds.n + 3
    mata: run_disc_only_mata(_jb_ds, st_local("_dc_vcols"), `_dc_io_ms', 0.0)
    timer off 42
    quietly timer list 42
    local _dc_comp_ms = r(t42) * 1000
    mata: _jb_ds.lines[_dc_comp_line] = "      " + json_esc("compute_ms") + ": " + json_num(`_dc_comp_ms') + ","
    display as text "  parity_discovery: io=" %9.2f `_dc_io_ms' " ms | compute=" %9.2f `_dc_comp_ms' " ms"
}

timer off 99
quietly timer list 99
local _total_ms = r(t99) * 1000

* ---------------------------------------------------------------------------
* 4. Assemble and Write Clean Valid JSON directly from Mata (macro-safe)
* ---------------------------------------------------------------------------
mata:
    _jb_all = JsonBuf()
    assemble_all_json(_jb_all, _jb_par, _jb_scale, _jb_ds,
        "`=c(stata_version)'", `_parity_ms', `_parity_io_ms', `_parity_comp_ms',
        `_scale_ms_median', st_local("_sc_runs_json"), `_scale_io_ms',
        `_scale_n', st_local("_scale_note"), `_total_ms')
    write_json_file(_jb_all, st_local("_out_json"))
end

display as text "Wrote `_out_json' (total elapsed: " %9.2f `_total_ms' " ms)"
exit, clear
