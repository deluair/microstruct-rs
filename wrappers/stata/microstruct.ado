*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `microstruct` CLI engine
*!
*! Marshals active Stata variables to a temporary CSV via `export delimited`,
*! invokes the compiled `microstruct` binary (crate `microstruct-cli`) via
*! `shell`, parses JSON natively in built-in Mata (zero SSC dependencies), and
*! stores all results in `e()` estimation results AND mirrors scalars into `r()`.
*!
*! Syntax:
*!   microstruct pin buys sells [if] [in] [, SYMmetric NOSE THReads(integer 0) BIN(string)]
*!   microstruct vpin open high low close volume [if] [in] [, TAKERbuy(varname)
*!       BUCKetvol(real -1) WINdow(integer 50) DF(real -1) MODE(string)
*!       OPENtoclose THReads(integer 0) BIN(string)]
*!   microstruct liquidity open high low close volume [if] [in] [, PANEL(varname)
*!       DATE(varname) OVERnight(string) SAVing(string) REPlace THReads(integer 0) BIN(string)]
*!   microstruct discovery varlist [if] [in] [, LAGs(integer -1) AIC(integer -1)
*!       BIC(integer -1) HQIC(integer -1) NOINTercept MLEdof THReads(integer 0) BIN(string)]
*!   microstruct volatility close [if] [in] [, KERnel(string) BANDwidth(real -1)
*!       JITter(integer -1) THReads(integer 0) BIN(string)]
*!   microstruct demo [, THReads(integer 0) BIN(string)]
*!
*! Binary resolution order:
*!   1. bin("...") option
*!   2. MICROSTRUCT_BIN environment variable
*!   3. $CARGO_TARGET_DIR/{release,debug}/microstruct[.exe]
*!   4. Local/repo-relative target/{release,debug}/microstruct[.exe]
*!   5. `microstruct` on system PATH

program define microstruct, eclass
    version 15.0

    gettoken subcmd 0 : 0, parse(" ,")
    local subcmd = lower(strtrim("`subcmd'"))

    if "`subcmd'" == "" | "`subcmd'" == "help" {
        display as text "microstruct 0.1.0 -- Pure base-Rust market microstructure econometrics"
        display as text "Subcommands: pin | vpin | liquidity | discovery | volatility | demo"
        display as text "Example:     microstruct pin buys sells, threads(4)"
        display as text "             microstruct liquidity open high low close volume, panel(asset)"
        display as text "             microstruct discovery lp_nyse lp_nasdaq lp_bats, bic(5)"
        display as text "             microstruct volatility close, kernel(parzen)"
        exit 0
    }

    if "`subcmd'" == "pin" {
        _ms_pin `0'
    }
    else if "`subcmd'" == "vpin" {
        _ms_vpin `0'
    }
    else if "`subcmd'" == "liquidity" {
        _ms_liquidity `0'
    }
    else if "`subcmd'" == "discovery" {
        _ms_discovery `0'
    }
    else if "`subcmd'" == "volatility" {
        _ms_volatility `0'
    }
    else if "`subcmd'" == "demo" {
        _ms_demo `0'
    }
    else {
        display as error "unknown microstruct subcommand '`subcmd''"
        display as error "valid subcommands: pin, vpin, liquidity, discovery, volatility, demo"
        exit 198
    }

    * Mirror all e() numeric scalars into r() so both e(...) and r(...) work
    _ms_mirror_r
end

* ===========================================================================
* Internal Helpers: Binary Resolution, Shell Runner, and r() Mirroring
* ===========================================================================

program define _ms_resolve_bin, sclass
    version 15.0
    args userbin

    local ext ""
    if "`c(os)'" == "Windows" {
        local ext ".exe"
    }

    if `"`userbin'"' != "" {
        sreturn local bin `"`userbin'"'
        exit 0
    }

    local envbin : env MICROSTRUCT_BIN
    if `"`envbin'"' != "" {
        capture confirm file `"`envbin'"'
        if _rc == 0 {
            sreturn local bin `"`envbin'"'
            exit 0
        }
        display as error `"MICROSTRUCT_BIN not found: `envbin'"'
        exit 601
    }

    local tdir : env CARGO_TARGET_DIR
    if `"`tdir'"' != "" {
        foreach prof in release debug {
            foreach nm in microstruct microstruct-cli {
                local cand `"`tdir'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    sreturn local bin `"`cand'"'
                    exit 0
                }
            }
        }
    }

    foreach root in "." ".." "../.." {
        foreach prof in release debug {
            foreach nm in microstruct microstruct-cli {
                local cand `"`root'/target/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    sreturn local bin `"`cand'"'
                    exit 0
                }
            }
        }
    }

    * Fallback to PATH lookup
    sreturn local bin `"microstruct`ext'"'
end

program define _ms_exec
    version 15.0
    args msbin subcmd cli_args outjson errlog

    capture erase `"`outjson'"'
    capture erase `"`errlog'"'

    if "`c(os)'" == "Windows" {
        quietly shell call "`msbin'" `subcmd' `cli_args' --output "`outjson'" 2>"`errlog'"
    }
    else {
        quietly shell "`msbin'" `subcmd' `cli_args' --output "`outjson'" 2>"`errlog'"
    }

    capture confirm file `"`outjson'"'
    if _rc != 0 {
        display as error "microstruct `subcmd' failed (no JSON output produced)."
        capture confirm file `"`errlog'"'
        if _rc == 0 {
            mata: _ms_print_errfile(st_local("errlog"))
        }
        display as error "Verify that `msbin' is built (`cargo build --release`) or pass bin(...)."
        exit 601
    }
end

program define _ms_mirror_r, rclass
    version 15.0
    local escs : e(scalars)
    foreach nm of local escs {
        return scalar `nm' = e(`nm')
    }
    local sub "`e(subcmd)'"
    return local cmd "microstruct"
    return local subcmd "`sub'"
end

* ===========================================================================
* 1. PIN MLE: EKOP (1996) / Yan & Zhang (2012)
* ===========================================================================

program define _ms_pin, eclass
    version 15.0
    syntax varlist(min=2 max=2 numeric) [if] [in] [, ///
        SYMmetric NOSE THReads(integer 0) BIN(string)]

    marksample touse
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    tokenize `varlist'
    local bvar `1'
    local svar `2'

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile incsv outjson errlog
    preserve
        quietly keep if `touse'
        tempvar _b _s
        quietly gen double `_b' = `bvar'
        quietly gen double `_s' = `svar'
        quietly keep `_b' `_s'
        quietly order `_b' `_s'
        rename `_b' buys
        rename `_s' sells
        quietly export delimited using `"`incsv'"', replace
    restore

    local cli_args `"--input "`incsv'" --threads `threads'"'
    if "`symmetric'" != "" {
        local cli_args `"`cli_args' --symmetric"'
    }
    if "`nose'" != "" {
        local cli_args `"`cli_args' --no-se"'
    }

    _ms_exec `"`msbin'"' "pin" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    tempname b V
    local has_v 0
    mata: _ms_extract_pin_bv(st_local("outjson"), st_local("b"), st_local("V"), "has_v")

    ereturn clear
    if `has_v' == 1 {
        ereturn post `b' `V'
    }
    else {
        ereturn post `b'
    }

    mata: _ms_load_pin(st_local("outjson"))
    ereturn local cmd "microstruct"
    ereturn local subcmd "pin"
    ereturn local depvar "`bvar' `svar'"

    display as text _n "EKOP (1996) / Yan-Zhang (2012) PIN Maximum Likelihood (microstruct-rs)"
    display as text "{hline 66}"
    display as text "PIN            = " as result %10.6f e(pin) ///
            as text "   (SE = " as result %9.6f e(se_pin) as text ")"
    display as text "alpha          = " as result %10.6f e(alpha) ///
            as text "   delta   = " as result %10.6f e(delta)
    display as text "mu             = " as result %10.2f e(mu) ///
            as text "   eps_b   = " as result %10.2f e(eps_b) ///
            as text "   eps_s = " as result %10.2f e(eps_s)
    display as text "Log-likelihood = " as result %12.4f e(ll) ///
            as text "   AIC = " as result %10.2f e(aic) ///
            as text "   BIC = " as result %10.2f e(bic)
    display as text "Days (N)       = " as result %10.0f e(N) ///
            as text "   Boundary = " as result %1.0f e(at_boundary) ///
            as text "   Time = " as result %7.2f e(elapsed_ms) as text " ms"
    display as text "{hline 66}"
end

* ===========================================================================
* 2. VPIN: Easley, Lopez de Prado & O'Hara (2012)
* ===========================================================================

program define _ms_vpin, eclass
    version 15.0
    syntax varlist(min=5 max=5 numeric) [if] [in] [, ///
        TAKERbuy(varname numeric) BUCKetvol(real -1) WINdow(integer 50) ///
        DF(real -1) MODE(string) OPENtoclose THReads(integer 0) BIN(string)]

    marksample touse
    if "`takerbuy'" != "" {
        markout `touse' `takerbuy'
    }
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    tokenize `varlist'
    local ovar `1'
    local hvar `2'
    local lvar `3'
    local cvar `4'
    local vvar `5'

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile incsv outjson errlog
    preserve
        quietly keep if `touse'
        tempvar _ts _o _h _l _c _v _tb
        quietly gen long   `_ts' = _n
        quietly gen double `_o'  = `ovar'
        quietly gen double `_h'  = `hvar'
        quietly gen double `_l'  = `lvar'
        quietly gen double `_c'  = `cvar'
        quietly gen double `_v'  = `vvar'
        if "`takerbuy'" != "" {
            quietly gen double `_tb' = `takerbuy'
            quietly keep `_ts' `_o' `_h' `_l' `_c' `_v' `_tb'
            quietly order `_ts' `_o' `_h' `_l' `_c' `_v' `_tb'
            rename `_tb' taker_buy_volume
        }
        else {
            quietly keep `_ts' `_o' `_h' `_l' `_c' `_v'
            quietly order `_ts' `_o' `_h' `_l' `_c' `_v'
        }
        rename `_ts' timestamp
        rename `_o'  open
        rename `_h'  high
        rename `_l'  low
        rename `_c'  close
        rename `_v'  volume
        quietly export delimited using `"`incsv'"', replace
    restore

    local cli_args `"--input "`incsv'" --window `window' --threads `threads'"'
    if `bucketvol' > 0 {
        local bv_str : display %21.15g `bucketvol'
        local bv_str = strtrim("`bv_str'")
        local cli_args `"`cli_args' --bucket-volume `bv_str'"'
    }
    if `df' > 0 {
        local df_str : display %21.15g `df'
        local df_str = strtrim("`df_str'")
        local cli_args `"`cli_args' --df `df_str'"'
    }
    if "`mode'" != "" {
        local cli_args `"`cli_args' --mode `mode'"'
    }
    if "`opentoclose'" != "" {
        local cli_args `"`cli_args' --open-to-close"'
    }

    _ms_exec `"`msbin'"' "vpin" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    ereturn clear
    mata: _ms_load_vpin(st_local("outjson"))
    ereturn local cmd "microstruct"
    ereturn local subcmd "vpin"

    display as text _n "ELO (2012) VPIN Order-Flow Toxicity (microstruct-rs)"
    display as text "{hline 66}"
    display as text "Mean VPIN      = " as result %10.6f e(mean_vpin) ///
            as text "   SD = " as result %9.6f e(std_vpin)
    display as text "Min / Max VPIN = " as result %10.6f e(min_vpin) ///
            as text " / " as result %9.6f e(max_vpin)
    display as text "Last VPIN      = " as result %10.6f e(last_vpin) ///
            as text "   CDF (full/exp) = " as result %6.4f e(last_cdf_full) ///
            as text " / " as result %6.4f e(last_cdf_expanding)
    display as text "Buckets        = " as result %10.0f e(n_buckets) ///
            as text "   VPIN obs = " as result %8.0f e(n_vpin_obs) ///
            as text "   Time = " as result %7.2f e(elapsed_ms) as text " ms"
    display as text "{hline 66}"
end

* ===========================================================================
* 3. Liquidity Spreads: Roll, Corwin-Schultz, Abdi-Ranaldo & Amihud
* ===========================================================================

program define _ms_liquidity, eclass
    version 15.0
    syntax varlist(min=5 max=5 numeric) [if] [in] [, ///
        PANEL(varname) DATE(varname) OVERnight(string) SAVing(string) ///
        REPlace THReads(integer 0) BIN(string)]

    marksample touse
    if "`panel'" != "" {
        markout `touse' `panel', strok
    }
    if "`date'" != "" {
        markout `touse' `date', strok
    }
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    tokenize `varlist'
    local ovar `1'
    local hvar `2'
    local lvar `3'
    local cvar `4'
    local vvar `5'

    if "`overnight'" == "" {
        local overnight "additive"
    }

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile incsv outjson errlog
    preserve
        quietly keep if `touse'
        tempvar _o _h _l _c _v _ts _as
        quietly gen double `_o' = `ovar'
        quietly gen double `_h' = `hvar'
        quietly gen double `_l' = `lvar'
        quietly gen double `_c' = `cvar'
        quietly gen double `_v' = `vvar'
        if "`date'" != "" {
            quietly clonevar `_ts' = `date'
        }
        else {
            quietly gen long `_ts' = _n
        }

        if "`panel'" != "" {
            quietly clonevar `_as' = `panel'
            quietly keep `_as' `_ts' `_o' `_h' `_l' `_c' `_v'
            quietly order `_as' `_ts' `_o' `_h' `_l' `_c' `_v'
            rename `_as' asset
            rename `_ts' date
        }
        else {
            quietly keep `_ts' `_o' `_h' `_l' `_c' `_v'
            quietly order `_ts' `_o' `_h' `_l' `_c' `_v'
            rename `_ts' timestamp
        }
        rename `_o' open
        rename `_h' high
        rename `_l' low
        rename `_c' close
        rename `_v' volume
        quietly export delimited using `"`incsv'"', replace
    restore

    local cli_args `"--input "`incsv'" --overnight `overnight' --threads `threads'"'
    if "`panel'" != "" {
        local cli_args `"`cli_args' --panel"'
    }

    _ms_exec `"`msbin'"' "liquidity" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    ereturn clear
    if "`panel'" != "" {
        if `"`saving'"' != "" & "`replace'" == "" {
            capture confirm file `"`saving'"'
            if _rc == 0 {
                display as error `"file `saving' already exists; specify replace option"'
                exit 602
            }
        }
        if `"`saving'"' != "" & "`replace'" != "" {
            capture erase `"`saving'"'
        }
        mata: _ms_load_liquidity_panel(st_local("outjson"), st_local("saving"))
        ereturn local cmd "microstruct"
        ereturn local subcmd "liquidity_panel"
        ereturn local overnight "`overnight'"
        if `"`saving'"' != "" {
            ereturn local saving `"`saving'"'
        }

        display as text _n "Panel Liquidity Spreads (microstruct-rs, overnight=`overnight')"
        display as text "{hline 66}"
        display as text "Assets                  = " as result %10.0f e(n_assets) ///
                as text "   Total obs = " as result %10.0f e(N)
        display as text "Mean Roll (1984)        = " as result %12.6f e(roll_mean)
        display as text "Mean Corwin-Schultz     = " as result %12.6f e(cs_mean)
        display as text "Mean Abdi-Ranaldo (2d)  = " as result %12.6f e(ar_two_day_mean)
        display as text "Mean Abdi-Ranaldo (pool)= " as result %12.6f e(ar_pooled_mean)
        display as text "Mean Amihud ILLIQ       = " as result %12.6g e(amihud_mean)
        display as text "{hline 66}"
    }
    else {
        mata: _ms_load_liquidity_single(st_local("outjson"))
        ereturn local cmd "microstruct"
        ereturn local subcmd "liquidity"
        ereturn local overnight "`overnight'"

        display as text _n "Low-Frequency Liquidity Spreads (microstruct-rs, overnight=`overnight')"
        display as text "{hline 66}"
        display as text "Roll (1984) spread      = " as result %12.6f e(roll_spread) ///
                as text "   Harris signed = " as result %10.6f e(roll_harris)
        display as text "Corwin-Schultz (2012)   = " as result %12.6f e(cs_spread) ///
                as text "   CS volatility = " as result %10.6f e(cs_vol)
        display as text "Abdi-Ranaldo (2017) 2d  = " as result %12.6f e(ar_two_day) ///
                as text "   Pooled        = " as result %10.6f e(ar_pooled)
        display as text "Amihud (2002) ILLIQ     = " as result %12.6g e(amihud_illiq) ///
                as text "   Median        = " as result %10.6g e(amihud_median)
        display as text "Observations (N)        = " as result %10.0f e(N) ///
                as text "   Time          = " as result %7.2f e(elapsed_ms) as text " ms"
        display as text "{hline 66}"
    }
end

* ===========================================================================
* 4. Price Discovery: Hasbrouck (1995), Gonzalo-Granger (1995), Lien-Shrestha
* ===========================================================================

program define _ms_discovery, eclass
    version 15.0
    syntax varlist(min=2 numeric) [if] [in] [, ///
        LAGs(integer -1) AIC(integer -1) BIC(integer -1) HQIC(integer -1) ///
        NOINTercept MLEdof THReads(integer 0) BIN(string)]

    local nlag = (`lags' >= 0) + (`aic' >= 0) + (`bic' >= 0) + (`hqic' >= 0)
    if `nlag' > 1 {
        display as error "specify at most one of lags(), aic(), bic(), or hqic()"
        exit 198
    }

    marksample touse
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile incsv outjson errlog
    preserve
        quietly keep if `touse'
        tempvar _ts
        quietly gen long `_ts' = _n
        quietly keep `_ts' `varlist'
        quietly order `_ts' `varlist'
        quietly export delimited using `"`incsv'"', replace
    restore

    local cli_args `"--input "`incsv'" --threads `threads'"'
    if `lags' >= 0 {
        local cli_args `"`cli_args' --lags `lags'"'
    }
    else if `aic' >= 0 {
        local cli_args `"`cli_args' --aic `aic'"'
    }
    else if `bic' >= 0 {
        local cli_args `"`cli_args' --bic `bic'"'
    }
    else if `hqic' >= 0 {
        local cli_args `"`cli_args' --hqic `hqic'"'
    }
    if "`nointercept'" != "" {
        local cli_args `"`cli_args' --no-intercept"'
    }
    if "`mledof'" != "" {
        local cli_args `"`cli_args' --mle-dof"'
    }

    _ms_exec `"`msbin'"' "discovery" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    ereturn clear
    mata: _ms_load_discovery(st_local("outjson"))
    ereturn local cmd "microstruct"
    ereturn local subcmd "discovery"
    ereturn local venues "`varlist'"

    display as text _n "Multi-Market VECM Price Discovery (microstruct-rs)"
    display as text "{hline 72}"
    display as text "Venues = " as result %3.0f e(n_venues) ///
            as text "  Lags = " as result %3.0f e(lags) ///
            as text "  T_eff = " as result %8.0f e(t_eff) ///
            as text "  Perms = " as result %5.0f e(n_perms) ///
            as text "  Time = " as result %6.2f e(elapsed_ms) as text " ms"
    display as text "AIC = " as result %10.4f e(aic) ///
            as text "   BIC = " as result %10.4f e(bic) ///
            as text "   HQIC = " as result %10.4f e(hqic)
    display as text "{hline 72}"
    matrix list e(shares), noheader format(%9.4f)
end

* ===========================================================================
* 5. High-Frequency Volatility: BNHLS Parzen Realized Kernel & Bipower Var
* ===========================================================================

program define _ms_volatility, eclass
    version 15.0
    syntax varname(numeric) [if] [in] [, ///
        KERnel(string) BANDwidth(real -1) JITter(integer -1) ///
        THReads(integer 0) BIN(string)]

    marksample touse
    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    if "`kernel'" == "" {
        local kernel "parzen"
    }

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile incsv outjson errlog
    preserve
        quietly keep if `touse'
        tempvar _ts _o _h _l _c _v
        quietly gen long   `_ts' = _n
        quietly gen double `_c'  = `varlist'
        quietly gen double `_o'  = `_c'
        quietly gen double `_h'  = `_c'
        quietly gen double `_l'  = `_c'
        quietly gen double `_v'  = 1.0
        quietly keep `_ts' `_o' `_h' `_l' `_c' `_v'
        quietly order `_ts' `_o' `_h' `_l' `_c' `_v'
        rename `_ts' timestamp
        rename `_o'  open
        rename `_h'  high
        rename `_l'  low
        rename `_c'  close
        rename `_v'  volume
        quietly export delimited using `"`incsv'"', replace
    restore

    local cli_args `"--input "`incsv'" --kernel `kernel' --threads `threads'"'
    if `bandwidth' >= 0 {
        local bw_str : display %21.15g `bandwidth'
        local bw_str = strtrim("`bw_str'")
        local cli_args `"`cli_args' --bandwidth `bw_str'"'
    }
    if `jitter' >= 0 {
        local cli_args `"`cli_args' --jitter `jitter'"'
    }

    _ms_exec `"`msbin'"' "volatility" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    ereturn clear
    mata: _ms_load_volatility(st_local("outjson"))
    ereturn local cmd "microstruct"
    ereturn local subcmd "volatility"
    ereturn local kernel "`kernel'"

    display as text _n "Realized Kernel & Bipower Variation (microstruct-rs, kernel=`kernel')"
    display as text "{hline 66}"
    display as text "Realized Variance (RV)  = " as result %14.6e e(rv)
    display as text "Realized Kernel (RK)    = " as result %14.6e e(rk) ///
            as text "   H = " as result %8.2f e(bandwidth)
    display as text "Bipower Variation (BV)  = " as result %14.6e e(bv) ///
            as text "   Staggered = " as result %12.6e e(staggered_bv)
    display as text "Jump / Cont. Variation  = " as result %14.6e e(jump_var) ///
            as text " / " as result %12.6e e(cont_var)
    display as text "BNS Jump Z_ratio        = " as result %10.4f e(z_ratio) ///
            as text "   p-value   = " as result %12.6e e(p_ratio)
    display as text "Returns (N)             = " as result %10.0f e(N) ///
            as text "   Time      = " as result %7.2f e(elapsed_ms) as text " ms"
    display as text "{hline 66}"
end

* ===========================================================================
* 6. Synthetic Demo (all 5 estimator families)
* ===========================================================================

program define _ms_demo, eclass
    version 15.0
    syntax [, THReads(integer 0) BIN(string)]

    _ms_resolve_bin `"`bin'"'
    local msbin `"`s(bin)'"'

    tempfile outjson errlog
    local cli_args `"--json --threads `threads'"'
    _ms_exec `"`msbin'"' "demo" `"`cli_args'"' `"`outjson'"' `"`errlog'"'

    ereturn clear
    mata: _ms_load_demo(st_local("outjson"))
    ereturn local cmd "microstruct"
    ereturn local subcmd "demo"

    display as text _n "microstruct-rs Built-in Synthetic Demo"
    display as text "{hline 66}"
    display as text "PIN MLE         = " as result %10.6f e(pin) ///
            as text "   (SE = " as result %9.6f e(se_pin) as text ")"
    display as text "VPIN (Normal)   = " as result %10.6f e(mean_vpin)
    display as text "Parzen RK / BV  = " as result %12.6e e(rk) ///
            as text " / " as result %12.6e e(bv)
    display as text "Total elapsed   = " as result %8.2f e(elapsed_ms) as text " ms"
    display as text "{hline 66}"
end

* ===========================================================================
* Built-in Pure Mata RFC-8259 JSON Parsers (Zero SSC Dependencies)
* ===========================================================================

version 15.0
mata:

string scalar _ms_read_all(string scalar path)
{
    real scalar fh
    string scalar content, chunk
    fh = fopen(path, "r")
    content = ""
    while (1) {
        chunk = fread(fh, 32768)
        if (rows(chunk) == 0) break
        content = content + chunk
    }
    fclose(fh)
    return(content)
}

void _ms_print_errfile(string scalar path)
{
    string scalar txt
    txt = strtrim(_ms_read_all(path))
    if (strlen(txt) > 0) {
        errprintf("%s\n", txt)
    }
}

void _ms_skip_ws(string scalar s, real scalar pos, real scalar n)
{
    string scalar ch
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            pos = pos + 1
        }
        else {
            break
        }
    }
}

string scalar _ms_parse_str(string scalar s, real scalar pos, real scalar n)
{
    string scalar out, ch, esc
    _ms_skip_ws(s, pos, n)
    if (pos > n | substr(s, pos, 1) != char(34)) {
        _error(3498, "microstruct JSON parse error: expected quote")
    }
    pos = pos + 1
    out = ""
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == char(34)) {
            pos = pos + 1
            return(out)
        }
        if (ch == char(92)) {
            pos = pos + 1
            if (pos > n) _error(3498, "microstruct JSON parse error: unterminated escape")
            esc = substr(s, pos, 1)
            if (esc == char(34)) out = out + char(34)
            else if (esc == char(92)) out = out + char(92)
            else if (esc == "/") out = out + "/"
            else if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") pos = pos + 4
            else out = out + esc
            pos = pos + 1
        }
        else {
            out = out + ch
            pos = pos + 1
        }
    }
    _error(3498, "microstruct JSON parse error: unterminated string")
    return(out)
}

real scalar _ms_parse_scalar(string scalar s, real scalar pos, real scalar n)
{
    real scalar start
    string scalar ch, tok
    _ms_skip_ws(s, pos, n)
    if (pos > n) _error(3498, "microstruct JSON parse error: unexpected EOF")
    ch = substr(s, pos, 1)
    if (ch == "n") {
        pos = pos + 4
        return(.)
    }
    if (ch == "t") {
        pos = pos + 4
        return(1)
    }
    if (ch == "f") {
        pos = pos + 5
        return(0)
    }
    start = pos
    while (pos <= n) {
        ch = substr(s, pos, 1)
        if ((ch >= "0" & ch <= "9") | ch == "-" | ch == "+" | ch == "." | ch == "e" | ch == "E") {
            pos = pos + 1
        }
        else {
            break
        }
    }
    tok = substr(s, start, pos - start)
    return(strtoreal(tok))
}

real rowvector _ms_parse_num_vec(string scalar s, real scalar pos, real scalar n)
{
    real rowvector vec
    string scalar ch
    _ms_skip_ws(s, pos, n)
    if (pos <= n & substr(s, pos, 1) == "n") {
        pos = pos + 4
        return(J(1, 0, .))
    }
    if (pos > n | substr(s, pos, 1) != "[") {
        _error(3498, "microstruct JSON parse error: expected '['")
    }
    pos = pos + 1
    _ms_skip_ws(s, pos, n)
    vec = J(1, 0, .)
    if (pos <= n & substr(s, pos, 1) == "]") {
        pos = pos + 1
        return(vec)
    }
    while (pos <= n) {
        vec = (vec, _ms_parse_scalar(s, pos, n))
        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") {
            pos = pos + 1
        }
        else if (ch == "]") {
            pos = pos + 1
            break
        }
        else {
            _error(3498, "microstruct JSON parse error: expected ',' or ']'")
        }
    }
    return(vec)
}

void _ms_skip_val(string scalar s, real scalar pos, real scalar n)
{
    string scalar ch
    _ms_skip_ws(s, pos, n)
    if (pos > n) return
    ch = substr(s, pos, 1)
    if (ch == char(34)) {
        (void) _ms_parse_str(s, pos, n)
        return
    }
    if (ch == "{") {
        pos = pos + 1
        _ms_skip_ws(s, pos, n)
        if (pos <= n & substr(s, pos, 1) == "}") {
            pos = pos + 1
            return
        }
        while (pos <= n) {
            (void) _ms_parse_str(s, pos, n)
            _ms_skip_ws(s, pos, n)
            pos = pos + 1
            _ms_skip_val(s, pos, n)
            _ms_skip_ws(s, pos, n)
            ch = substr(s, pos, 1)
            if (ch == ",") pos = pos + 1
            else if (ch == "}") {
                pos = pos + 1
                return
            }
            else _error(3498, "microstruct JSON parse error in object")
        }
        return
    }
    if (ch == "[") {
        pos = pos + 1
        _ms_skip_ws(s, pos, n)
        if (pos <= n & substr(s, pos, 1) == "]") {
            pos = pos + 1
            return
        }
        while (pos <= n) {
            _ms_skip_val(s, pos, n)
            _ms_skip_ws(s, pos, n)
            ch = substr(s, pos, 1)
            if (ch == ",") pos = pos + 1
            else if (ch == "]") {
                pos = pos + 1
                return
            }
            else _error(3498, "microstruct JSON parse error in array")
        }
        return
    }
    (void) _ms_parse_scalar(s, pos, n)
}

string scalar _ms_clean_stripe(string scalar raw)
{
    real scalar i, len
    string scalar out, ch
    out = ""
    len = strlen(raw)
    for (i = 1; i <= len; i++) {
        ch = substr(raw, i, 1)
        if ((ch >= "a" & ch <= "z") | (ch >= "A" & ch <= "Z") | (ch >= "0" & ch <= "9") | ch == "_") {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (strlen(out) == 0) out = "v"
    ch = substr(out, 1, 1)
    if (ch >= "0" & ch <= "9") out = "v_" + out
    if (strlen(out) > 32) out = substr(out, 1, 32)
    return(out)
}

void _ms_expect_char(string scalar s, real scalar pos, real scalar n, string scalar expected)
{
    _ms_skip_ws(s, pos, n)
    if (pos > n | substr(s, pos, 1) != expected) {
        _error(3498, "microstruct JSON parse error: unexpected token")
    }
    pos = pos + 1
}

void _ms_extract_pin_bv(string scalar path, string scalar bname, string scalar vname, string scalar has_v_loc)
{
    string scalar s, key, ch
    real scalar pos, n, alpha, delta, mu, eps_b, eps_s
    real rowvector se, bvec
    real matrix vmat
    string matrix stripe

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1
    alpha = . ; delta = . ; mu = . ; eps_b = . ; eps_s = .
    se = J(1, 0, .)

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "alpha") alpha = _ms_parse_scalar(s, pos, n)
        else if (key == "delta") delta = _ms_parse_scalar(s, pos, n)
        else if (key == "mu") mu = _ms_parse_scalar(s, pos, n)
        else if (key == "eps_b") eps_b = _ms_parse_scalar(s, pos, n)
        else if (key == "eps_s") eps_s = _ms_parse_scalar(s, pos, n)
        else if (key == "se_params") se = _ms_parse_num_vec(s, pos, n)
        else _ms_skip_val(s, pos, n)

        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in PIN object")
    }

    bvec = (alpha, delta, mu, eps_b, eps_s)
    stripe = (J(5, 1, ""), ("alpha" \ "delta" \ "mu" \ "eps_b" \ "eps_s"))
    st_matrix(bname, bvec)
    st_matrixcolstripe(bname, stripe)

    if (cols(se) == 5 & missing(se) == 0 & all(se :> 0)) {
        vmat = diag(se :^ 2)
        st_matrix(vname, vmat)
        st_matrixrowstripe(vname, stripe)
        st_matrixcolstripe(vname, stripe)
        st_local(has_v_loc, "1")
    }
    else {
        st_local(has_v_loc, "0")
    }
}

void _ms_load_pin(string scalar path)
{
    string scalar s, key, ch
    real scalar pos, n, val
    real rowvector se
    string matrix stripe

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "se_params") {
            se = _ms_parse_num_vec(s, pos, n)
            if (cols(se) == 5) {
                stripe = (J(5, 1, ""), ("alpha" \ "delta" \ "mu" \ "eps_b" \ "eps_s"))
                st_matrix("e(se_params)", se)
                st_matrixcolstripe("e(se_params)", stripe)
            }
        }
        else if (key == "pin" | key == "se_pin" | key == "alpha" | key == "delta" |
                 key == "mu" | key == "eps_b" | key == "eps_s" | key == "log_likelihood" |
                 key == "kernel_log_likelihood" | key == "aic" | key == "bic" |
                 key == "n_days" | key == "n_starts_total" | key == "n_starts_feasible" |
                 key == "n_starts_converged" | key == "best_iterations" |
                 key == "at_boundary" | key == "elapsed_ms") {
            val = _ms_parse_scalar(s, pos, n)
            if (key == "pin") st_numscalar("e(pin)", val)
            else if (key == "se_pin") st_numscalar("e(se_pin)", val)
            else if (key == "alpha") st_numscalar("e(alpha)", val)
            else if (key == "delta") st_numscalar("e(delta)", val)
            else if (key == "mu") st_numscalar("e(mu)", val)
            else if (key == "eps_b") st_numscalar("e(eps_b)", val)
            else if (key == "eps_s") st_numscalar("e(eps_s)", val)
            else if (key == "log_likelihood") st_numscalar("e(ll)", val)
            else if (key == "kernel_log_likelihood") st_numscalar("e(kernel_ll)", val)
            else if (key == "aic") st_numscalar("e(aic)", val)
            else if (key == "bic") st_numscalar("e(bic)", val)
            else if (key == "n_days") st_numscalar("e(N)", val)
            else if (key == "n_starts_total") st_numscalar("e(starts_total)", val)
            else if (key == "n_starts_feasible") st_numscalar("e(starts_feasible)", val)
            else if (key == "n_starts_converged") st_numscalar("e(starts_converged)", val)
            else if (key == "best_iterations") st_numscalar("e(iterations)", val)
            else if (key == "at_boundary") st_numscalar("e(at_boundary)", val)
            else if (key == "elapsed_ms") st_numscalar("e(elapsed_ms)", val)
        }
        else {
            _ms_skip_val(s, pos, n)
        }
        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in PIN output")
    }
}

void _ms_load_vpin(string scalar path)
{
    string scalar s, key, ch
    real scalar pos, n, val

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "bucket_volume" | key == "window_buckets" | key == "sigma_dp" |
            key == "n_bars_processed" | key == "n_buckets_completed" |
            key == "trailing_volume_discarded" | key == "n_vpin_obs" |
            key == "mean_vpin" | key == "std_vpin" | key == "min_vpin" |
            key == "max_vpin" | key == "first_vpin" | key == "last_vpin" |
            key == "last_cdf_full" | key == "last_cdf_expanding" | key == "elapsed_ms") {
            val = _ms_parse_scalar(s, pos, n)
            if (key == "bucket_volume") st_numscalar("e(bucket_volume)", val)
            else if (key == "window_buckets") st_numscalar("e(window_buckets)", val)
            else if (key == "sigma_dp") st_numscalar("e(sigma_dp)", val)
            else if (key == "n_bars_processed") st_numscalar("e(N)", val)
            else if (key == "n_buckets_completed") st_numscalar("e(n_buckets)", val)
            else if (key == "trailing_volume_discarded") st_numscalar("e(trailing_vol)", val)
            else if (key == "n_vpin_obs") st_numscalar("e(n_vpin_obs)", val)
            else if (key == "mean_vpin") st_numscalar("e(mean_vpin)", val)
            else if (key == "std_vpin") st_numscalar("e(std_vpin)", val)
            else if (key == "min_vpin") st_numscalar("e(min_vpin)", val)
            else if (key == "max_vpin") st_numscalar("e(max_vpin)", val)
            else if (key == "first_vpin") st_numscalar("e(first_vpin)", val)
            else if (key == "last_vpin") st_numscalar("e(last_vpin)", val)
            else if (key == "last_cdf_full") st_numscalar("e(last_cdf_full)", val)
            else if (key == "last_cdf_expanding") st_numscalar("e(last_cdf_expanding)", val)
            else if (key == "elapsed_ms") st_numscalar("e(elapsed_ms)", val)
        }
        else {
            _ms_skip_val(s, pos, n)
        }

        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in VPIN output")
    }
}

void _ms_load_liquidity_single(string scalar path)
{
    string scalar s, key, ch, sval
    real scalar pos, n, val

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "asset") {
            sval = _ms_parse_str(s, pos, n)
            st_global("e(asset)", sval)
        }
        else if (key == "n_days" | key == "roll_spread" | key == "roll_harris_signed" |
                 key == "roll_autocov" | key == "corwin_schultz_spread" |
                 key == "corwin_schultz_vol" | key == "abdi_ranaldo_two_day" |
                 key == "abdi_ranaldo_pooled" | key == "amihud_illiq" |
                 key == "amihud_median" | key == "elapsed_ms") {
            val = _ms_parse_scalar(s, pos, n)
            if (key == "n_days") st_numscalar("e(N)", val)
            else if (key == "roll_spread") st_numscalar("e(roll_spread)", val)
            else if (key == "roll_harris_signed") st_numscalar("e(roll_harris)", val)
            else if (key == "roll_autocov") st_numscalar("e(roll_autocov)", val)
            else if (key == "corwin_schultz_spread") st_numscalar("e(cs_spread)", val)
            else if (key == "corwin_schultz_vol") st_numscalar("e(cs_vol)", val)
            else if (key == "abdi_ranaldo_two_day") st_numscalar("e(ar_two_day)", val)
            else if (key == "abdi_ranaldo_pooled") st_numscalar("e(ar_pooled)", val)
            else if (key == "amihud_illiq") st_numscalar("e(amihud_illiq)", val)
            else if (key == "amihud_median") st_numscalar("e(amihud_median)", val)
            else if (key == "elapsed_ms") st_numscalar("e(elapsed_ms)", val)
        }
        else {
            _ms_skip_val(s, pos, n)
        }
        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in liquidity output")
    }
}

void _ms_load_liquidity_panel(string scalar path, string scalar save_path)
{
    string scalar s, key, ch, asset_nm
    real scalar pos, n, cap, cnt, i, fh, ndays, roll, cs, ar2, arp, am
    string colvector assets, tmp_a
    real matrix mat, tmp_m
    string matrix rstripe, cstripe

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1
    cap = 64
    cnt = 0
    assets = J(cap, 1, "")
    mat = J(cap, 6, .)

    _ms_expect_char(s, pos, n, "[")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "]") {
        _ms_expect_char(s, pos, n, "{")
        asset_nm = ""
        ndays = . ; roll = . ; cs = . ; ar2 = . ; arp = . ; am = .
        _ms_skip_ws(s, pos, n)
        while (pos <= n & substr(s, pos, 1) != "}") {
            key = _ms_parse_str(s, pos, n)
            _ms_expect_char(s, pos, n, ":")
            if (key == "asset") asset_nm = _ms_parse_str(s, pos, n)
            else if (key == "n_days") ndays = _ms_parse_scalar(s, pos, n)
            else if (key == "roll_spread") roll = _ms_parse_scalar(s, pos, n)
            else if (key == "corwin_schultz_spread") cs = _ms_parse_scalar(s, pos, n)
            else if (key == "abdi_ranaldo_two_day") ar2 = _ms_parse_scalar(s, pos, n)
            else if (key == "abdi_ranaldo_pooled") arp = _ms_parse_scalar(s, pos, n)
            else if (key == "amihud_illiq") am = _ms_parse_scalar(s, pos, n)
            else _ms_skip_val(s, pos, n)

            _ms_skip_ws(s, pos, n)
            ch = substr(s, pos, 1)
            if (ch == ",") pos = pos + 1
            else if (ch == "}") {
                pos = pos + 1
                break
            }
            else _error(3498, "microstruct JSON parse error in panel element")
        }
        cnt = cnt + 1
        if (cnt > cap) {
            cap = cap * 2
            tmp_a = J(cap, 1, "")
            tmp_a[1..(cnt - 1)] = assets
            assets = tmp_a
            tmp_m = J(cap, 6, .)
            tmp_m[1..(cnt - 1), .] = mat
            mat = tmp_m
        }
        assets[cnt] = asset_nm
        mat[cnt, .] = (ndays, roll, cs, ar2, arp, am)

        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "]") break
        else _error(3498, "microstruct JSON parse error in panel array")
    }

    st_numscalar("e(n_assets)", cnt)
    if (cnt > 0) {
        assets = assets[1..cnt]
        mat = mat[1..cnt, .]
        st_numscalar("e(N)", colsum(mat[., 1]))
        st_numscalar("e(roll_mean)", mean(mat[., 2]))
        st_numscalar("e(cs_mean)", mean(mat[., 3]))
        st_numscalar("e(ar_two_day_mean)", mean(mat[., 4]))
        st_numscalar("e(ar_pooled_mean)", mean(mat[., 5]))
        st_numscalar("e(amihud_mean)", mean(mat[., 6]))

        if (cnt <= 800) {
            rstripe = J(cnt, 2, "")
            for (i = 1; i <= cnt; i++) {
                rstripe[i, 2] = _ms_clean_stripe(assets[i])
            }
            cstripe = (J(6, 1, ""), ("n_days" \ "roll_spread" \ "cs_spread" \ "ar_two_day" \ "ar_pooled" \ "amihud_illiq"))
            st_matrix("e(panel_results)", mat)
            st_matrixrowstripe("e(panel_results)", rstripe)
            st_matrixcolstripe("e(panel_results)", cstripe)
        }

        if (strlen(strtrim(save_path)) > 0) {
            fh = fopen(save_path, "w")
            fput(fh, "asset,n_days,roll_spread,corwin_schultz_spread,abdi_ranaldo_two_day,abdi_ranaldo_pooled,amihud_illiq")
            for (i = 1; i <= cnt; i++) {
                fput(fh, sprintf("%s,%.0f,%.16e,%.16e,%.16e,%.16e,%.16e",
                    assets[i], mat[i, 1], mat[i, 2], mat[i, 3], mat[i, 4], mat[i, 5], mat[i, 6]))
            }
            fclose(fh)
        }
    }
}

void _ms_load_discovery(string scalar path)
{
    string scalar s, key, skey, ch, vname
    real scalar pos, n, val, i, k
    real rowvector aperp, psi
    string colvector venues
    real matrix shares
    real rowvector rowv
    string matrix rstripe, cstripe

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1
    aperp = J(1, 0, .)
    psi = J(1, 0, .)
    venues = J(0, 1, "")
    shares = J(0, 8, .)

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "alpha_perp") {
            aperp = _ms_parse_num_vec(s, pos, n)
        }
        else if (key == "psi") {
            psi = _ms_parse_num_vec(s, pos, n)
        }
        else if (key == "shares") {
            _ms_expect_char(s, pos, n, "[")
            _ms_skip_ws(s, pos, n)
            if (pos <= n & substr(s, pos, 1) == "]") {
                pos = pos + 1
            }
            else {
                while (pos <= n) {
                    _ms_expect_char(s, pos, n, "{")
                    vname = ""
                    rowv = J(1, 8, .)
                    _ms_skip_ws(s, pos, n)
                    if (pos <= n & substr(s, pos, 1) == "}") {
                        pos = pos + 1
                    }
                    else {
                        while (pos <= n) {
                            skey = _ms_parse_str(s, pos, n)
                            _ms_expect_char(s, pos, n, ":")
                            if (skey == "venue") vname = _ms_parse_str(s, pos, n)
                            else if (skey == "hasbrouck_lower") rowv[1] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "hasbrouck_upper") rowv[2] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "hasbrouck_mid") rowv[3] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "hasbrouck_mean") rowv[4] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "hasbrouck_first_pos") rowv[5] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "hasbrouck_last_pos") rowv[6] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "gonzalo_granger") rowv[7] = _ms_parse_scalar(s, pos, n)
                            else if (skey == "modified_is") rowv[8] = _ms_parse_scalar(s, pos, n)
                            else _ms_skip_val(s, pos, n)

                            _ms_skip_ws(s, pos, n)
                            ch = substr(s, pos, 1)
                            if (ch == ",") pos = pos + 1
                            else if (ch == "}") {
                                pos = pos + 1
                                break
                            }
                            else _error(3498, "microstruct JSON parse error in share item")
                        }
                    }
                    venues = (venues \ vname)
                    shares = (shares \ rowv)
                    _ms_skip_ws(s, pos, n)
                    ch = substr(s, pos, 1)
                    if (ch == ",") pos = pos + 1
                    else if (ch == "]") {
                        pos = pos + 1
                        break
                    }
                    else _error(3498, "microstruct JSON parse error in shares array")
                }
            }
        }
        else if (key == "n_venues" | key == "lags" | key == "t_eff" |
                 key == "n_regressors" | key == "permanent_variance" |
                 key == "aic" | key == "bic" | key == "hqic" |
                 key == "exact_permutations" | key == "n_permutations_evaluated" |
                 key == "elapsed_ms") {
            val = _ms_parse_scalar(s, pos, n)
            if (key == "n_venues") st_numscalar("e(n_venues)", val)
            else if (key == "lags") st_numscalar("e(lags)", val)
            else if (key == "t_eff") {
                st_numscalar("e(t_eff)", val)
                st_numscalar("e(N)", val)
            }
            else if (key == "n_regressors") st_numscalar("e(n_regressors)", val)
            else if (key == "permanent_variance") st_numscalar("e(perm_var)", val)
            else if (key == "aic") st_numscalar("e(aic)", val)
            else if (key == "bic") st_numscalar("e(bic)", val)
            else if (key == "hqic") st_numscalar("e(hqic)", val)
            else if (key == "exact_permutations") st_numscalar("e(exact_perms)", val)
            else if (key == "n_permutations_evaluated") st_numscalar("e(n_perms)", val)
            else if (key == "elapsed_ms") st_numscalar("e(elapsed_ms)", val)
        }
        else {
            _ms_skip_val(s, pos, n)
        }
        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in discovery output")
    }

    k = rows(venues)
    if (k > 0) {
        rstripe = J(k, 2, "")
        for (i = 1; i <= k; i++) {
            rstripe[i, 2] = _ms_clean_stripe(venues[i])
            st_numscalar(sprintf("e(is_lower_%g)", i), shares[i, 1])
            st_numscalar(sprintf("e(is_upper_%g)", i), shares[i, 2])
            st_numscalar(sprintf("e(is_mid_%g)", i), shares[i, 3])
            st_numscalar(sprintf("e(gg_%g)", i), shares[i, 7])
            st_numscalar(sprintf("e(mis_%g)", i), shares[i, 8])
        }
        cstripe = (J(8, 1, ""), ("is_lower" \ "is_upper" \ "is_mid" \ "is_mean" \ "is_first" \ "is_last" \ "gg_cs" \ "mod_is"))
        st_matrix("e(shares)", shares)
        st_matrixrowstripe("e(shares)", rstripe)
        st_matrixcolstripe("e(shares)", cstripe)

        if (cols(aperp) == k) {
            st_matrix("e(alpha_perp)", aperp)
            st_matrixcolstripe("e(alpha_perp)", rstripe)
        }
        if (cols(psi) == k) {
            st_matrix("e(psi)", psi)
            st_matrixcolstripe("e(psi)", rstripe)
        }
    }
}

void _ms_load_volatility(string scalar path)
{
    string scalar s, key, ch
    real scalar pos, n, val

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "n_returns" | key == "realized_variance" | key == "realized_kernel" |
            key == "bandwidth" | key == "max_lag_used" | key == "noise_variance_est" |
            key == "preliminary_iv_est" | key == "xi_squared" | key == "bipower_variation" |
            key == "staggered_bipower_variation" | key == "tri_power_quarticity" |
            key == "jump_variation" | key == "continuous_variation" | key == "relative_jump" |
            key == "z_linear" | key == "z_ratio" | key == "z_log_ratio" |
            key == "p_value_ratio" | key == "elapsed_ms") {
            val = _ms_parse_scalar(s, pos, n)
            if (key == "n_returns") st_numscalar("e(N)", val)
            else if (key == "realized_variance") st_numscalar("e(rv)", val)
            else if (key == "realized_kernel") st_numscalar("e(rk)", val)
            else if (key == "bandwidth") st_numscalar("e(bandwidth)", val)
            else if (key == "max_lag_used") st_numscalar("e(max_lag)", val)
            else if (key == "noise_variance_est") st_numscalar("e(noise_var)", val)
            else if (key == "preliminary_iv_est") st_numscalar("e(prelim_iv)", val)
            else if (key == "xi_squared") st_numscalar("e(xi_sq)", val)
            else if (key == "bipower_variation") st_numscalar("e(bv)", val)
            else if (key == "staggered_bipower_variation") st_numscalar("e(staggered_bv)", val)
            else if (key == "tri_power_quarticity") st_numscalar("e(tpq)", val)
            else if (key == "jump_variation") st_numscalar("e(jump_var)", val)
            else if (key == "continuous_variation") st_numscalar("e(cont_var)", val)
            else if (key == "relative_jump") st_numscalar("e(rel_jump)", val)
            else if (key == "z_linear") st_numscalar("e(z_linear)", val)
            else if (key == "z_ratio") st_numscalar("e(z_ratio)", val)
            else if (key == "z_log_ratio") st_numscalar("e(z_log_ratio)", val)
            else if (key == "p_value_ratio") st_numscalar("e(p_ratio)", val)
            else if (key == "elapsed_ms") st_numscalar("e(elapsed_ms)", val)
        }
        else {
            _ms_skip_val(s, pos, n)
        }

        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in volatility output")
    }
}

void _ms_load_demo(string scalar path)
{
    string scalar s, key, skey, ch
    real scalar pos, n, val

    s = _ms_read_all(path)
    n = strlen(s)
    pos = 1

    _ms_expect_char(s, pos, n, "{")
    _ms_skip_ws(s, pos, n)
    while (pos <= n & substr(s, pos, 1) != "}") {
        key = _ms_parse_str(s, pos, n)
        _ms_expect_char(s, pos, n, ":")
        if (key == "total_ms") {
            st_numscalar("e(elapsed_ms)", _ms_parse_scalar(s, pos, n))
        }
        else if (key == "pin" | key == "vpin_normal" | key == "volatility") {
            _ms_expect_char(s, pos, n, "{")
            _ms_skip_ws(s, pos, n)
            if (pos <= n & substr(s, pos, 1) == "}") {
                pos = pos + 1
            }
            else {
                while (pos <= n) {
                    skey = _ms_parse_str(s, pos, n)
                    _ms_expect_char(s, pos, n, ":")
                    if ((key == "pin" & (skey == "pin" | skey == "se_pin")) |
                        (key == "vpin_normal" & skey == "mean_vpin") |
                        (key == "volatility" & (skey == "realized_kernel" | skey == "bipower_variation"))) {
                        val = _ms_parse_scalar(s, pos, n)
                        if (key == "pin" & skey == "pin") st_numscalar("e(pin)", val)
                        else if (key == "pin" & skey == "se_pin") st_numscalar("e(se_pin)", val)
                        else if (key == "vpin_normal" & skey == "mean_vpin") st_numscalar("e(mean_vpin)", val)
                        else if (key == "volatility" & skey == "realized_kernel") st_numscalar("e(rk)", val)
                        else if (key == "volatility" & skey == "bipower_variation") st_numscalar("e(bv)", val)
                    }
                    else {
                        _ms_skip_val(s, pos, n)
                    }
                    _ms_skip_ws(s, pos, n)
                    ch = substr(s, pos, 1)
                    if (ch == ",") pos = pos + 1
                    else if (ch == "}") {
                        pos = pos + 1
                        break
                    }
                    else _error(3498, "microstruct JSON parse error in demo sub-object")
                }
            }
        }
        else {
            _ms_skip_val(s, pos, n)
        }
        _ms_skip_ws(s, pos, n)
        ch = substr(s, pos, 1)
        if (ch == ",") pos = pos + 1
        else if (ch == "}") break
        else _error(3498, "microstruct JSON parse error in demo output")
    }
}

end
