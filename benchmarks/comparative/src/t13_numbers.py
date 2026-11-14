"""Task 13: every number the manuscript's *text* quotes, as LaTeX macros.

Tables are \\input from results/tex/tab_*.tex; sentences use the macros
written here to results/tex/numbers.tex, so no number in the prose is typed
by hand.  Each macro is computed from the result JSONs of t01-t12 and nothing
else; a missing input produces a visible ``\\textbf{??}`` rather than a stale
value.
"""

from __future__ import annotations

import json

import numpy as np

from _common import RESULTS, emit, emit_tex

MACROS: dict[str, str] = {}
POOL: dict[str, list] = {}
MISSING: list[str] = []


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text())["result"] if p.exists() else None


def put(name, value):
    MACROS[name] = value


def sci(v, digits=1):
    v = float(v)
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    return rf"{m:.{digits}f}\times10^{{{e}}}"


def ms(sec):
    v = sec * 1e3
    if v >= 1000:
        return f"{v/1e3:.1f}\\,s"
    if v >= 10:
        return f"{v:.0f}\\,ms"
    return f"{v:.1f}\\,ms"


def x(r):
    return f"{r:.0f}" if r >= 10 else f"{r:.1f}"


def t_call(r):
    return r["analysis"]["median_s"] + r.get("synthesis", {}).get("median_s", 0.0)


def safe(fn, *names):
    try:
        fn()
    except Exception as exc:  # recorded, rendered as ??
        for n in names:
            MACROS.setdefault(n, r"\textbf{??}")
        MISSING.append(f"{','.join(names)}: {type(exc).__name__}: {exc}")


def main() -> None:
    t = {n: load(n) for n in ("t00_data", "t01_uniform_stft", "t02_constant_q", "t03_auditory",
                              "t04_wavelet", "t05_frame_diagnostics", "t06_phase_uniform",
                              "t07_phase_auditory", "t08_reassignment", "t09_differentiable",
                              "t10_scaling", "t11_verdict", "t12_findings", "t06b_pghi_ties")}

    # ---- environment -----------------------------------------------------
    def env():
        e = json.loads((RESULTS / "t01_uniform_stft.json").read_text())["env"]
        put("nCPU", e["cpu"].replace("(R)", "").replace("  ", " "))
        put("nCores", str(e["cpu_count"]))
        put("nPython", e["python"])
        put("nNumpy", e["numpy"])
        put("nCommit", e["cool_frames_commit"][:7])
        for k, v in e["versions"].items():
            put("nV" + "".join(c for c in k.title() if c.isalpha()), v.split("+")[0].split(" ")[0])
    safe(env, "nCPU")


    # ---- T1 ----------------------------------------------------------------
    def t1():
        rows = t["t01_uniform_stft"]["rows"]
        cf = next(r for r in rows if "gabor.dgtreal" in r["label"])
        ex = [r for r in rows if r["lib"] != "cool-frames" and r.get("err_median", 1) < 1e-12]
        fast = min(ex, key=t_call)
        put("nStftCfMs", ms(t_call(cf)))
        put("nStftCfSetup", ms(cf["setup_s"]))
        put("nStftFastLib", fast["label"].split(" (")[0])
        put("nStftFastMs", ms(t_call(fast)))
        put("nStftSlowdown", x(t_call(cf) / t_call(fast)))
        lt = next(r for r in rows if r["lib"] == "ltfatpy")
        lb = next(r for r in rows if r["lib"] == "librosa")
        put("nStftVsLibrosa", x(t_call(cf) / t_call(lb)))
        pt = next(r for r in rows if r["lib"] == "torch")
        put("nStftVsTorch", x(t_call(cf) / t_call(pt)))
        put("nStftLtfatMs", ms(t_call(lt)))
        put("nStftVsLtfat", x(t_call(cf) / t_call(lt)))
        put("nStftErrMax", sci(max(r["err_max"] for r in ex + [cf])))
        gf = next(r for r in rows if "gabfilters" in r["label"])
        put("nGabfiltersErr", sci(gf["err_median"]))
        put("nStftGabfiltersMs", ms(t_call(gf)))
        put("nStftGabfiltersSynMs", ms(gf["synthesis"]["median_s"]))
        sc = next(r for r in rows if r["lib"] == "scipy")
        put("nStftScipyMs", ms(t_call(sc)))
        put("nStftScipySlower", x(t_call(sc) / t_call(cf)))
        ss = next(r for r in rows if r["lib"] == "ssqueezepy")
        put("nStftSsqRatio", f"{t_call(cf) / t_call(ss):.2f}")
        nn = [r for r in rows if r["lib"] == "nnAudio"]
        put("nNnaudioErrF", sci(next(r for r in nn if "float32" in r["label"])["err_median"]))
        put("nNnaudioErrD", sci(next(r for r in nn if "float64" in r["label"])["err_median"]))
        lw = t["t01_uniform_stft"]["long_window"]
        put("nLongWindowNo", str(sum(1 for p in lw if not p["expressible"])))
    safe(t1, "nStftCfMs")

    # ---- T2 ----------------------------------------------------------------
    def t2():
        R = t["t02_constant_q"]["rows"]
        POOL.setdefault("slow", []); POOL.setdefault("setup", []); POOL.setdefault("red", [])
        POOL.setdefault("fftw", [])
        sp, st, rd, lib_err, lib_in, rm = [], [], [], {}, {}, []
        for bpo in (12, 24, 48):
            rows = R[f"bpo{bpo}"]
            cf = next(r for r in rows if r["label"] == "cool-frames (cqtfilters)")
            ns = next(r for r in rows if r["lib"] == "nsgt" and not r.get("sensitivity"))
            lb = next(r for r in rows if r["lib"] == "librosa")
            rme = next(r for r in rows if "README" in r["label"])
            sp.append(t_call(cf) / t_call(ns))
            st.append(cf["setup_s"] / ns["setup_s"])
            rd.append(cf["n_real_per_sample"] / ns["n_real_per_sample"])
            lib_err[bpo] = lb["err_median"]
            lib_in[bpo] = lb["err_inband_median"]
            rm.append(rme["analysis"]["median_s"] / cf["analysis"]["median_s"])
            put(f"nCqtSetupCf{['Twelve','TwentyFour','FortyEight'][[12,24,48].index(bpo)]}", ms(cf["setup_s"]))
        POOL["slow"] += sp; POOL["setup"] += st; POOL["red"] += rd
        POOL.setdefault("slow_cqt_erb", []).extend(sp)
        pr0 = t["t02_constant_q"]["librosa_nbins_probe"]
        put("nLibProbeN", str(len(t["t02_constant_q"].get("librosa_probe_signals", ["white", "trumpet", "libri1", "brahms"]))))
        put("nLibEightOctTwentyFour", f"{next(p['err_median'] for p in pr0 if p.get('octaves') == 8 and p['bpo'] == 24 and 'option' not in p):.2f}")
        put("nCqtNsgtSlowMin", x(min(sp)))
        put("nCqtNsgtSlowMax", x(max(sp)))
        put("nCqtSetupRatioMin", x(min(st)))
        put("nCqtSetupRatioMax", x(max(st)))
        ex = [r["err_max"] for k in ("bpo12", "bpo24", "bpo48") for r in R[k]
              if (r["label"] == "cool-frames (cqtfilters)" or (r["lib"] == "nsgt" and not r.get("sensitivity")))]
        put("nCqtExactMax", sci(max(ex)))
        put("nCqtRedRatioMin", x(min(rd)))
        put("nCqtRedRatioMax", x(max(rd)))
        put("nCqtLibErrTwelve", f"{lib_err[12]:.2f}")
        put("nCqtLibErrTwentyFour", f"{lib_err[24]:.2f}")
        put("nCqtLibErrFortyEight", f"{lib_err[48]:.2f}")
        put("nCqtLibInbandFortyEight", f"{lib_in[48]:.2f}")
        put("nReadmeCqtMin", x(min(rm)))
        put("nReadmeCqtMax", x(max(rm)))
        be = []
        fs_ = []
        for bpo in (12, 24, 48):
            rows = R[f"bpo{bpo}"]
            cf = next(r for r in rows if r["label"] == "cool-frames (cqtfilters)")
            lb = next(r for r in rows if r["lib"] == "librosa")
            ns = next(r for r in rows if r["lib"] == "nsgt" and not r.get("sensitivity"))
            nf = next((r for r in rows if r.get("sensitivity")), None)
            if t_call(lb) > t_call(cf):
                be.append(int(np.ceil((cf["setup_s"] - lb["setup_s"]) / (t_call(lb) - t_call(cf)))))
            if nf and "analysis" in nf:
                fs_.append((t_call(nf) / t_call(ns), t_call(cf) / t_call(nf)))
                POOL["fftw"].append(t_call(nf) / t_call(ns))
                POOL.setdefault("cfvsfftw", []).append(t_call(cf) / t_call(nf))
        if be:
            put("nCqtBreakEvenMin", str(min(be)))
            put("nCqtBreakEvenMax", str(max(be)))
        put("nCqtLibFasterMin", x(min(t_call(next(r for r in R[k] if r["lib"] == "librosa")) /
                                      t_call(next(r for r in R[k] if r["label"] == "cool-frames (cqtfilters)"))
                                      for k in ("bpo12", "bpo24", "bpo48"))))
        put("nCqtLibFasterMax", x(max(t_call(next(r for r in R[k] if r["lib"] == "librosa")) /
                                      t_call(next(r for r in R[k] if r["label"] == "cool-frames (cqtfilters)"))
                                      for k in ("bpo12", "bpo24", "bpo48"))))
        if fs_:
            put("nFftwRelCqtMin", f"{min(a for a, _ in fs_):.2f}")
            put("nFftwRelCqtMax", f"{max(a for a, _ in fs_):.2f}")
            put("nCqtVsFftwMin", x(min(b for _, b in fs_)))
            put("nCqtVsFftwMax", x(max(b for _, b in fs_)))
        pr = t["t02_constant_q"]["librosa_nbins_probe"]
        opt = [p["err_median"] for p in pr if "option" in p]
        if opt:
            put("nLibOptErrMin", f"{min(opt):.2f}")
            put("nLibOptErrMax", f"{max(opt):.2f}")
        sev = {p["bpo"]: p["err_median"] for p in pr if p.get("octaves") == 7 and "option" not in p}
        eig = {p["bpo"]: p["err_median"] for p in pr if p.get("octaves") == 8 and "option" not in p}
        put("nLibSevenOctTwelve", f"{sev[12]:.2f}")
        put("nLibSevenOctFortyEight", f"{sev[48]:.2f}")
        put("nLibEightOctTwelve", f"{eig[12]:.2f}")
        put("nLibEightOctFortyEight", f"{eig[48]:.2f}")
        fx = [p["fmax_hz"] for p in pr if p.get("octaves") == 8 and "option" not in p]
        put("nLibFmaxMin", f"{min(fx) / 1e3:.1f}")
        put("nLibFmaxMax", f"{max(fx) / 1e3:.1f}")
        mx = [p["err_median"] for p in pr if p["octaves"] == "max"]
        put("nLibMaxBinsErrMin", f"{min(mx):.0f}")
        put("nLibMaxBinsErrMax", f"{max(mx):.0f}")
    safe(t2, "nCqtNsgtSlowMin")

    # ---- T3 ----------------------------------------------------------------
    def t3():
        R = t["t03_auditory"]["rows"]
        sp, st, rd, hs, rm, hyall = [], [], [], [], [], []
        for sc in ("erb", "mel"):
            rows = R[sc]
            cf = next(r for r in rows if r["lib"] == "cool-frames" and "README" not in r["label"])
            ns = next(r for r in rows if r["lib"] == "nsgt" and not r.get("sensitivity"))
            hy = [r for r in rows if r["lib"] == "hybra"]
            hyall += hy
            rme = next(r for r in rows if "README" in r["label"])
            sp.append(t_call(cf) / t_call(ns))
            st.append(cf["setup_s"] / ns["setup_s"])
            rd.append(cf["n_real_per_sample"] / ns["n_real_per_sample"])
            nf = next((r for r in rows if r.get("sensitivity") and "analysis" in r), None)
            if nf:
                POOL.setdefault("fftw", []).append(t_call(nf) / t_call(ns))
                POOL.setdefault("cfvsfftw", []).append(t_call(cf) / t_call(nf))
            hs += [t_call(h) / t_call(cf) for h in hy]
            rm.append(rme["analysis"]["median_s"] / cf["analysis"]["median_s"])
            if sc == "erb":
                POOL.setdefault("slow_cqt_erb", []).append(t_call(cf) / t_call(ns))
            else:
                put("nNsgtSlowMel", f"{t_call(cf) / t_call(ns):.2f}")
            if sc == "erb":
                put("nErbCfMs", ms(t_call(cf)))
                put("nErbNsgtMs", ms(t_call(ns)))
                put("nErbM", str(cf["channels"]))
                h0 = next(h for h in hy if "tighten" not in h["label"])
                h1 = next(h for h in hy if "tighten" in h["label"])
                put("nHybraErrShipped", f"{h0['err_median']:.2f}")
                put("nHybraErrShippedTight", f"{h1['err_median']:.2f}")
                put("nHybraGain", f"{h0['oracle_gain_median']:.1f}")
                put("nHybraGainTight", f"{h1['oracle_gain_median']:.2f}")
                put("nHybraOracleErr", sci(h1["err_oracle_gain_median"]))
                put("nHybraOracleErrDefault", sci(h0["err_oracle_gain_median"]))
                put("nHybraSetupTight", ms(h1["setup_s"]))
                put("nHybraRed", f"{h0['n_real_per_sample']:.1f}")
                put("nErbCfRed", f"{cf['n_real_per_sample']:.1f}")
        hb = min(hyall, key=lambda h: h["err_oracle_gain_median"])
        put("nHybraBestErr", sci(hb["err_oracle_gain_median"]))
        put("nHybraBestLabel", hb["label"].split("(", 1)[-1].rstrip(")").replace("_", r"\_"))
        put("nHybraShippedMin", f"{min(h['err_median'] for h in hyall):.2f}")
        put("nHybraShippedMax", f"{max(h['err_median'] for h in hyall):.2f}")
        put("nHybraGainMin", f"{min(h['oracle_gain_median'] for h in hyall):.2f}")
        put("nHybraGainMax", f"{max(h['oracle_gain_median'] for h in hyall):.2f}")
        fits = [h for h in hyall if "fit_decoder" in h["label"]]
        if fits:
            put("nHybraFitShippedMin", f"{min(h['err_median'] for h in fits):.2f}")
            put("nHybraFitSetupMax", ms(max(h["setup_s"] for h in fits)))
        for k, v in (("slow", sp), ("setup", st), ("red", rd)):
            POOL.setdefault(k, []).extend(v)
        put("nAudNsgtSlowMin", x(min(sp)))
        put("nAudNsgtSlowMax", x(max(sp)))
        put("nAudSetupRatioMin", x(min(st)))
        put("nAudSetupRatioMax", x(max(st)))
        put("nAudRedRatioMin", x(min(rd)))
        put("nAudRedRatioMax", x(max(rd)))
        put("nHybraSlowMin", x(min(hs)))
        put("nHybraSlowMax", x(max(hs)))
        put("nReadmeAudMin", x(min(rm)))
        put("nReadmeAudMax", x(max(rm)))
    safe(t3, "nErbCfMs")

    def t3h():
        hp = t["t12_findings"]["hybra_decoder_probe"]
        put("nHybraFbShareMin", f"{100 * min(h['share'] for h in hp):.0f}")
        put("nHybraFbShareMax", f"{100 * max(h['share'] for h in hp):.0f}")
        e = next(h for h in hp if h["scale"] == "erb")
        put("nHybraLsErb", str(e["Ls"]))
        put("nHybraLsErbPrime", str(e["largest_prime"]))
    safe(t3h, "nHybraFbShareMin", "nHybraFbShareMax", "nHybraLsErb", "nHybraLsErbPrime")

    # ---- T4 ----------------------------------------------------------------
    def t4():
        rows = t["t04_wavelet"]["rows"]
        cf = next(r for r in rows if r["lib"] == "cool-frames")
        s12 = next(r for r in rows if "nv=12" in r["label"])
        s32 = next(r for r in rows if "nv=32" in r["label"])
        pw = next(r for r in rows if r["lib"] == "pywt")
        put("nWavCfMs", ms(t_call(cf)))
        put("nWavCfSetup", ms(cf["setup_s"]))
        put("nWavSsqMs", ms(t_call(s12)))
        put("nWavSsqSlow", x(t_call(s12) / t_call(cf)))
        put("nWavSsqThirtyTwoSlow", x(t_call(s32) / t_call(cf)))
        put("nWavSsqErr", f"{s12['err_median']:.3f}")
        put("nWavSsqErrThirtyTwo", f"{s32['err_median']:.3f}")
        put("nWavSsqErrMax", f"{max(s12['err_max'], s32['err_max']):.2f}")
        put("nWavCfRed", f"{cf['n_real_per_sample']:.0f}")
        put("nWavSsqRed", f"{s12['n_real_per_sample']:.0f}")
        put("nWavPywtMs", ms(pw["analysis"]["median_s"]))
        be = [int(np.ceil((cf["setup_s"] - s["setup_s"]) / (t_call(s) - t_call(cf))))
              for s in (s12, s32) if t_call(s) > t_call(cf)]
        if be:
            put("nWavBreakEvenMin", str(min(be)))
            put("nWavBreakEvenMax", str(max(be)))
        for s, tag in ((s12, "Twelve"), (s32, "ThirtyTwo")):
            if t_call(s) > t_call(cf):
                put(f"nWavBreakEven{tag}", str(int(np.ceil((cf["setup_s"] - s["setup_s"])
                                                          / (t_call(s) - t_call(cf))))))
            put(f"nWavSingleUse{tag}", "cheaper" if cf["setup_s"] + t_call(cf)
                < s["setup_s"] + t_call(s) else "dearer")
    safe(t4, "nWavCfMs")

    def pooled():
        put("nNsgtSlowMin", x(min(POOL["slow"])))
        put("nNsgtSlowCqtErbMin", x(min(POOL["slow_cqt_erb"])))
        put("nNsgtSlowCqtErbMax", x(max(POOL["slow_cqt_erb"])))
        put("nNsgtSlowMax", x(max(POOL["slow"])))
        put("nNsgtSetupMax", x(max(POOL["setup"])))
        put("nNsgtRedMin", x(min(POOL["red"])))
        put("nNsgtRedMax", x(max(POOL["red"])))
        if POOL.get("fftw"):
            put("nFftwRelMin", f"{min(POOL['fftw']):.2f}")
            put("nFftwRelMax", f"{max(POOL['fftw']):.2f}")
            put("nCfVsFftwMin", x(min(POOL["cfvsfftw"])))
            put("nCfVsFftwMax", x(max(POOL["cfvsfftw"])))
    safe(pooled, "nNsgtSlowMin", "nNsgtSlowMax")

    # ---- T5 ----------------------------------------------------------------
    def t5():
        cs = t["t05_frame_diagnostics"]["cases"]
        cf = [c for c in cs if c["library"] == "cool-frames" and "gabfilters" not in c["bank"]]
        hy = [c for c in cs if c["library"] == "hybra"]
        g = next(c for c in cs if "gabfilters" in c["bank"])
        put("nKappaCfErrMax", sci(max(c["kappa_relerr"] for c in cf)))
        put("nKappaCfErrMaxAll", sci(max(c["kappa_relerr"] for c in cs
                                         if c["library"] == "cool-frames")))
        fb = [c["level_ratio_B"] for c in cf if "filterbankbounds" in c["method"]]
        gb = [c["level_ratio_B"] for c in cf if "gabframebounds" in c["method"]]
        put("nCfFbLevelMin", f"{min(fb):.3f}")
        put("nCfFbLevelMax", f"{max(fb):.3f}")
        put("nCfGabLevel", f"{gb[0]:.3f}")
        put("nKappaHybraErrMax", sci(max(c["kappa_relerr"] for c in hy)))
        put("nHybraLevel", f"{np.mean([c['level_ratio_B'] for c in hy]):.2f}")
        put("nGabKappaRep", f"{g['kappa_reported']:.4f}")
        put("nKappaGabErr", sci(g["kappa_relerr"]))
        put("nGabKappaOracle", f"{g['kappa_oracle']:.5f}")
        cost = t["t05_frame_diagnostics"]["cost_at_benchmark_length"]
        cfc = [c["time"]["median_s"] for c in cost if c["library"] == "cool-frames"
               and "Gabor" not in c["bank"] and "gabfilters" not in c["bank"]]
        put("nBoundsCostMin", ms(min(cfc)))
        put("nBoundsCostMax", ms(max(cfc)))
        gfc = next((c for c in cost if "gabfilters" in c["bank"]), None)
        if gfc:
            put("nBoundsCostGabfilters", ms(gfc["time"]["median_s"]))
        put("nBoundsCostCfGab", ms(next(c["time"]["median_s"] for c in cost
                                        if c["library"] == "cool-frames" and "Gabor" in c["bank"])))
        put("nBoundsCostLtfat", ms(next(c["time"]["median_s"] for c in cost if c["library"] == "ltfatpy")))
        put("nOracleLMin", str(min(c["L"] for c in cs)))
        put("nOracleLMax", str(max(c["L"] for c in cs)))
        hc = next(c for c in cost if c["library"] == "hybra")
        put("nBoundsCostHybra", ms(hc["time"]["median_s"]))
    safe(t5, "nKappaCfErrMax")

    # ---- T6 ----------------------------------------------------------------
    def t6():
        rows = [r for r in t["t06_phase_uniform"]["rows"] if "mrsc_db_median" in r]

        def g(lib, meth):
            return next(r for r in rows if r["library"] == lib and r["method"] == meth)
        pairs = {"CfPghiFgla": ("cool-frames", "PGHI + FGLA, 32 it."),
                 "CfPghi": ("cool-frames", "PGHI"),
                 "CfFglaTT": ("cool-frames", "FGLA, 32 it."),
                 "CfFglaH": ("cool-frames", "FGLA, 100 it."),
                 "CfSpsi": ("cool-frames", "SPSI"),
                 "CfGauss": ("cool-frames", "PGHI on tifresi's Gauss input"),
                 "LibTT": ("librosa", "griffinlim, 32 it."),
                 "LibH": ("librosa", "griffinlim, 100 it."),
                 "TaTT": ("torchaudio", "GriffinLim, 32 it."),
                 "TaH": ("torchaudio", "GriffinLim, 100 it."),
                 "Tif": ("tifresi", "PGHI (Gauss window)"),
                 "RtWin": ("cool-frames", "RTISI-LA, window"),
                 "RtFb": ("cool-frames", "RTISI-LA, filter bank")}
        for k, (lib, m) in pairs.items():
            r = g(lib, m)
            put(f"nPh{k}Db", f"${r['mrsc_db_median']:.1f}$")
            put(f"nPh{k}Sc", f"${r['sc_ref_db_median']:.1f}$")
            put(f"nPh{k}Ms", ms(r["time_s_median"]))
        put("nPhFglaSlow", x(g(*pairs["CfFglaTT"])["time_s_median"] / g(*pairs["LibTT"])["time_s_median"]))
        put("nPhGlaHGap", f"{g(*pairs['CfFglaH'])['mrsc_db_median'] - g(*pairs['LibH'])['mrsc_db_median']:.1f}")
        put("nPhGlaTTGap", f"{g(*pairs['CfFglaTT'])['mrsc_db_median'] - g(*pairs['LibTT'])['mrsc_db_median']:.1f}")

        def verdict(gap):
            """The verdict rule for reconstruction quality: a tie within 1 dB."""
            return "a tie" if abs(gap) <= 1.0 else ("a loss" if gap > 0 else "a win")
        put("nPhGlaHVerdict", verdict(g(*pairs['CfFglaH'])['mrsc_db_median']
                                      - g(*pairs['LibH'])['mrsc_db_median']))
        put("nPhGlaTTVerdict", verdict(g(*pairs['CfFglaTT'])['mrsc_db_median']
                                       - g(*pairs['LibTT'])['mrsc_db_median']))
        put("nPhPghiSlow", x(g(*pairs["CfGauss"])["time_s_median"] / g(*pairs["Tif"])["time_s_median"]))
        put("nPhRtFbSlow", x(g(*pairs["RtFb"])["time_s_median"] / g(*pairs["RtWin"])["time_s_median"]))
        put("nPhRtWinVsFgla", f"{g(*pairs['RtWin'])['mrsc_db_median'] - g(*pairs['CfFglaTT'])['mrsc_db_median']:.1f}")
        put("nPhRtWinVsLib", f"{g(*pairs['RtWin'])['mrsc_db_median'] - g(*pairs['LibTT'])['mrsc_db_median']:.1f}")
        put("nPhRtFbVsWin", f"{g(*pairs['RtFb'])['mrsc_db_median'] - g(*pairs['RtWin'])['mrsc_db_median']:.1f}")
        put("nPhRtWinFaster", x(g(*pairs["CfFglaTT"])["time_s_median"] / g(*pairs["RtWin"])["time_s_median"]))
        put("nPhRtWinVsLibTime", x(g(*pairs["RtWin"])["time_s_median"] / g(*pairs["LibTT"])["time_s_median"]))
        a, b = g(*pairs["CfGauss"]), g(*pairs["Tif"])
        dd = [a["per_signal"][k]["mrsc_db"] - b["per_signal"][k]["mrsc_db"]
              for k in a["per_signal"] if "mrsc_db" in a["per_signal"][k]
              and "mrsc_db" in b["per_signal"].get(k, {})]
        put("nPhPghiGap", f"{a['mrsc_db_median'] - b['mrsc_db_median']:.1f}")
        put("nPhPghiPairMed", f"{np.median(dd):.1f}")
        put("nPhPghiPairMedAbs", f"{abs(np.median(dd)):.1f}")
        put("nPhPghiPairFavour", "tifresi's" if np.median(dd) > 0 else r"\cf{}'s")
        put("nPhPghiWorseN", str(sum(1 for v in dd if v > 0)))
        put("nPhPghiN", str(len(dd)))
        put("nPhPghiWorseMax", f"{max(dd):.1f}")
        put("nPhPghiBetterMax", f"{-min(dd):.1f}")
    safe(t6, "nPhCfPghiFglaDb")

    # ---- T6b: PGHI and rounding -----------------------------------------------
    def t6b():
        r = t["t06b_pghi_ties"]
        per = r["per_signal"]
        t6 = next(row for row in t["t06_phase_uniform"]["rows"]
                  if row["library"] == "cool-frames" and row["method"] == "PGHI")
        # t06b recomputes T6's PGHI column; it must reproduce it
        assert abs(r["median_dgt"] - t6["mrsc_db_median"]) < 0.01, (r["median_dgt"], t6["mrsc_db_median"])
        assert r["paths_fast"] == {"bank": True, "copy": False}, r["paths_fast"]
        k = max(per, key=lambda n: abs(per[n]["shift_db"]))
        others = [abs(v["shift_db"]) for n, v in per.items() if n != k]
        put("nPghiTieSignal", {"clicks": "the click train", "chirp": "the chirp",
                               "fm-mix": "the FM mixture", "white": "white noise",
                               "pink": "pink noise"}.get(k, f"the {k} excerpt"))
        put("nPghiTieShare", rf"{100 * per[k]['tied_share']:.0f}\,\%")
        oth = 100 * max(v["tied_share"] for n, v in per.items() if n != k)
        put("nPghiTieShareOthers", rf"at most {oth:.1f}\,\%" if oth >= 0.1 else
            rf"under {10.0 ** np.ceil(np.log10(max(oth, 1e-6))):g}\,\%")
        put("nPghiTieMagDiff", sci(per[k]["mag_rel_diff"]))
        put("nPghiTieShift", f"{abs(per[k]['shift_db']):.1f}")
        put("nPghiTieMedGeneric", f"${r['median_generic']:.1f}$")
        put("nPghiTieOthersN", str(len(others)))
        bound = 10.0 ** np.ceil(np.log10(max(max(others), 1e-12)))
        put("nPghiTieOthersMax", f"10^{{{int(np.log10(bound))}}}")
        med = float(np.median([v["mrsc_db_dgt"] for v in per.values()]))
        put("nPghiTieMedianNote", "the median signal" if abs(per[k]["mrsc_db_dgt"] - med) < 1e-9
            else "not the median signal")
        # the best-quality row (PGHI + 32 FGLA iterations), which the verdict scores
        t6f = next(row for row in t["t06_phase_uniform"]["rows"]
                   if row["library"] == "cool-frames" and row["method"] == "PGHI + FGLA, 32 it.")
        assert abs(r["fgla_median_dgt"] - t6f["mrsc_db_median"]) < 0.01, (r["fgla_median_dgt"],
                                                                         t6f["mrsc_db_median"])
        fs = abs(per[k]["fgla_shift_db"])
        put("nPghiTieFglaShift", f"by {fs:.2f}" if fs >= 0.01 else "by less than 0.01")
        mshift = abs(r["fgla_median_generic"] - r["fgla_median_dgt"])
        put("nPghiTieFglaMedShift", f"10^{{{int(np.ceil(np.log10(max(mshift, 1e-12))))}}}")
    safe(t6b, "nPghiTieSignal", "nPghiTieShare", "nPghiTieShareOthers", "nPghiTieMagDiff",
         "nPghiTieShift", "nPghiTieMedGeneric", "nPghiTieOthersN", "nPghiTieOthersMax",
         "nPghiTieMedianNote", "nPghiTieFglaShift", "nPghiTieFglaMedShift")

    # ---- T7 ----------------------------------------------------------------
    def t7():
        rows = [r for r in t["t07_phase_auditory"]["rows"] if "mrsc_db_median" in r]

        def best(pred):
            c = [r for r in rows if pred(r)]
            return min(c, key=lambda r: r["mrsc_db_median"])
        cfb = best(lambda r: r["library"] == "cool-frames")
        cfd = best(lambda r: r["library"] == "cool-frames" and "default" in r["method"])
        lm = best(lambda r: r["library"] == "librosa" and "mel" in r["method"] and "default" in r["method"])
        lma = best(lambda r: r["library"] == "librosa" and "mel" in r["method"])
        tm = best(lambda r: r["library"] == "torchaudio" and "default" in r["method"])
        tma = best(lambda r: r["library"] == "torchaudio")
        lq = best(lambda r: r["library"] == "librosa" and "CQT" in r["method"])
        lqd = best(lambda r: r["library"] == "librosa" and "CQT" in r["method"] and "default" in r["method"])
        cq = best(lambda r: r["library"] == "cool-frames" and "CQT" in r["method"])
        c128 = best(lambda r: r["library"] == "cool-frames" and "ERB, 128 ch." in r["method"])
        m128cf = best(lambda r: r["library"] == "cool-frames" and "mel, 128" in r["method"])
        l16 = best(lambda r: r["library"] == "librosa" and "hop 16" in r["method"])
        for k, r in {"CfBest": cfb, "CfDefault": cfd, "LibMel": lm, "LibMelAny": lma, "TaMel": tm,
                     "TaMelAny": tma, "LibCqt": lq, "LibCqtDefault": lqd, "CfCqt": cq,
                     "CfHtt": c128, "CfMelHtt": m128cf, "LibSixteen": l16}.items():
            put(f"nAu{k}Db", f"${r['mrsc_db_median']:.1f}$")
            put(f"nAu{k}Ms", ms(r["time_s_median"]))
            put(f"nAu{k}Mags", f"{r['mags_per_sample']:.1f}")
            put(f"nAu{k}Method", r["method"].replace("_", r"\_"))
        m128 = best(lambda r: r["library"] != "cool-frames" and "mel 128" in r["method"])
        put("nAuHttGain", f"{m128['mrsc_db_median'] - m128cf['mrsc_db_median']:.1f}")
        put("nAuErbHttGain", f"{m128['mrsc_db_median'] - c128['mrsc_db_median']:.1f}")
        put("nAuMelBestDb", f"${m128['mrsc_db_median']:.1f}$")
        put("nAuMelBestMethod", m128["method"].replace("_", r"\_"))
        put("nAuMelBestLib", m128["library"])
        put("nAuMelBestMs", ms(m128["time_s_median"]))
        put("nAuMelBestMags", f"{m128['mags_per_sample']:.1f}")
        for tag, key in (("LibTwoK", ("librosa", "n_fft 2048")), ("TaFourK", ("torchaudio", "n_fft 4096"))):
            r = best(lambda r, key=key: r["library"] == key[0] and key[1] in r["method"])
            put(f"nAu{tag}Db", f"${r['mrsc_db_median']:.1f}$")
        put("nAuDefaultGap", f"{cfd['mrsc_db_median'] - lm['mrsc_db_median']:.1f}")
        put("nAuCqtGain", f"{lq['mrsc_db_median'] - cq['mrsc_db_median']:.1f}")
        dm = best(lambda r: r["library"] == "cool-frames" and "mel, 33" in r["method"])
        put("nAuCfDefaultMelDb", f"${dm['mrsc_db_median']:.1f}$")
        lqt = [r["time_s_median"] for r in rows if r["library"] == "librosa" and "CQT" in r["method"]]
        put("nAuLibCqtMsMin", ms(min(lqt)))
        put("nAuLibCqtMsMax", ms(max(lqt)))
    safe(t7, "nAuCfBestDb")

    # ---- T8 ----------------------------------------------------------------
    def t8():
        rows = t["t08_reassignment"]["rows"]
        k0 = "fm-mix, 0 dB SNR"
        gab = next(r for r in rows if r["library"] == "cool-frames" and "Gabor" in r["method"])
        erb = next(r for r in rows if r["library"] == "cool-frames" and "ERB" in r["method"])
        lib = next(r for r in rows if r["library"] == "librosa")
        sst = next(r for r in rows if "ssq_stft" in r["method"])
        ssc = next(r for r in rows if "ssq_cwt" in r["method"])
        put("nIfGabZero", f"{gab[k0]['within_3pct']*100:.1f}")
        put("nIfErbZero", f"{erb[k0]['within_3pct']*100:.1f}")
        put("nIfLibZero", f"{lib[k0]['within_3pct']*100:.1f}")
        put("nIfCwtZero", f"{ssc[k0]['within_3pct']*100:.1f}")
        allc = [r[c]["within_3pct"] * 100 for r in rows for c in t["t08_reassignment"]["conditions"]]
        put("nIfMin", f"{min(allc):.1f}")
        put("nIfGabMs", ms(gab["time"]["median_s"]))
        put("nIfLibMs", ms(lib["time"]["median_s"]))
        put("nIfSsqMs", ms(sst["time"]["median_s"]))
        put("nIfSlow", x(gab["time"]["median_s"] / min(lib["time"]["median_s"], sst["time"]["median_s"])))
        put("nIfErbMs", ms(erb["time"]["median_s"]))
        put("nIfCwtMs", ms(ssc["time"]["median_s"]))
        put("nIfStftBestZero", f"{max(lib[k0]['within_3pct'], sst[k0]['within_3pct'])*100:.1f}")
    safe(t8, "nIfGabZero")

    # ---- T9 ----------------------------------------------------------------
    def t9():
        rows = t["t09_differentiable"]["rows"]

        def g(lib, key):
            return next(r for r in rows if r["library"] == lib and key in r["front_end"])
        e, q = g("cool-frames", "ERB"), g("cool-frames", "cqt")
        ts, hy = g("PyTorch", "stft"), g("hybra", "ISAC")
        nq = min((r for r in rows if r["library"] == "nnAudio" and "CQT" in r["front_end"]
                  and "fwdbwd" in r), key=lambda r: r["fwdbwd"]["median_s"])
        put("nDiffNnCqtName", nq["front_end"].split(" (")[0])
        put("nDiffCfCqtCh", str(q["channels"]))
        put("nDiffNnCqtCh", str(nq["channels"]))
        put("nDiffErbCh", str(e["channels"]))
        put("nDiffHybraCh", str(hy["channels"]))
        put("nDiffErbFb", ms(e["fwdbwd"]["median_s"]))
        put("nDiffCqtFb", ms(q["fwdbwd"]["median_s"]))
        put("nDiffStftFb", ms(ts["fwdbwd"]["median_s"]))
        put("nDiffHybraFb", ms(hy["fwdbwd"]["median_s"]))
        put("nDiffNnCqtFb", ms(nq["fwdbwd"]["median_s"]))
        put("nDiffHybraRatio", x(hy["fwdbwd"]["median_s"] / e["fwdbwd"]["median_s"]))
        put("nDiffNnCqtRatio", x(nq["fwdbwd"]["median_s"] / q["fwdbwd"]["median_s"]))
        put("nDiffStftRatio", x(e["fwdbwd"]["median_s"] / ts["fwdbwd"]["median_s"]))
        put("nDiffErbRtD", sci(e["rt_err_f64"]))
        put("nDiffErbRtF", sci(e["rt_err_f32"]))
        put("nDiffHybraRt", f"{hy['rt_err_f32']:.2f}")
        put("nDiffHybraMem", f"{hy['memory']['peak_increase_mb']:.0f}")
        put("nDiffErbMem", f"{e['memory']['peak_increase_mb']:.0f}")
        put("nDiffGradOk", str(sum(1 for r in rows if r.get("gradcheck") == "pass")))
        put("nDiffN", str(len(rows)))
    safe(t9, "nDiffErbFb")

    # ---- T10 ---------------------------------------------------------------
    def t10():
        d = t["t10_scaling"]
        for fam, tag in (("stft", "Stft"), ("cqt12", "Cqt"), ("erb", "Erb")):
            recs = d["families"][fam]
            cf = next(r for r in recs if r["lib"] == "cool-frames")
            Lmax = max(p["L"] for p in cf["points"] if "analysis" in p)

            def call(rec):
                p = next((p for p in rec["points"] if p["L"] == Lmax and "analysis" in p), None)
                return None if p is None else p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
            others = [(r, call(r)) for r in recs if r["lib"] not in ("cool-frames", "hybra")
                      and call(r) and any("synthesis" in p for p in r["points"])
                      and not (fam == "cqt12" and r["lib"] == "librosa")]
            o, tt = min(others, key=lambda z: z[1])
            put(f"nScale{tag}Ratio", x(call(cf) / tt) if tag == "Stft" else f"{call(cf) / tt:.2f}")
            put(f"nScale{tag}Lib", o["label"].split(" (")[0])
            put(f"nScale{tag}CfMs", ms(call(cf)))
            p = next(p for p in cf["points"] if p["L"] == Lmax)
            put(f"nScale{tag}CfSetup", ms(p["setup_s"]))
            put("nScaleSeconds", f"{Lmax / d['fs']:.1f}")
            sec = np.array([p["seconds"] for p in cf["points"] if "analysis" in p])
            tc = np.array([p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
                           for p in cf["points"] if "analysis" in p])
            put(f"nScale{tag}Slope", f"{np.polyfit(np.log(sec[-4:]), np.log(tc[-4:]), 1)[0]:.2f}")
            p0 = min((p for p in cf["points"] if "setup_s" in p), key=lambda p: p["L"])
            put(f"nScale{tag}CfSetupMin", ms(p0["setup_s"]))
            if fam in ("cqt12", "erb"):
                ns = next(r for r in recs if r["lib"] == "nsgt")
                pn = next(p for p in ns["points"] if p["L"] == Lmax)
                put(f"nScale{tag}NsgtSetup", ms(pn["setup_s"]))
                sn = np.array([p["seconds"] for p in ns["points"] if "analysis" in p])
                tn = np.array([p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
                               for p in ns["points"] if "analysis" in p])
                put(f"nScale{tag}NsgtSlope", f"{np.polyfit(np.log(sn[-4:]), np.log(tn[-4:]), 1)[0]:.2f}")
            if fam in ("cqt12", "erb"):
                POOL.setdefault("scale", []).append(call(cf) / tt)
            if fam == "cqt12":
                lb = next((r for r in recs if r["lib"] == "librosa"), None)
                if lb and call(lb):
                    put("nScaleCqtLibrosaRatio", f"{call(cf) / call(lb):.2f}")
                    sl = np.array([p["seconds"] for p in lb["points"] if "analysis" in p])
                    tl = np.array([p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
                                   for p in lb["points"] if "analysis" in p])
                    put("nScaleCqtLibrosaSlope",
                        f"{np.polyfit(np.log(sl[-4:]), np.log(tl[-4:]), 1)[0]:.2f}")
    safe(t10, "nScaleStftRatio")

    def t10b():
        put("nScaleNsgtMin", f"{min(POOL['scale']):.2f}")
        put("nScaleNsgtMax", f"{max(POOL['scale']):.2f}")
    safe(t10b, "nScaleNsgtMin", "nScaleNsgtMax")

    # The outcomes at the longest length, as the verdict rule scored them, so
    # the prose cannot disagree with the verdict matrix after a re-run.
    def t10v():
        rows = [r for r in t["t11_verdict"]["rows"] if r["task"].startswith("T10")]

        def outcome(crit, lib):
            return next(r["verdict"] for r in rows
                        if r["criterion"].startswith(crit) and r["best_comparand"].startswith(lib))
        oc, oe = outcome("CQT", "nsgt"), outcome("ERB", "nsgt")
        put("nScaleCqtOutcome", oc)
        put("nScaleErbOutcome", oe)
        plural = {"win": "wins", "tie": "ties", "loss": "losses"}
        put("nScaleNsgtOutcomes", f"both {plural[oc]}" if oc == oe else f"a {oc} and a {oe}")
        put("nScaleCqtLibOutcome", outcome("CQT", "librosa"))
    safe(t10v, "nScaleCqtOutcome", "nScaleErbOutcome", "nScaleNsgtOutcomes",
         "nScaleCqtLibOutcome")

    # T10 in the previous run (at f5edebe, kept in logs/): how far the longest
    # constant-Q point moved between two complete runs that share nsgt's code.
    def t10p():
        from _common import ROOT
        f = ROOT / "logs" / "previous_pin_f5edebe" / "results" / "t10_scaling.json"
        if not f.exists():
            # only the paper's bundle keeps the earlier run's results (the
            # harness in the cool-frames repository does not); not an input
            # of this run, so marked as absent rather than missing
            print(f"  (no {f.relative_to(ROOT)}: the comparison with the f5edebe run is skipped)")
            for n in ("nScaleCqtRatioPrev", "nScaleNsgtCqtDrift", "nScaleCfCqtDrift"):
                put(n, "---")
            return
        prev = json.loads(f.read_text())["result"]

        def at_max(d, lib):
            rec = next(r for r in d["families"]["cqt12"] if r["lib"] == lib)
            p = max((p for p in rec["points"] if "analysis" in p), key=lambda p: p["L"])
            return p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
        now = t["t10_scaling"]
        put("nScaleCqtRatioPrev", f"{at_max(prev, 'cool-frames') / at_max(prev, 'nsgt'):.2f}")
        put("nScaleNsgtCqtDrift",
            f"{100 * abs(at_max(now, 'nsgt') / at_max(prev, 'nsgt') - 1):.0f}")
        put("nScaleCfCqtDrift",
            f"{100 * abs(at_max(now, 'cool-frames') / at_max(prev, 'cool-frames') - 1):.0f}")
    safe(t10p, "nScaleCqtRatioPrev", "nScaleNsgtCqtDrift", "nScaleCfCqtDrift")

    # ---- T11 / T12 -----------------------------------------------------------
    def t11():
        c = t["t11_verdict"]["counts"]
        for k, v in c.items():
            put("nCount" + k.title(), str(v))
        put("nCountAll", str(sum(c.values())))
        bl = t["t11_verdict"].get("counts_by_comparand", {})
        put("nCountWinHybra", str(bl.get("hybra", {}).get("win", 0)))
        f = t["t12_findings"]["findings"]
        put("nFindings", str(len(f)))
        put("nFindingsCf", str(sum(1 for r in f if r["library"] == "cool-frames")))
        n_fixed = sum(1 for r in f if r["source"].startswith("t12 (fixed"))
        put("nFindingsFixed", str(n_fixed))
        put("nFindingsFixedFirst",
            str(sum(1 for r in f if r["source"].startswith("t12 (fixed before"))))
        put("nFindingsFixedSince",
            str(sum(1 for r in f if r["source"].startswith("t12 (fixed after the f5edebe"))))
        put("nFindingsFixedRuns",
            str(sum(1 for r in f if r["source"].startswith(("t12 (fixed before",
                                                              "t12 (fixed after the f5edebe")))))
        put("nFindingsFixedLatest",
            str(sum(1 for r in f if r["source"].startswith("t12 (fixed after the 5d4c2b3"))))
        put("nFindingsCfOpen",
            str(sum(1 for r in f if r["library"] == "cool-frames") - n_fixed))
    safe(t11, "nCountWin")

    # ---- T12: defects fixed during the benchmark, at 1f581bc and at the pin ---
    def t12f():
        f0 = t["t12_findings"]["followup_probes_1f581bc"]
        f1 = t["t12_findings"]["followup_probes"]
        r = f0["reassign"][0]
        put("nReassignToneHz", f"{r['f0']:.0f}")
        put("nReassignLandsHz", f"{r['channel_hz']:.0f}")
        put("nReassignNowHz", f"{f1['reassign'][0]['channel_hz']:.0f}")
        for key, tag in (("audfilters_erb", "Erb"), ("audfilters_mel", "Mel"),
                         ("waveletfilters", "Wav")):
            put(f"nEdgeShare{tag}", f"{100*f0[key]['edge_share']:.0f}")
            put(f"nEdgeSave{tag}", f"{100*(1 - f1[key]['coeffs']/f0[key]['coeffs']):.0f}")
        put("nCqtFracErr", sci(f0["cqt_fractional"]["roundtrip_err"]))
        put("nCqtFracErrNow", sci(f1["cqt_fractional"]["roundtrip_err"]))
        put("nSyncTimeChange", f"{100*f0['synchrosqueeze']['time_marginal_change']:.0f}")
        r0 = [e["ratio"] for e in f0["readme_path"]]
        r1 = [e["ratio"] for e in f1["readme_path"]]
        put("nReadmeBeforeMin", x(min(r0)))
        put("nReadmeBeforeMax", x(max(r0)))
        put("nReadmeNowMin", x(min(r1)))
        put("nReadmeNowMax", x(max(r1)))
    safe(t12f, "nReassignToneHz", "nReassignLandsHz", "nReassignNowHz", "nEdgeShareErb",
         "nEdgeShareMel", "nEdgeShareWav", "nEdgeSaveErb", "nEdgeSaveMel", "nEdgeSaveWav",
         "nCqtFracErr", "nCqtFracErrNow", "nSyncTimeChange", "nReadmeBeforeMin",
         "nReadmeBeforeMax", "nReadmeNowMin", "nReadmeNowMax")

    # ---- T12: items the f5edebe run left open, at f5edebe and at the pin ------
    def t12o():
        o0 = t["t12_findings"]["open_items_probes_f5edebe"]
        o1 = t["t12_findings"]["open_items_probes"]

        def gab(v, **kw):
            return next(p for p in v if p["params"] == kw)
        for tag, o in (("Before", o0), ("Now", o1)):
            put(f"nGab{tag}Err", sci(gab(o["gabfilters"], M=1024, a=256)["roundtrip_err"]))
            eg = gab(o["gabfilters"], M=1024, a=256, window="gauss")["roundtrip_err"]
            put(f"nGab{tag}ErrGauss", f"{eg:.2f}" if eg >= 0.01 else sci(eg))
            put(f"nGab{tag}Kappa", f"{gab(o['gabfilters'], M=1024, a=256)['kappa_reported']:.4f}")
            d = o["dual"]
            put(f"nDual{tag}First", ms(d["first_s"]))
            put(f"nDual{tag}Repeat", ms(d["repeat_median_s"]))
            put(f"nDual{tag}RepeatMin", ms(d["repeat_min_s"]))
            put(f"nDual{tag}RepeatMax", ms(d["repeat_max_s"]))
            put(f"nDual{tag}Bins", f"{d['dual_bins_median']:.0f}")
            put(f"nSynth{tag}Ms", ms(d["synthesis_s"]))
            put(f"nGla{tag}First", ms(d["gla32_first_s"]))
            put(f"nGla{tag}Second", ms(d["gla32_second_s"]))
            q = o["dgtreal"]
            put(f"nDgt{tag}Ms", ms(q["analysis_s"] + q["synthesis_s"]))
        put("nBankBins", f"{o1['dual']['bank_bins_median']:.0f}")
        put("nSynthSlower", x(o1["dual"]["synthesis_s"] / o0["dual"]["synthesis_s"]))
        put("nDgtSpeedup", x((o0["dgtreal"]["analysis_s"] + o0["dgtreal"]["synthesis_s"])
                             / (o1["dgtreal"]["analysis_s"] + o1["dgtreal"]["synthesis_s"])))
        a0 = np.array([complex(*v) for v in o0["dgtreal"]["sample"]])
        a1 = np.array([complex(*v) for v in o1["dgtreal"]["sample"]])
        put("nDgtAgree", sci(float(np.max(np.abs(a1 - a0))) / o1["dgtreal"]["peak"], 0))
        r0, r1 = o0["rtisila"], o1["rtisila"]
        for tag, v in (("Before", r0["filter bank"]),
                       ("Win", r1["window"]),
                       ("Fb", r1["filter bank"])):
            put(f"nRtisila{tag}S", ms(v["time_s"]) if v["status"] == "finished" else r"\textbf{??}")
            put(f"nRtisila{tag}Db", f"${v['mrsc_db']:.1f}$" if v["status"] == "finished"
                else r"\textbf{??}")
    safe(t12o, "nGabBeforeErr", "nGabNowErr", "nDualBeforeRepeat", "nDualNowFirst",
         "nDgtBeforeMs", "nDgtNowMs", "nRtisilaBeforeS", "nRtisilaWinS", "nRtisilaFbS")

    # ---- T12: gabfilters against the DGT (G1), at 5d4c2b3 and at the pin -------
    def t12g():
        gb = t["t12_findings"]["gabfilters_band"]

        def pick(v, M):
            return next(p for p in v if p["params"]["M"] == M)
        for tag, v in (("Before", gb["at_5d4c2b3"]), ("Now", gb["at_pin"])):
            put(f"nGabBand{tag}Err", sci(pick(v, 1024)["magnitude_err_vs_dgtreal"], 0))
            put(f"nGabBand{tag}ErrSmall", sci(pick(v, 512)["magnitude_err_vs_dgtreal"], 0))
            put(f"nGabBand{tag}Kappa", f"{pick(v, 1024)['kappa_reported']:.4f}")
        put("nGabBandKept", f"{pick(gb['at_5d4c2b3'], 1024)['kept_band_spacings']:.0f}")
        put("nGabBandKeptSmall", f"{pick(gb['at_5d4c2b3'], 512)['kept_band_spacings']:.0f}")
        put("nGabBandL", str(pick(gb["at_pin"], 1024)["L"]))
    safe(t12g, "nGabBandBeforeErr", "nGabBandNowErr", "nGabBandBeforeErrSmall",
         "nGabBandNowErrSmall", "nGabBandBeforeKappa", "nGabBandNowKappa", "nGabBandKept",
         "nGabBandKeptSmall", "nGabBandL")

    lines = ["% Generated by W52_reproduce/src/t13_numbers.py -- do not edit.",
             "% Every macro is computed from results/*.json."]
    for k in sorted(MACROS):
        lines.append(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}")
    emit_tex("numbers", "\n".join(lines))
    for m in MISSING:
        print("MISSING:", m)
    emit("t13_numbers", {"macros": MACROS, "missing": MISSING},
         fills="every number quoted in the manuscript text",
         status="measured" if not MISSING else "partial")


if __name__ == "__main__":
    main()
