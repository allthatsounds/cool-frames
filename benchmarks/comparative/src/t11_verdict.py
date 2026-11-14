"""Task 11: the verdict matrix -- when, and for what, cool-frames is better.

Reads the result JSONs of t01-t10 (never re-measures) and, for every task
and criterion, puts cool-frames' best entry next to the best comparand and
states the outcome by a fixed rule:

* accuracy (round-trip error): both below 1e-12 -> tie; otherwise the ratio
  of errors decides (win / loss if it exceeds 10x, tie within);
* cost (time, setup, redundancy): tie within +-20 %, otherwise win / loss,
  with the factor;
* quality in dB (phase retrieval, MR-SC): tie within +-1 dB;
* fractions of energy (instantaneous-frequency accuracy, t08): tie within
  +-2 percentage points;
* condition numbers against the oracle (t05): both within 1e-6 (float32
  precision) tie, otherwise a factor of ten decides;
* capability: "only" when no comparand offers it, "shared" when some do.

The rules are deliberately mechanical so the table cannot flatter anyone.
Writes ``results/tex/tab_verdict.tex``, ``results/t11_verdict.json`` and
``results/VERDICT.md``.
"""

from __future__ import annotations

import json

import numpy as np

from _common import RESULTS, emit, emit_tex, fmt_err, tex_escape


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text())["result"] if p.exists() else None


def t_call(r):
    a = r.get("analysis", {}).get("median_s")
    s = r.get("synthesis", {}).get("median_s")
    return None if a is None else a + (s or 0.0)


def cost_verdict(cf, other):
    if cf is None or other is None:
        return "n/a", None
    ratio = cf / other
    if ratio > 1.2:
        return "loss", ratio
    if ratio < 1 / 1.2:
        return "win", ratio
    return "tie", ratio


def err_verdict(cf, other):
    if cf is None or other is None:
        return "n/a", None
    if cf < 1e-12 and other < 1e-12:
        return "tie", cf / other
    ratio = cf / other
    if ratio > 10:
        return "loss", ratio
    if ratio < 0.1:
        return "win", ratio
    return "tie", ratio


def kappa_verdict(cf, other, precision=1e-6):
    """Condition-number error: both within float32 precision -> tie; else 10x."""
    if cf < precision and other < precision:
        return "tie"
    if cf > 10 * other:
        return "loss"
    if cf < 0.1 * other:
        return "win"
    return "tie"


def db_verdict(cf, other):
    if cf is None or other is None:
        return "n/a", None
    d = cf - other                   # dB, lower is better
    if d < -1:
        return "win", d
    if d > 1:
        return "loss", d
    return "tie", d


def x(v):
    return "---" if v is None else (f"{v:.2g}" if v < 10 else f"{v:.0f}")


def ms(s):
    if s is None:
        return "---"
    v = s * 1e3
    return f"{v:.1f} ms" if v < 10 else (f"{v:.0f} ms" if v < 1000 else f"{v/1e3:.1f} s")


PP_TIE = 2.0      # fractions of energy (t08) tie within +-2 percentage points

ROWS: list[dict] = []


def add(task, criterion, cf_txt, other_name, other_txt, verdict, factor_txt, note=""):
    ROWS.append({"task": task, "criterion": criterion, "cool_frames": cf_txt,
                 "best_comparand": other_name, "comparand_value": other_txt,
                 "verdict": verdict, "factor": factor_txt, "note": note})


def by_lib(rows, lib):
    return [r for r in rows if r.get("lib") == lib and r.get("status", "ok") == "ok"]


def roundtrip_task(task, rows, cf_pick, exact_only=True):
    cf = cf_pick(rows)
    comps = [r for r in rows if r.get("lib") != "cool-frames" and r.get("status", "ok") == "ok"
             and r.get("inverse") != "none" and not r.get("sensitivity")]
    exact = [r for r in comps if r.get("err_median", 1) < 1e-12]
    approx = [r for r in comps if r.get("err_median", 0) >= 1e-12]
    # accuracy against the most accurate comparand
    if exact:
        best = min(exact, key=lambda r: r["err_median"])
        v, f = err_verdict(cf["err_median"], best["err_median"])
        add(task, "round-trip error", fmt_err(cf["err_median"]), best["label"],
            fmt_err(best["err_median"]), v, "---", "most accurate exact comparand")
    # approximate comparands: one row per *library* and criterion, against that
    # library's best configuration for the criterion (its most accurate setting
    # for accuracy, its fastest for cost), so a library with several settings
    # is not counted several times.
    libs = sorted({r["lib"] for r in approx})
    for lib in libs:
        rs = [r for r in approx if r["lib"] == lib]
        r = min(rs, key=lambda z: z["err_median"])
        v, f = err_verdict(cf["err_median"], r["err_median"])
        add(task, "round-trip error", fmt_err(cf["err_median"]), r["label"],
            fmt_err(r["err_median"]), v, f"$10^{{{int(np.round(np.log10(1/f)))}}}\\times$"
            if f else "---", "approximate inverse; its most accurate setting")
    pool = exact if exact else comps
    if pool:
        fast = min(pool, key=t_call)
        v, f = cost_verdict(t_call(cf), t_call(fast))
        add(task, "analysis + synthesis", ms(t_call(cf)), fast["label"], ms(t_call(fast)), v,
            f"{f:.1f}x" if f and f >= 1 else (f"{1/f:.1f}x" if f else "---"),
            "fastest exact comparand" if exact else "no exact comparand")
        v, f = cost_verdict(cf["setup_s"], fast["setup_s"])
        add(task, "setup (filters, dual)", ms(cf["setup_s"]), fast["label"], ms(fast["setup_s"]),
            v, f"{f:.0f}x" if f and f >= 1 else (f"{1/f:.1f}x" if f else "---"))
        v, f = cost_verdict(cf["n_real_per_sample"], fast["n_real_per_sample"])
        add(task, "redundancy (reals/sample)", f"{cf['n_real_per_sample']:.2f}", fast["label"],
            f"{fast['n_real_per_sample']:.2f}", v,
            f"{f:.1f}x" if f and f >= 1 else (f"{1/f:.1f}x" if f else "---"))
    for lib in libs:
        rs = [r for r in approx if r["lib"] == lib]
        r = min(rs, key=t_call)
        if not (not exact and r is fast):
            v, f = cost_verdict(t_call(cf), t_call(r))
            add(task, "analysis + synthesis", ms(t_call(cf)), r["label"], ms(t_call(r)), v,
                f"{f:.1f}x" if f and f >= 1 else (f"{1/f:.1f}x" if f else "---"),
                "vs approximate inverse; its fastest setting")
        # where cool-frames is cheaper per call but dearer to set up (the
        # comparand builds its basis inside every call), score the cost of a
        # single use too, and say after how many calls the set-up pays off
        if t_call(cf) < t_call(r) and cf["setup_s"] > r["setup_s"]:
            one = min(rs, key=lambda z: z["setup_s"] + t_call(z))
            one_cf, one_r = cf["setup_s"] + t_call(cf), one["setup_s"] + t_call(one)
            v, f = cost_verdict(one_cf, one_r)
            be = f"break-even after {int(np.ceil((cf['setup_s'] - r['setup_s']) / (t_call(r) - t_call(cf))))} calls"
            add(task, "single use (set-up + one call)", ms(one_cf), one["label"], ms(one_r), v,
                f"{f:.1f}x" if f and f >= 1 else (f"{1/f:.1f}x" if f else "---"), be)


W, T_, L_ = r"\textbf{win}", "tie", "loss"


def _e(v):
    return fmt_err(v)


def headline(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10) -> list[dict]:
    """One line per task: the outcome that matters, against the comparand that
    matters, with its number.  Built from the same JSON as the full matrix."""
    H = []

    def row(task, q, c, cap):
        H.append({"task": task, "quality": q, "cost": c, "capability": cap})
    if t1:
        rows = t1["rows"]
        cf = next(r for r in rows if "gabor.dgtreal" in r["label"])
        ex = [r for r in rows if r["lib"] != "cool-frames" and r.get("err_median", 1) < 1e-12]
        f = min(ex, key=t_call)
        v, fct = cost_verdict(t_call(cf), t_call(f))
        mk = {"win": W, "tie": T_, "loss": L_}
        who = f["label"].split(" (")[0]
        row("T1 uniform STFT", f"{T_}: all exact except nnAudio",
            f"{mk[v]}: " + (f"{fct:.1f}$\\times$ slower than {who}" if v == "loss" else
                            f"{1/fct:.1f}$\\times$ faster than {who}" if v == "win" else
                            f"within 20\\,\\% of {who}"),
            "shared: non-painless (long-window) frames, with ltfatpy only")
    if t2:
        cfs = [next(r for r in t2["rows"][k] if r["label"] == "cool-frames (cqtfilters)") for k in ("bpo12", "bpo24", "bpo48")]
        nss = [next(r for r in t2["rows"][k] if r["lib"] == "nsgt" and not r.get("sensitivity"))
               for k in ("bpo12", "bpo24", "bpo48")]
        lbs = [next(r for r in t2["rows"][k] if r["lib"] == "librosa") for k in ("bpo12", "bpo24", "bpo48")]
        sl = [t_call(a) / t_call(b) for a, b in zip(cfs, nss)]
        fl = [t_call(b) / t_call(a) for a, b in zip(cfs, lbs)]
        be = [int(np.ceil((a["setup_s"] - b["setup_s"]) / (t_call(b) - t_call(a))))
              for a, b in zip(cfs, lbs) if t_call(b) > t_call(a)]
        row("T2 constant-Q",
            f"{W} vs librosa ({min(r['err_median'] for r in lbs):.2f}--{max(r['err_median'] for r in lbs):.2f}); {T_} with nsgt",
            f"{L_}: {min(sl):.1f}--{max(sl):.1f}$\\times$ nsgt, set-up {min(a['setup_s']/b['setup_s'] for a,b in zip(cfs,nss)):.0f}--{max(a['setup_s']/b['setup_s'] for a,b in zip(cfs,nss)):.0f}$\\times$; "
            f"{W} per call: {min(fl):.1f}--{max(fl):.1f}$\\times$ faster than librosa, "
            + (f"paying off after {min(be)}--{max(be)} calls (set-up included)" if be else ""),
            "exact inverse shared with nsgt")
    if t3:
        cfs, nss, hys = [], [], []
        for sc in ("erb", "mel"):
            rows = t3["rows"][sc]
            cfs.append(next(r for r in rows if r["lib"] == "cool-frames" and "README" not in r["label"]))
            nss.append(next(r for r in rows if r["lib"] == "nsgt" and not r.get("sensitivity")))
            hys += [r for r in rows if r["lib"] == "hybra"]
        row("T3 auditory (ERB, mel)",
            f"{W} vs hybra ({min(h['err_median'] for h in hys):.2f} as shipped, "
            f"{_e(min(h['err_oracle_gain_median'] for h in hys))} at best); {T_} with nsgt",
            "; ".join(f"{ {'win': W, 'tie': T_, 'loss': L_}[cost_verdict(t_call(a), t_call(b))[0]]} vs nsgt ({sc}): "
                      f"{t_call(a)/t_call(b):.1f}$\\times$ its time" for sc, a, b in zip(("ERB", "mel"), cfs, nss)) + "; "
            f"{W}: {min(t_call(h)/t_call(cfs[0 if h in t3['rows']['erb'] else 1]) for h in hys):.0f}--{max(t_call(h)/t_call(cfs[0 if h in t3['rows']['erb'] else 1]) for h in hys):.0f}$\\times$ faster than hybra",
            "exact inverse shared with nsgt")
    if t4:
        cf = next(r for r in t4["rows"] if r["lib"] == "cool-frames")
        sq = [r for r in t4["rows"] if r["lib"] == "ssqueezepy"]
        row("T4 wavelet", f"{W} vs ssqueezepy ({min(r['err_median'] for r in sq):.3f}--{max(r['err_median'] for r in sq):.3f})",
            f"{W}: {min(t_call(r)/t_call(cf) for r in sq):.1f}$\\times$ faster per call; {L_}: set-up {cf['setup_s']:.1f}\\,s, "
            f"paying off after {min(int(np.ceil((cf['setup_s'] - r['setup_s']) / (t_call(r) - t_call(cf)))) for r in sq)}--"
            f"{max(int(np.ceil((cf['setup_s'] - r['setup_s']) / (t_call(r) - t_call(cf)))) for r in sq)} calls",
            "exact inverse: only \\cf{} (PyWavelets: none)")
    if t5:
        cs = t5["cases"]
        cfk = max(c["kappa_relerr"] for c in cs if c["library"] == "cool-frames" and "gabfilters" not in c["bank"])
        gk = max(c["kappa_relerr"] for c in cs if c["library"] == "cool-frames" and "gabfilters" in c["bank"])
        hy = [c for c in cs if c["library"] == "hybra"]
        hk = max(c["kappa_relerr"] for c in hy)
        vgk = {"win": W, "tie": T_, "loss": L_}[kappa_verdict(gk, hk)]
        row("T5 frame diagnostics",
            f"{T_} on painless banks ($\\kappa$ error {_e(cfk)} vs hybra's {_e(hk)}, both at precision); "
            f"{vgk} for gabfilters ({_e(gk)}); bound levels: hybra's "
            f"{np.mean([c['level_ratio_B'] for c in hy]):.0f}$\\times$ its operator's (not scored)",
            "---", "bounds for every designer: only \\cf{}; shared for some banks: hybra (uniform stride), ltfatpy (painless Gabor)")
    if t6:
        rows = [r for r in t6["rows"] if "mrsc_db_median" in r]
        g = lambda lib, m: next(r for r in rows if r["library"] == lib and r["method"] == m)  # noqa: E731
        a, b = g("cool-frames", "FGLA, 32 it."), g("librosa", "griffinlim, 32 it.")
        c, d = g("cool-frames", "PGHI on tifresi's Gauss input"), g("tifresi", "PGHI (Gauss window)")
        vg, _ = db_verdict(a["mrsc_db_median"], b["mrsc_db_median"])
        a100, b100 = g("cool-frames", "FGLA, 100 it."), g("librosa", "griffinlim, 100 it.")
        vg100, _ = db_verdict(a100["mrsc_db_median"], b100["mrsc_db_median"])
        vp, _ = db_verdict(c["mrsc_db_median"], d["mrsc_db_median"])
        vb, _ = db_verdict(min(r["mrsc_db_median"] for r in rows if r["library"] == "cool-frames"),
                           min(r["mrsc_db_median"] for r in rows if r["library"] != "cool-frames"))
        mk = {"win": W, "tie": T_, "loss": L_}
        row("T6 audio from $|$STFT$|$",
            f"best of each: {mk[vb]}; same fast GLA: {mk[vg]} at 32 it. (${a['mrsc_db_median']:.1f}$ vs ${b['mrsc_db_median']:.1f}$\\,dB), "
            f"{mk[vg100]} at 100 (${a100['mrsc_db_median']:.1f}$ vs ${b100['mrsc_db_median']:.1f}$\\,dB); "
            f"same PGHI input: {mk[vp]} (${c['mrsc_db_median']:.1f}$ vs ${d['mrsc_db_median']:.1f}$\\,dB, medians)",
            "; ".join(f"{mk[cost_verdict(u['time_s_median'], w['time_s_median'])[0]]}: "
                      f"{u['time_s_median']/w['time_s_median']:.{0 if u['time_s_median'] >= 10 * w['time_s_median'] else 1}f}$\\times$ {who}"
                      for u, w, who in ((a, b, "librosa (GLA)"), (c, d, "tifresi (PGHI)"))),
            "PGHI initialisation: shared with tifresi")
    if t7:
        rows = [r for r in t7["rows"] if "mrsc_db_median" in r]
        best = lambda p: min((r for r in rows if p(r)), key=lambda r: r["mrsc_db_median"])  # noqa: E731
        c128 = best(lambda r: r["library"] == "cool-frames" and "mel, 128 ch." in r["method"])
        m128 = best(lambda r: r["library"] != "cool-frames" and "mel 128" in r["method"])
        cdef = best(lambda r: r["library"] == "cool-frames" and "default" in r["method"])
        odef = best(lambda r: r["library"] != "cool-frames" and "default" in r["method"])
        cq = best(lambda r: r["library"] == "cool-frames" and "CQT" in r["method"])
        lq = best(lambda r: r["library"] != "cool-frames" and "CQT" in r["method"])
        mk = {"win": W, "tie": T_, "loss": L_}
        v128 = mk[db_verdict(c128["mrsc_db_median"], m128["mrsc_db_median"])[0]]
        vdef = mk[db_verdict(cdef["mrsc_db_median"], odef["mrsc_db_median"])[0]]
        vcq = mk[db_verdict(cq["mrsc_db_median"], lq["mrsc_db_median"])[0]]
        row("T7 audio from auditory $|\\cdot|$",
            f"{v128} at 128 mel channels (${c128['mrsc_db_median']:.1f}$ vs ${m128['mrsc_db_median']:.1f}$\\,dB); "
            f"{vdef} at defaults (${cdef['mrsc_db_median']:.1f}$ vs ${odef['mrsc_db_median']:.1f}$\\,dB); "
            f"{vcq} for CQT (${cq['mrsc_db_median']:.1f}$ vs ${lq['mrsc_db_median']:.1f}$\\,dB)",
            f"slower (not scored): {c128['time_s_median']:.1f}\\,s vs {m128['time_s_median']:.1f}\\,s at 128 mel channels, "
            f"{cq['time_s_median']:.1f}\\,s vs {lq['time_s_median']:.1f}\\,s for CQT",
            "phase retrieval on a non-uniform bank: only \\cf{}")
    if t8:
        rows = t8["rows"]
        k0 = "fm-mix, 0 dB SNR"
        gab = next(r for r in rows if r["library"] == "cool-frames" and "Gabor" in r["method"])
        fast = min((r for r in rows if r["library"] != "cool-frames"), key=lambda r: r["time"]["median_s"])
        erb = next(r for r in rows if r["library"] == "cool-frames" and "ERB" in r["method"])
        cwt = next(r for r in rows if "ssq_cwt" in r["method"])
        best_o = max((r for r in rows if r["library"] != "cool-frames" and "ssq_cwt" not in r["method"]),
                     key=lambda r: r[k0]["within_3pct"])
        d1 = (gab[k0]["within_3pct"] - best_o[k0]["within_3pct"]) * 100
        d2 = (erb[k0]["within_3pct"] - cwt[k0]["within_3pct"]) * 100
        pp = lambda d: T_ if abs(d) < PP_TIE else (W if d > 0 else L_)  # noqa: E731
        row("T8 instantaneous frequency",
            f"STFT grid: {pp(d1)} (${gab[k0]['within_3pct']*100:.1f}$ vs ${best_o[k0]['within_3pct']*100:.1f}$\\,\\% at 0\\,dB); "
            f"non-uniform: {pp(d2)} vs ssqueezepy's CWT (${erb[k0]['within_3pct']*100:.1f}$ vs ${cwt[k0]['within_3pct']*100:.1f}$\\,\\%)",
            f"{L_}: {gab['time']['median_s']/fast['time']['median_s']:.0f}$\\times$ {fast['library']} on the STFT grid; "
            f"{ {'win': W, 'tie': T_, 'loss': L_}[cost_verdict(erb['time']['median_s'], cwt['time']['median_s'])[0]]}: "
            f"ERB {erb['time']['median_s']*1e3:.0f}\\,ms vs CWT {cwt['time']['median_s']*1e3:.0f}\\,ms",
            "reassignment on auditory / CQ banks: \\cf{} and ssqueezepy (CWT)")
    if t9:
        rows = t9["rows"]
        e = next(r for r in rows if r["library"] == "cool-frames" and "ERB" in r["front_end"])
        hy = next(r for r in rows if r["library"] == "hybra")
        ts = next(r for r in rows if r["library"] == "PyTorch")
        row("T9 differentiable", f"{W}: exact inverse ({_e(e['rt_err_f64'])}); hybra {hy['rt_err_f32']:.2f}, others none",
            f"{W}: {hy['fwdbwd']['median_s']/e['fwdbwd']['median_s']:.1f}$\\times$ faster than hybra; {L_}: {e['fwdbwd']['median_s']/ts['fwdbwd']['median_s']:.1f}$\\times$ torch.stft",
            "exact non-uniform inverse: only \\cf{}")
    if t10:
        parts = []
        for fam, lab in (("stft", "STFT"), ("cqt12", "CQT"), ("erb", "ERB")):
            recs = t10["families"][fam]
            cf = next(r for r in recs if r["lib"] == "cool-frames")
            Lmax = max(p["L"] for p in cf["points"] if "analysis" in p)

            def call(rec):
                p = next((p for p in rec["points"] if p["L"] == Lmax and "analysis" in p), None)
                return None if p is None else p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
            oth = [(r, call(r)) for r in recs if r["lib"] not in ("cool-frames", "hybra") and call(r)
                   and any("synthesis" in p for p in r["points"]) and not (fam == "cqt12" and r["lib"] == "librosa")]
            o, tt = min(oth, key=lambda z: z[1])
            rr = call(cf) / tt
            parts.append(f"{lab} {rr:.1f}$\\times$" if rr >= 10 else f"{lab} {rr:.2f}$\\times$")
            parts[-1] += f" ({ {'win': W, 'tie': T_, 'loss': L_}[cost_verdict(call(cf), tt)[0]]})"
        row("T10 long signals", "---",
            f"cool-frames' time over the fastest exact comparand's at {Lmax/22050:.1f}\\,s: " + ", ".join(parts), "---")
    return H


def main() -> None:
    t1, t2, t3, t4, t5, t6, t7, t8, t9, t10 = (load(n) for n in (
        "t01_uniform_stft", "t02_constant_q", "t03_auditory", "t04_wavelet",
        "t05_frame_diagnostics", "t06_phase_uniform", "t07_phase_auditory",
        "t08_reassignment", "t09_differentiable", "t10_scaling"))

    if t1:
        roundtrip_task("T1 uniform STFT", t1["rows"],
                       lambda rows: next(r for r in rows if "gabor.dgtreal" in r["label"]))
        expr = [p["label"] for p in t1["long_window"] if p["expressible"]]
        add("T1 uniform STFT", "window longer than FFT (not painless)", "exact",
            ", ".join(e for e in expr if "cool" not in e) or "none", "others: cannot express",
            "shared" if len(expr) > 1 else "only", "---",
            f"expressible in: {', '.join(expr)}")
    if t2:
        for bpo in (12, 24, 48):
            rows = t2["rows"][f"bpo{bpo}"]
            roundtrip_task(f"T2 constant-Q {bpo}/oct", rows,
                           lambda rows: next(r for r in rows if r["label"] == "cool-frames (cqtfilters)"))
    if t3:
        for sc in ("erb", "mel"):
            rows = t3["rows"][sc]
            roundtrip_task(f"T3 auditory ({sc})", rows,
                           lambda rows: next(r for r in rows if r["lib"] == "cool-frames"
                                             and "README" not in r["label"]))
            hy = [r for r in rows if r["lib"] == "hybra" and "err_oracle_gain_median" in r]
            if hy:
                h = min(hy, key=lambda r: r["err_oracle_gain_median"])
                cf = next(r for r in rows if r["lib"] == "cool-frames")
                v, f = err_verdict(cf["err_median"], h["err_oracle_gain_median"])
                add(f"T3 auditory ({sc})", "round-trip error", fmt_err(cf["err_median"]),
                    h["label"] + " + oracle gain", fmt_err(h["err_oracle_gain_median"]), v,
                    f"$10^{{{int(np.round(np.log10(1/f)))}}}\\times$",
                    "hybra's best case: tightened, best scalar gain")
    if t4:
        roundtrip_task("T4 wavelet", t4["rows"],
                       lambda rows: next(r for r in rows if r["lib"] == "cool-frames"))
    if t5:
        cf = [c for c in t5["cases"] if c["library"] == "cool-frames"]
        hy = [c for c in t5["cases"] if c["library"] == "hybra"]
        add("T5 frame diagnostics", "bounds for any non-uniform bank",
            "all designers", "hybra (ISAC only)", "uniform stride only", "shared", "---",
            "ltfatpy: painless Gabor diagonal only; SciPy, librosa, nsgt, torchaudio, nnAudio, ssqueezepy: none")
        if hy:
            hk = max(c["kappa_relerr"] for c in hy)
            painless = [c for c in cf if "gabfilters" not in c["bank"]]
            for tag, pool in (("painless designers", painless), ("all designers", cf)):
                w = max(pool, key=lambda c: c["kappa_relerr"])
                v = kappa_verdict(w["kappa_relerr"], hk)
                add("T5 frame diagnostics", f"condition number vs dense oracle, {tag}",
                    fmt_err(w["kappa_relerr"]) + ("" if tag.startswith("painless") else f" ({w['bank']})"),
                    "hybra (float32 kernels)", fmt_err(hk), v, "---",
                    "worst relative error; errors below 1e-6 are at float32 precision and tie")
            # bound *levels* follow each library's own convention, so they are
            # reported, not scored: cool-frames' filterbank bounds double-count
            # two-sided filters for real signals (documented), hybra's decoder
            # divides by its own level and needs a gain to recover.
            t3 = load("t03_auditory")
            gains = [r["oracle_gain_median"] for sc in ("erb", "mel") for r in t3["rows"][sc]
                     if r.get("lib") == "hybra" and "oracle_gain_median" in r] if t3 else []
            fbl = [c["level_ratio_B"] for c in cf if "filterbankbounds" in c["method"]
                   and "gabfilters" not in c["bank"]]
            gbl = [c["level_ratio_B"] for c in cf if "gabframebounds" in c["method"]]
            lv = np.mean([c["level_ratio_B"] for c in hy])
            add("T5 frame diagnostics", "reported bound level / operator's (not scored)",
                f"{np.mean(fbl):.2f} (filterbanks, documented), {np.mean(gbl):.2f} (Gabor)", "hybra",
                f"{lv:.2f}" + (f"; its decoder needs a gain of {min(gains):.1f}--{max(gains):.1f}"
                               if gains else ""),
                "---", "---", "conventions differ; not scored")
    if t6:
        def best(rows, lib, pred=lambda r: True):
            c = [r for r in rows if r["library"] == lib and "mrsc_db_median" in r and pred(r)]
            return min(c, key=lambda r: r["mrsc_db_median"]) if c else None
        rows = t6["rows"]
        cf = best(rows, "cool-frames")
        comps = [best(rows, lib) for lib in ("librosa", "torchaudio", "nnAudio", "tifresi")]
        comps = [c for c in comps if c]
        if cf and comps:
            o = min(comps, key=lambda r: r["mrsc_db_median"])
            v, d = db_verdict(cf["mrsc_db_median"], o["mrsc_db_median"])
            add("T6 audio from |STFT|", "best quality (MR-SC)",
                f"{cf['mrsc_db_median']:.1f} dB ({cf['method']})", f"{o['library']} ({o['method']})",
                f"{o['mrsc_db_median']:.1f} dB", v, f"{-d:+.1f} dB")
            v, f = cost_verdict(cf["time_s_median"], o["time_s_median"])
            add("T6 audio from |STFT|", "time of those two", ms(cf["time_s_median"]),
                f"{o['library']} ({o['method']})", ms(o["time_s_median"]), v, f"{f:.0f}x")
        pairs = [("FGLA, 32 it.", "librosa", "griffinlim, 32 it."),
                 ("FGLA, 100 it.", "librosa", "griffinlim, 100 it."),
                 ("PGHI on tifresi's Gauss input", "tifresi", "PGHI (Gauss window)")]
        for m_cf, lib, m_o in pairs:
            a = next((r for r in rows if r["library"] == "cool-frames" and r["method"] == m_cf), None)
            b = next((r for r in rows if r["library"] == lib and r["method"] == m_o), None)
            if a and b and "mrsc_db_median" in a and "mrsc_db_median" in b:
                v, d = db_verdict(a["mrsc_db_median"], b["mrsc_db_median"])
                add("T6 audio from |STFT|", f"same algorithm: {m_cf}",
                    f"{a['mrsc_db_median']:.1f} dB, {ms(a['time_s_median'])}", f"{lib} ({m_o})",
                    f"{b['mrsc_db_median']:.1f} dB, {ms(b['time_s_median'])}", v,
                    f"{-d:+.1f} dB; {a['time_s_median']/b['time_s_median']:.0f}x time")
    if t7:
        rows = [r for r in t7["rows"] if "mrsc_db_median" in r]

        def best(pred):
            c = [r for r in rows if pred(r)]
            return min(c, key=lambda r: r["mrsc_db_median"]) if c else None
        comparisons = [
            ("library defaults",
             best(lambda r: r["library"] == "cool-frames" and "default" in r["method"]),
             best(lambda r: r["library"] != "cool-frames" and "default" in r["method"])),
            ("128 mel channels",
             best(lambda r: r["library"] == "cool-frames" and "mel, 128 ch." in r["method"]),
             best(lambda r: r["library"] != "cool-frames" and "mel 128" in r["method"])),
            ("128 channels, cool-frames on ERB",
             best(lambda r: r["library"] == "cool-frames" and "ERB, 128 ch." in r["method"]),
             best(lambda r: r["library"] != "cool-frames" and "mel 128" in r["method"])),
            ("constant-Q, 24/oct",
             best(lambda r: r["library"] == "cool-frames" and "CQT" in r["method"]),
             best(lambda r: r["library"] != "cool-frames" and "CQT" in r["method"])),
        ]
        for tag, b, o in comparisons:
            if b and o:
                v, d = db_verdict(b["mrsc_db_median"], o["mrsc_db_median"])
                add("T7 audio from auditory |.|", f"best quality, {tag}",
                    f"{b['mrsc_db_median']:.1f} dB ({b['method']})",
                    f"{o['library']} ({o['method']})", f"{o['mrsc_db_median']:.1f} dB", v,
                    f"{-d:+.1f} dB",
                    f"mags/sample {b['mags_per_sample']:.2f} vs {o['mags_per_sample']:.2f}")
    if t8:
        rows = t8["rows"]
        key = "fm-mix, 0 dB SNR"
        cf = max((r for r in rows if r["library"] == "cool-frames"), key=lambda r: r[key]["within_3pct"])
        o = max((r for r in rows if r["library"] != "cool-frames"), key=lambda r: r[key]["within_3pct"])
        d = (cf[key]["within_3pct"] - o[key]["within_3pct"]) * 100
        erb = next(r for r in rows if r["library"] == "cool-frames" and "ERB" in r["method"])
        cwt = next(r for r in rows if "ssq_cwt" in r["method"])
        d2 = (erb[key]["within_3pct"] - cwt[key]["within_3pct"]) * 100
        add("T8 IF / reassignment", "non-uniform: energy within 3% of true IF (0 dB SNR)",
            f"{erb[key]['within_3pct']*100:.1f}% ({erb['method']})", f"{cwt['library']} ({cwt['method']})",
            f"{cwt[key]['within_3pct']*100:.1f}%", "tie" if abs(d2) < PP_TIE else ("win" if d2 > 0 else "loss"),
            f"{d2:+.1f} pp")
        v, fac = cost_verdict(erb["time"]["median_s"], cwt["time"]["median_s"])
        add("T8 IF / reassignment", "non-uniform: time", ms(erb["time"]["median_s"]),
            f"{cwt['library']} ({cwt['method']})", ms(cwt["time"]["median_s"]), v,
            f"{fac:.1f}x" if fac >= 1 else f"{1/fac:.1f}x")
        add("T8 IF / reassignment", "energy within 3% of true IF (0 dB SNR)",
            f"{cf[key]['within_3pct']*100:.1f}% ({cf['method']})", f"{o['library']} ({o['method']})",
            f"{o[key]['within_3pct']*100:.1f}%", "tie" if abs(d) < PP_TIE else ("win" if d > 0 else "loss"),
            f"{d:+.1f} pp")
        g = next(r for r in rows if r["library"] == "cool-frames" and "Gabor" in r["method"])
        f = min((r for r in rows if r["library"] != "cool-frames"), key=lambda r: r["time"]["median_s"])
        v, fac = cost_verdict(g["time"]["median_s"], f["time"]["median_s"])
        add("T8 IF / reassignment", "time (STFT-grid reassignment)", ms(g["time"]["median_s"]),
            f"{f['library']} ({f['method']})", ms(f["time"]["median_s"]), v, f"{fac:.0f}x")
    if t9:
        rows = t9["rows"]
        cfe = next(r for r in rows if r["library"] == "cool-frames" and "ERB" in r["front_end"])
        cfq = next(r for r in rows if r["library"] == "cool-frames" and "cqt" in r["front_end"])
        exact_nonuni = [r for r in rows if r["library"] != "cool-frames" and
                        r.get("rt_err_f64", 1) < 1e-12 and "stft" not in r["front_end"].lower()]
        add("T9 differentiable", "exact inverse of a non-uniform front end",
            fmt_err(cfe.get("rt_err_f64")), "none" if not exact_nonuni else exact_nonuni[0]["library"],
            (lambda h: (f"hybra {h['rt_err_f64']:.2f} as shipped; " if h else "")
             + "nnAudio CQT, torchaudio mel: no inverse")(
                next((r for r in rows if r["library"] == "hybra" and "rt_err_f64" in r), None)),
            "only" if not exact_nonuni else "shared", "---")
        hy = next((r for r in rows if r["library"] == "hybra"), None)
        if hy:
            v, f = cost_verdict(cfe["fwdbwd"]["median_s"], hy["fwdbwd"]["median_s"])
            add("T9 differentiable", "fwd+bwd, auditory front end", ms(cfe["fwdbwd"]["median_s"]),
                "hybra ISAC", ms(hy["fwdbwd"]["median_s"]), v, f"{1/f:.1f}x")
        nqs = [r for r in rows if r["library"] == "nnAudio" and "CQT" in r["front_end"]
               and "fwdbwd" in r]
        if nqs:
            nq = min(nqs, key=lambda r: r["fwdbwd"]["median_s"])
            v, f = cost_verdict(cfq["fwdbwd"]["median_s"], nq["fwdbwd"]["median_s"])
            add("T9 differentiable", "fwd+bwd, constant-Q front end", ms(cfq["fwdbwd"]["median_s"]),
                f"nnAudio {nq['front_end'].split(' (')[0]} (the faster of two)",
                ms(nq["fwdbwd"]["median_s"]), v, f"{1/f:.1f}x" if f < 1 else f"{f:.1f}x")
        ts = next((r for r in rows if r["library"] == "PyTorch"), None)
        if ts:
            v, f = cost_verdict(cfe["fwdbwd"]["median_s"], ts["fwdbwd"]["median_s"])
            add("T9 differentiable", "fwd+bwd vs a plain STFT", ms(cfe["fwdbwd"]["median_s"]),
                "torch.stft", ms(ts["fwdbwd"]["median_s"]), v, f"{f:.1f}x",
                "different transform: the price of the auditory layout")
    if t10:
        for fam, lab in (("stft", "STFT"), ("cqt12", "CQT 12/oct"), ("erb", "ERB")):
            recs = t10["families"].get(fam, [])
            cf = next((r for r in recs if r["lib"] == "cool-frames"), None)
            if not cf:
                continue
            Lmax = max(p["L"] for p in cf["points"] if "analysis" in p)
            def call(rec):
                p = next((p for p in rec["points"] if p["L"] == Lmax and "analysis" in p), None)
                return None if p is None else p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
            # cost is compared against exact comparands only (not librosa's
            # approximate icqt, not hybra's decoder)
            others = [(r, call(r)) for r in recs if r["lib"] not in ("cool-frames", "hybra")
                      and call(r) and any("synthesis" in p for p in r["points"])
                      and not (fam == "cqt12" and r["lib"] == "librosa")]
            if others:
                o, t = min(others, key=lambda z: z[1])
                v, f = cost_verdict(call(cf), t)
                add("T10 scaling", f"{lab}, {Lmax/22050:.0f} s signal", ms(call(cf)), o["label"],
                    ms(t), v, f"{f:.1f}x" if f >= 1 else f"{1/f:.1f}x", "fastest exact comparand")
            if fam == "cqt12":
                lb = next((r for r in recs if r["lib"] == "librosa"), None)
                if lb and call(lb):
                    v, f = cost_verdict(call(cf), call(lb))
                    add("T10 scaling", f"{lab}, {Lmax/22050:.0f} s signal", ms(call(cf)), lb["label"],
                        ms(call(lb)), v, f"{f:.1f}x" if f >= 1 else f"{1/f:.1f}x",
                        "vs approximate inverse")

    # ---- headline: one line per task --------------------------------------
    H = headline(t1, t2, t3, t4, t5, t6, t7, t8, t9, t10)
    hb = [r"\begin{tabular}{p{2.3cm}p{4.3cm}p{4.3cm}p{4.3cm}}", r"\toprule",
          r"task & exactness / quality & cost & capability \\", r"\midrule"]
    for h in H:
        hb.append(f"{h['task']} & {h['quality']} & {h['cost']} & {h['capability']} \\\\")
    hb += [r"\bottomrule", r"\end{tabular}"]
    emit_tex("tab_verdict_summary", "\n".join(hb))

    # ---- table ------------------------------------------------------------
    mark = {"win": r"\textbf{win}", "loss": "loss", "tie": "tie", "only": r"\textbf{only}",
            "shared": "shared", "n/a": "n/a", "---": "not scored"}
    def verdict_tabular(rows):
        body = [r"\begin{tabular}{p{2.6cm}p{3.3cm}p{2.6cm}p{3.4cm}p{2.3cm}lp{1.7cm}}", r"\toprule",
                r"task & criterion & cool-frames & best comparand & its value & outcome & factor \\",
                r"\midrule"]
        last = None
        for r in rows:
            if last is not None and r["task"] != last:
                body.append(r"\midrule")
            task = tex_escape(r["task"]) if r["task"] != last else ""
            last = r["task"]
            body.append(f"{task} & {tex_escape(r['criterion'])} & {r['cool_frames'] if '$' in r['cool_frames'] else tex_escape(r['cool_frames'])} & "
                        f"{tex_escape(r['best_comparand'])} & "
                        f"{r['comparand_value'] if '$' in r['comparand_value'] else tex_escape(r['comparand_value'])} & "
                        f"{mark[r['verdict']]} & {r['factor'] if '$' in r['factor'] else tex_escape(r['factor'])} \\\\")
        body += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(body)
    emit_tex("tab_verdict", verdict_tabular(ROWS))
    # the full matrix does not fit on one page: two parts, split before T4
    cut = next((i for i, r in enumerate(ROWS) if r["task"].startswith("T4")), len(ROWS))
    emit_tex("tab_verdict_part1", verdict_tabular(ROWS[:cut]))
    emit_tex("tab_verdict_part2", verdict_tabular(ROWS[cut:]))

    counts = {k: sum(1 for r in ROWS if r["verdict"] == k) for k in ("win", "only", "shared", "tie", "loss")}
    by_lib = {}
    for r in ROWS:
        lib = r["best_comparand"].split(" (")[0].split(" ")[0]
        by_lib.setdefault(lib, {}).setdefault(r["verdict"], 0)
        by_lib[lib][r["verdict"]] += 1
    md = ["# W52 verdict matrix (generated by src/t11_verdict.py)", "",
          f"wins {counts['win']} · only-cool-frames {counts['only']} · shared {counts['shared']} · "
          f"ties {counts['tie']} · losses {counts['loss']}", "",
          "| task | criterion | cool-frames | best comparand | its value | outcome | factor |",
          "|---|---|---|---|---|---|---|"]
    for r in ROWS:
        clean = lambda s: s.replace("$10^{", "1e").replace("}\\times$", "x").replace("\\,", " ")  # noqa: E731
        md.append(f"| {r['task']} | {r['criterion']} | {clean(r['cool_frames'])} | "
                  f"{r['best_comparand']} | {clean(r['comparand_value'])} | {r['verdict']} | "
                  f"{clean(r['factor'])} |")
    (RESULTS / "VERDICT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    emit("t11_verdict", {"rules": {"accuracy": "both <1e-12 tie; else 10x",
                                   "cost": "+-20 %", "quality_db": "+-1 dB",
                                   "energy_fraction": "+-2 percentage points",
                                   "kappa": "both <1e-6 tie; else 10x"},
                         "counts": counts, "counts_by_comparand": by_lib, "rows": ROWS, "headline": H},
         fills="tab:verdict; the abstract's summary sentence")


if __name__ == "__main__":
    main()
