"""Task 12: defects and surprises found while benchmarking -- in every library.

A comparison is only as fair as each library's worst bug lets it be, so the
defects found on the way are part of the result.  Most entries are read from
the other tasks' JSON; the ones that need their own measurement are measured
here.

cool-frames was benchmarked four times.  Seven defects found at commit
1f581bc (by the tasks themselves or by profiling their slow rows) were fixed
before the second run, at f5edebe (commits 1d0773b, 0b838f9 and f5edebe);
``followup_probes`` measures each of them.  That run left five cool-frames
items open, four of which were fixed before the third run, at 5d4c2b3
(commits 1c0bf3a to 5d4c2b3: ``gabfilters`` exact, the canonical dual
cached, RTISI-LA rewritten, the short-window DGT ported);
``open_items_probes`` measures those.  After the third run, a defect found
outside the benchmark -- ``gabfilters`` kept only M of the L bins of each
channel (cool-frames DEFECT_REGISTER G1) -- was fixed, with the Gabor closed
forms for a ``gabfilters`` bank's dual and bounds and its analysis and
synthesis through the DGT (with RTISI-LA's filter-bank engine and the phase
gradient), by bdbdc65, the pin of the fourth run;
``gabfilters_band_probe`` measures it.  ``main`` runs each
set on the pinned commit and -- in a child process, from
``env/cool-frames_<commit>.tar.gz`` -- on the commit the defects were
measured at, so the bundle shows both each defect and its fix.

Written to ``results/t12_findings.json`` and ``results/tex/tab_t12_findings.tex``.
"""

from __future__ import annotations

import json
import warnings

import numpy as np

from _common import FS, LS, RESULTS, bench, emit, emit_tex, quiet, relerr, tex_escape


def _dur(seconds: float) -> str:
    """A duration in s, or in ms below one second."""
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds*1e3:.0f} ms"


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text())["result"] if p.exists() else None


def gabfilters_probe():
    from cool_frames.filterbanks import (filterbank, filterbankbounds, filterbankdual,
                                         ifilterbank)
    from cool_frames.filters import gabfilters
    x = np.random.default_rng(20260919).standard_normal(LS)
    out = []
    for kw in (dict(M=512, a=128), dict(M=1024, a=256), dict(M=1024, a=128),
               dict(M=1024, a=256, window="gauss")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g, a, fc, L, info = gabfilters(FS, LS, **kw)
            gd = filterbankdual(g, a, L)
            A, B = filterbankbounds(g, a, L)
        err = relerr(x, ifilterbank(filterbank(x, g, a, L), gd, a, LS, real=True))
        out.append({"params": {k: v for k, v in kw.items()}, "roundtrip_err": err,
                    "kappa_reported": float(B / A)})
        print(f"  gabfilters {kw}: round trip {err:.2e}, reported kappa {B/A:.6f}")
    return out


def gabfilters_band_probe():
    """How far ``gabfilters`` is from the DGT it documents, at the
    benchmark's length.  Until cool-frames 6328f8b's parent f8ad9e0 it kept
    M of the L bins of each channel's transformed window -- M^2/L channel
    spacings -- so the bank drifted from ``dgtreal`` as L grew (cool-frames
    DEFECT_REGISTER G1, found on 2026-09-28 outside this benchmark).  The
    interior channels' magnitudes are compared with ``dgtreal``'s for the same
    energy-normalised Hann window, after the best common scale."""
    from cool_frames.filterbanks import filterbank, filterbankbounds
    from cool_frames.filters import firwin, gabfilters
    from cool_frames.gabor import dgtreal
    x = np.random.default_rng(20260928).standard_normal(LS)
    out = []
    for kw in (dict(M=1024, a=256), dict(M=512, a=128)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g, a, fc, L, info = gabfilters(FS, LS, **kw)
            A, B = filterbankbounds(g, a, L)
            xp = np.zeros(L)
            xp[:LS] = x
            c = np.abs(np.stack([np.ravel(cm) for cm in filterbank(xp, g, a, L)]))[1:-1]
            w = np.asarray(firwin("hann", kw["M"]), float)
            w = w / np.linalg.norm(w)
            C = np.abs(np.asarray(dgtreal(xp, w, kw["a"], kw["M"], L)))
        if C.shape[0] != kw["M"] // 2 + 1:
            C = C.T
        C = C[1:-1]
        s_fit = float(np.vdot(C, c).real / np.vdot(C, C).real)
        err = float(np.linalg.norm(c - s_fit * C) / np.linalg.norm(s_fit * C))
        kept = len(np.asarray(g[1]["H"])) / (L / kw["M"])
        out.append({"params": kw, "L": int(L), "kept_band_spacings": float(kept),
                    "magnitude_err_vs_dgtreal": err, "kappa_reported": float(B / A)})
        print(f"  gabfilters {kw}: kept band {kept:.1f} channel spacings, |c| vs dgtreal "
              f"{err:.1e}, reported kappa {B/A:.6f}")
    return out


def dual_probe():
    """What ``gla`` pays for the canonical dual of the benchmark's bank
    (gabfilters Hann 1024/256): the dual computed from scratch, then nine
    repeated calls (recomputed at f5edebe, taken from the cache since); how
    wide the dual is and what one synthesis with it costs; and two
    consecutive 32-iteration fast-GLA calls, the first of them on an empty
    cache -- what a user's first and second call cost."""
    import gc
    import time

    from cool_frames.filterbanks import filterbank, filterbankdual, filterbankwin, ifilterbank
    from cool_frames.filters import gabfilters
    from cool_frames.phase import gla

    from _common import SEED
    try:
        from cool_frames.numpy.filterbanks import _frame
        cache = getattr(_frame, "_FRAME_CACHE", None)
    except ImportError:
        cache = None

    def clear():
        if cache is not None:
            cache.clear()
        gc.collect()

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, time.perf_counter() - t0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, a, fc, L, info = gabfilters(FS, LS, M=1024, a=256)
        clear()
        gd, first = timed(lambda: filterbankdual(g, a, L))
        ts = []
        for _ in range(9):
            gc.collect()
            ts.append(timed(lambda: filterbankdual(g, a, L))[1])
        gw = filterbankwin(g, a, L)[0]
        gdw = filterbankwin(gd, a, L)[0]
        x = np.random.default_rng(SEED).standard_normal(LS)
        c = filterbank(x, gw, a, L)
        syn = bench(lambda: ifilterbank(c, gdw, a, LS, real=True), min_rounds=7, min_time=0.5)
        err = relerr(x, ifilterbank(c, gdw, a, LS, real=True))
        s = [np.abs(np.asarray(v)) for v in c]
        calls = []
        clear()
        for _ in range(2):
            calls.append(timed(lambda: gla(s, gw, a, L=L, Ls=LS, real=True, maxit=32, tol=0.0,
                                           method="fgla", alpha=0.99, startphase="rand",
                                           seed=SEED))[1])
    r = {"first_s": first, "repeat_median_s": float(np.median(ts)),
         "repeat_min_s": float(min(ts)), "repeat_max_s": float(max(ts)),
         "repeat_times_s": [float(v) for v in ts],
         "dual_bins_median": float(np.median([np.size(v["H"]) for v in gdw])),
         "bank_bins_median": float(np.median([np.size(v["H"]) for v in gw])),
         "synthesis_s": syn["median_s"], "roundtrip_err": err,
         "gla32_first_s": calls[0], "gla32_second_s": calls[1]}
    print(f"  dual of gabfilters 1024/256: first {first:.2f} s, repeated "
          f"{r['repeat_median_s']*1e3:.0f} ms (median of nine; {r['repeat_min_s']*1e3:.0f}-"
          f"{r['repeat_max_s']*1e3:.0f} ms); {r['dual_bins_median']:.0f} bins per channel "
          f"(bank {r['bank_bins_median']:.0f}); ifilterbank {syn['median_s']*1e3:.0f} ms, round "
          f"trip {err:.1e}; gla 32 it. {calls[0]:.2f} s then {calls[1]:.2f} s")
    return r


def dgtreal_probe():
    """``gabor.dgtreal`` + ``idgtreal`` at the benchmark's lattice (Hann
    1024/256, L = 2**16), set up as T1's adapter does; a sample of the
    coefficients is returned so that two commits can be compared."""
    from _adapters import CFGabor
    from _common import SEED
    ad = CFGabor()
    ad.setup(LS, FS)
    x = np.random.default_rng(SEED).standard_normal(LS)
    c = ad.analysis(x)
    ta = bench(lambda: ad.analysis(x), min_rounds=7, min_time=0.5)
    ts = bench(lambda: ad.synthesis(c), min_rounds=7, min_time=0.5)
    idx = np.random.default_rng(SEED).choice(c.size, 400, replace=False)
    smp = np.asarray(c).ravel()[idx]
    r = {"analysis_s": ta["median_s"], "synthesis_s": ts["median_s"],
         "roundtrip_err": relerr(x, ad.synthesis(c)),
         "peak": float(np.max(np.abs(c))),
         "sample": [[float(v.real), float(v.imag)] for v in smp]}
    print(f"  gabor.dgtreal + idgtreal 1024/256: {(r['analysis_s']+r['synthesis_s'])*1e3:.1f} ms, "
          f"round trip {r['roundtrip_err']:.1e}")
    return r


def rtisila_probe(seconds: float = 300.0):
    """RTISI-LA on one excerpt (libri1) at its defaults, in both forms: with
    the filter bank of T6 (the only form at f5edebe) and with the Hann window
    (``rtisila(s, g, a, M)``, added since).  Each runs in a forked child
    limited to ``seconds``.  (The run against f5edebe recorded the filter-bank
    form as not finishing in 300 s; that was ``_common.run_with_timeout``
    deadlocking on the returned signal, since fixed -- measured here, it
    finishes.)"""
    from _common import MultiResolutionSC, run_with_timeout
    from _phase import CFBank, cf_rtisila_window
    from _signals import corpus
    from cool_frames.filters import gabfilters
    x = corpus()["libri1"]
    mr = MultiResolutionSC(LS)
    cf = CFBank(lambda: gabfilters(FS, LS, M=1024, a=256), "gab")
    s = cf.mags(x)
    out = {}
    import inspect

    from cool_frames.phase import rtisila
    has_window_form = "M" in inspect.signature(rtisila).parameters
    for form, fn in (("window", lambda: cf_rtisila_window(x)[:2]),
                     ("filter bank", lambda: cf.rtisila(s)[:2])):
        if form == "window" and not has_window_form:
            out[form] = {"status": "not available",
                         "detail": "rtisila takes a filter bank only at this commit"}
            print(f"  RTISI-LA, {form} (libri1): {out[form]}")
            continue
        try:
            (y, t), _ = run_with_timeout(fn, seconds)
            out[form] = {"status": "finished", "time_s": t, "mrsc_db": mr(x, y)["mrsc_db"]}
        except TimeoutError as exc:
            out[form] = {"status": "timeout", "limit_s": seconds, "detail": str(exc)}
        except Exception as exc:  # recorded: the form may not exist at this commit
            out[form] = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"[:300]}
        print(f"  RTISI-LA, {form} (libri1): {out[form]}")
    return out


def open_items_probes(rtisila_limit: float = 300.0):
    """The four cool-frames items left open by the run at f5edebe and fixed
    since (see the module docstring); RTISI-LA last, it takes longest."""
    out = {"gabfilters": gabfilters_probe(), "dual": dual_probe(), "dgtreal": dgtreal_probe(),
           "rtisila": rtisila_probe(rtisila_limit)}
    return out


def hybra_decoder_probe():
    """What hybra's per-call cost is made of: the padded length it derives
    from its stride, and the share of decoder() spent recomputing
    frame_bounds (which decoder() does on every call)."""
    import contextlib
    import io

    import hybra
    import torch
    from hybra.utils import frame_bounds

    from _common import bench, set_torch_threads, torch_module_to
    set_torch_threads()
    out = []
    for sc in ("erb", "mel"):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = torch_module_to(hybra.ISAC(fs=FS, L=LS, num_channels=38, scale=sc), torch.float64)
        Ls = int(m.Ls)
        x = torch.as_tensor(np.random.default_rng(20260919).standard_normal(Ls))[None]
        with torch.no_grad():
            c = m(x)
            td = bench(lambda: m.decoder(c), min_rounds=7, min_time=0.2)["median_s"]
            tf = bench(lambda: frame_bounds(m.decoder_kernels, m.stride, Ls),
                       min_rounds=7, min_time=0.2)["median_s"]
        f = [k for k, e in _factor(Ls)]
        out.append({"scale": sc, "Ls": Ls, "stride": int(m.stride), "largest_prime": max(f),
                    "decoder_s": td, "frame_bounds_s": tf, "share": tf / td})
        print(f"  hybra {sc}: Ls={Ls} (largest prime factor {max(f)}), stride {int(m.stride)}; "
              f"decoder {td*1e3:.0f} ms, of which frame_bounds {tf*1e3:.0f} ms ({100*tf/td:.0f} %)")
    return out


def followup_probes():
    """Seven cool-frames defects fixed during the benchmark (see the module docstring)."""
    from cool_frames.filterbanks import (filterbank, filterbankdual, filterbankwin,
                                         ifilterbank)
    from cool_frames.filters import audfilters, cqtfilters, firwin, waveletfilters
    from cool_frames.gabor import gabframebounds, gabframediag
    from cool_frames.phase import (filterbankphasegrad, filterbankreassign,
                                   filterbanksynchrosqueeze)

    from _adapters import FMIN_CQT

    def support(h):
        nz = np.flatnonzero(np.abs(np.asarray(h)) > 0)
        return int(nz[-1] - nz[0] + 1) if nz.size else 0

    def geometry(g, a, L):
        gp, an, _ = filterbankwin(g, a, L)
        an = np.asarray(an, float)
        hop = an[:, 0] / an[:, 1] if an.ndim == 2 else an
        N = L / hop
        W = np.array([support(gm["H"]) for gm in gp])
        return N, W

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = np.arange(LS) / FS

        # 1. reassignment lands at about twice the frequency
        g, a, fc, L, _ = audfilters(FS, LS, scale="erb")
        fc = np.asarray(fc, float)
        tones = []
        for f0 in (440.0, 2500.0):
            sr = filterbankreassign(np.cos(2 * np.pi * f0 * t), g, a, L)
            E = np.array([float(np.sum(np.asarray(v))) for v in sr])
            m = int(np.argmax(E))
            tones.append({"f0": f0, "channel_hz": float(fc[m]),
                          "nearest_hz": float(fc[np.argmin(np.abs(fc - f0))]),
                          "share": float(E[m] / E.sum())})
        out["reassign"] = tones

        # 2. synchrosqueezing moves energy in time, not in frequency
        n = 2048
        g2, _a2, fc2, _L2, _ = audfilters(FS, n, scale="erb")
        a1 = np.ones(len(g2), dtype=int)
        x = np.random.default_rng(20260919).standard_normal(n)
        c = filterbank(x, g2, a1)
        tg, fg, _s, _ = filterbankphasegrad(x, g2, a1)
        cr, _, _ = filterbanksynchrosqueeze(c, tg, fg, a1, np.asarray(fc2, float) / FS * 2)
        e_in = np.array([np.abs(np.asarray(v)) ** 2 for v in c])
        e_out = np.array([np.asarray(v, float) for v in cr])
        out["synchrosqueeze"] = {
            "time_marginal_change": float(np.linalg.norm(e_out.sum(0) - e_in.sum(0))
                                          / np.linalg.norm(e_in.sum(0))),
            "channel_energy_change": float(np.linalg.norm(e_out.sum(1) - e_in.sum(1))
                                           / np.linalg.norm(e_in.sum(1)))}

        # 3. fractional constant-Q is not painless, and the check lets it pass
        g3, a3, _fc3, L3, _ = cqtfilters(FS, LS, fmin=FMIN_CQT, bins=24, sampling="fractional")
        N3, W3 = geometry(g3, a3, L3)
        bad = np.flatnonzero(W3 > N3 + 1e-9)
        xr = np.random.default_rng(20260919).standard_normal(LS)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            gd3 = filterbankdual(g3, a3, L3)
        warned = any("painless" in str(v.message) for v in w)
        out["cqt_fractional"] = {
            "roundtrip_err": relerr(xr, ifilterbank(filterbank(xr, g3, a3, L3), gd3, a3, LS,
                                                    real=True)),
            "channels_over": [{"m": int(m), "support": int(W3[m]), "N": float(N3[m])}
                              for m in bad],
            "dual_warned": bool(warned)}

        # 4, 5. edge channels sampled far above their support
        for key, mk in (("audfilters_erb", lambda: audfilters(FS, LS, scale="erb")),
                        ("audfilters_mel", lambda: audfilters(FS, LS, scale="mel")),
                        ("waveletfilters", lambda: waveletfilters(FS, LS, bins=12))):
            g4, a4, _fc4, L4, _ = mk()
            N4, W4 = geometry(g4, a4, L4)
            out[key] = {"L": int(L4), "coeffs": float(N4.sum()),
                        "dc": {"N": float(N4[0]), "support": int(W4[0])},
                        "nyquist": {"N": float(N4[-1]), "support": int(W4[-1])},
                        "edge_share": float((N4[0] + N4[-1]) / N4.sum())}

        # 6. gabframebounds takes the factorised path for a padded painless window
        gw = firwin("hann", 1024)
        Lg = 2 ** 16
        tb = bench(lambda: gabframebounds(gw, 256, 1024, Lg), min_rounds=3, min_time=0.2)
        td = bench(lambda: gabframediag(gw, 256, 1024, Lg), min_rounds=3, min_time=0.2)
        A, B = gabframebounds(gw, 256, 1024, Lg)
        d = gabframediag(gw, 256, 1024, Lg)
        out["gabframebounds"] = {"L": Lg, "time_s": tb["median_s"], "diag_time_s": td["median_s"],
                                 "bounds": [float(A), float(B)],
                                 "diag_bounds": [float(d.min()), float(d.max())]}

        # 7. reassigned_spectrogram reports the wrong quantity
        from cool_frames.diagnostics import reassigned_spectrogram
        f0 = 1000.0
        spec = reassigned_spectrogram(np.cos(2 * np.pi * f0 * t), FS)
        fcs = np.asarray(spec["fc"], float)
        m = int(np.argmin(np.abs(fcs - f0)))
        out["reassigned_spectrogram"] = {
            "f0": f0, "channel_hz": float(fcs[m]), "expected_dev_hz": float(f0 - fcs[m]),
            "reported_dev_hz": float(np.asarray(spec["instfreq_deviation"])[m])}

        # 8. the README quick-start path, which re-evaluates every filter on
        # every call, against filters prepared once (the T2 and T3 banks)
        from _adapters import CFAud, CFCQT
        xw = np.random.default_rng(20260919).standard_normal(LS)
        import gc
        import time
        rp = []
        for name, mk in (("cqt12", lambda p: CFCQT(12, prepared=p)),
                         ("cqt24", lambda p: CFCQT(24, prepared=p)),
                         ("cqt48", lambda p: CFCQT(48, prepared=p)),
                         ("erb", lambda p: CFAud("erb", prepared=p)),
                         ("mel", lambda p: CFAud("mel", prepared=p))):
            ads = {}
            for prepared in (True, False):
                ads[prepared] = mk(prepared)
                ads[prepared].setup(LS, FS)
                ads[prepared].analysis(xw)
            # Paired: the two paths alternate, so drift on the machine
            # affects both alike; at least seven pairs and 0.8 s in all.
            ts = {True: [], False: []}
            gc.collect()
            gc.disable()
            try:
                while (len(ts[True]) < 7 or sum(ts[True]) + sum(ts[False]) < 0.8) and len(ts[True]) < 51:
                    for prepared in (True, False):
                        t0 = time.perf_counter()
                        ads[prepared].analysis(xw)
                        ts[prepared].append(time.perf_counter() - t0)
            finally:
                gc.enable()
            med = {k: float(np.median(v)) for k, v in ts.items()}
            c1, c0 = ads[True].analysis(xw), ads[False].analysis(xw)
            peak = max(float(np.max(np.abs(np.asarray(v)))) for v in c1)
            diff = max(float(np.max(np.abs(np.asarray(u) - np.asarray(v))))
                       for u, v in zip(c1, c0)) / peak
            rp.append({"bank": name, "pairs": len(ts[True]), "prepared_s": med[True],
                       "readme_s": med[False], "ratio": med[False] / med[True],
                       "max_rel_diff": diff})
        out["readme_path"] = rp

    r = out["reassign"]
    print("  follow-up: reassign " + ", ".join(
        f"{v['f0']:.0f} Hz -> {v['channel_hz']:.0f} Hz channel" for v in r)
        + f"; synchrosqueeze time-marginal change {out['synchrosqueeze']['time_marginal_change']:.2f}"
        + f"; CQT fractional round trip {out['cqt_fractional']['roundtrip_err']:.1e}"
        + f"; gabframebounds {out['gabframebounds']['time_s']*1e3:.0f} ms vs diagonal "
        + f"{out['gabframebounds']['diag_time_s']*1e3:.2f} ms"
        + "; README path " + ", ".join(f"{v['bank']} {v['ratio']:.1f}x" for v in rp))
    return out


# Runs' commits as they were named when the runs were made, and the same trees
# after the rewrite of the commit messages on 2026-09-25.
REWRITTEN = {"1f581bc": "4d6b2a8", "1d0773b": "5b5de49", "0b838f9": "d38391a",
             "f5edebe": "7e0cb6e", "1c0bf3a": "8b5f304", "5d4c2b3": "8b574f6"}


def followup_before(commit: str = "1f581bc", probes: str = "followup_probes"):
    """``probes`` (a function of this module) on the commit the defects were
    measured at.

    Unpacks ``env/cool-frames_<commit>.tar.gz`` (``git archive``) and runs
    the probes in a child process with that source first on ``sys.path``,
    so nothing of the pinned install leaks in.  Where there is no such
    archive -- the harness in the cool-frames repository,
    ``benchmarks/comparative`` -- the same archive is made from the
    repository's own history.
    """
    import os
    import subprocess
    import sys
    import tarfile
    import tempfile
    from pathlib import Path

    here = Path(__file__).resolve().parent
    tarball = here.parent / "env" / f"cool-frames_{commit}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        if not tarball.exists():
            top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(here),
                                 capture_output=True, text=True)
            if top.returncode != 0:
                raise FileNotFoundError(f"{tarball} is missing and {here} is not in a git "
                                        "repository that could supply the commit")
            root = top.stdout.strip()
            rev = commit
            if subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=root,
                              capture_output=True).returncode != 0:
                # The commit messages of 18-21 September were rewritten on
                # 2026-09-25 (HISTORY_REWRITE_2026-09-25.md): same trees, new
                # hashes.  A clone made after that has only the new ones.
                rev = REWRITTEN.get(commit, commit)
            tarball = Path(tmp) / tarball.name
            subprocess.run(["git", "archive", "--format=tar.gz", "--prefix=cool-frames/",
                            "-o", str(tarball), rev], cwd=root, check=True)
        with tarfile.open(tarball) as tf:
            tf.extractall(tmp, filter="data")
        src = Path(tmp) / "cool-frames"
        code = ("import json, sys, warnings; warnings.simplefilter('ignore'); "
                "import cool_frames, t12_findings as T; "
                "assert cool_frames.__file__.startswith(sys.argv[1]), cool_frames.__file__; "
                f"print('@@' + json.dumps(T.{probes}()))")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), str(here)]))
        out = subprocess.run([sys.executable, "-c", code, str(src)], cwd=str(here), env=env,
                             capture_output=True, text=True, timeout=3600)
    if out.returncode != 0:
        raise RuntimeError(f"{probes} at {commit} failed:\n{out.stderr[-2000:]}")
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("@@"))
    for ln in out.stdout.splitlines():
        if ln.startswith("  ") and not ln.startswith("@@"):
            print(f"  [at {commit}, child process]" + ln[1:])
    return json.loads(line[2:])


def _factor(n):
    f, p = [], 2
    while p * p <= n:
        k = 0
        while n % p == 0:
            n //= p
            k += 1
        if k:
            f.append((p, k))
        p += 1
    if n > 1:
        f.append((n, 1))
    return f


def main() -> None:
    quiet()
    F = []

    def add(lib, finding, evidence, where, severity):
        F.append({"library": lib, "finding": finding, "evidence": evidence,
                  "source": where, "severity": severity})

    print("Task 12 -- defects and surprises")
    print(" The four items fixed since f5edebe, at f5edebe (child process):")
    op0 = followup_before("f5edebe", "open_items_probes")
    print(" ... and at the pinned commit:")
    op = open_items_probes()
    hdp = hybra_decoder_probe()
    gp0, gp = op0["gabfilters"], op["gabfilters"]

    def gab(v, **kw):
        return next(p for p in v if p["params"] == kw)
    g0, g1 = gab(gp0, M=1024, a=256), gab(gp, M=1024, a=256)
    gg0, gg1 = gab(gp0, M=1024, a=256, window="gauss"), gab(gp, M=1024, a=256, window="gauss")
    g512 = gab(gp0, M=512, a=128)
    t5 = load("t05_frame_diagnostics")
    gcase = next((c for c in (t5 or {}).get("cases", []) if "gabfilters" in c["bank"]), None)
    gcost = next((c for c in (t5 or {}).get("cost_at_benchmark_length", [])
                  if "gabfilters" in c["bank"]), None)
    d0, d1 = op0["dual"], op["dual"]
    since = "t12 (fixed after the f5edebe run)"
    add("cool-frames", "gabfilters was not exact at its default lattice, and far from it with "
        "a Gauss window (fixed)",
        f"at f5edebe round trip {g0['roundtrip_err']:.1e} (Hann, M=1024, a=256; "
        f"{g512['roundtrip_err']:.0e} at M=512, a=128) and {gg0['roundtrip_err']:.2f} with a "
        "Gauss window: its filters are uniform but not painless, and the dual, tight frame "
        "and bounds took the painless formula's diagonal approximation (reported kappa "
        f"{g0['kappa_reported']:.4f}). At the pinned commit, which takes a gabfilters "
        "bank's dual, tight frame and bounds from the Gabor module's closed forms "
        "(gabdual, gabtight, gabframebounds): "
        f"{g1['roundtrip_err']:.0e} and {gg1['roundtrip_err']:.0e}, kappa "
        f"{g1['kappa_reported']:.4f}"
        + (f" (t05: {gcase['kappa_relerr']:.0e} from the dense oracle)" if gcase else "")
        + f". The dual has {d1['dual_bins_median']:.0f} bins per channel against "
        f"{d0['dual_bins_median']:.0f}, and one synthesis, which at the pinned commit "
        f"goes through the DGT, takes {d1['synthesis_s']*1e3:.0f} ms against "
        f"{d0['synthesis_s']*1e3:.0f} ms; the dual takes {_dur(d1['first_s'])} to compute"
        + (f" and the bounds {_dur(gcost['time']['median_s'])} (t05)" if gcost else ""),
        since, "high")
    print(" gabfilters against the DGT, at 5d4c2b3 (child process):")
    band0 = followup_before("5d4c2b3", "gabfilters_band_probe")
    print(" ... and at the pinned commit:")
    band1 = gabfilters_band_probe()

    def band(v, M):
        return next(p for p in v if p["params"]["M"] == M)
    add("cool-frames", "gabfilters kept M of the L bins of each channel's window (fixed)",
        "found on 2026-09-28 outside this benchmark, after the run against 5d4c2b3: the "
        "filter-bank path stored the M bins around each channel's peak, M^2/L channel "
        "spacings of a spectrum that reaches every bin, so it drifted from the DGT it "
        "documents as L grew. At 5d4c2b3 and this benchmark's length, the interior "
        f"magnitudes differed from dgtreal's by {band(band0, 1024)['magnitude_err_vs_dgtreal']:.0e} "
        f"(Hann 1024/256, {band(band0, 1024)['kept_band_spacings']:.0f} spacings kept) and "
        f"{band(band0, 512)['magnitude_err_vs_dgtreal']:.0e} (512/128, "
        f"{band(band0, 512)['kept_band_spacings']:.0f} spacings), and the reported kappa of "
        f"the 4x-overlap Hann frame was {band(band0, 1024)['kappa_reported']:.4f}, not 1. At "
        "the pinned commit every channel stores the whole transformed window, as LTFAT's "
        f"gabfilters does: {band(band1, 1024)['magnitude_err_vs_dgtreal']:.0e} and "
        f"{band(band1, 512)['magnitude_err_vs_dgtreal']:.0e}, kappa "
        f"{band(band1, 1024)['kappa_reported']:.4f}",
        "t12 (fixed after the 5d4c2b3 run)", "medium")
    add("cool-frames", "gla / legla recomputed the canonical dual on every call (fixed)",
        f"at f5edebe {d0['repeat_median_s']*1e3:.0f} ms per call for gabfilters 1024/256 "
        f"(median of nine; {d0['repeat_min_s']*1e3:.0f}-{d0['repeat_max_s']*1e3:.0f} ms), "
        f"before the first iteration; two consecutive 32-iteration calls took "
        f"{d0['gla32_first_s']:.1f} and {d0['gla32_second_s']:.1f} s. At the pinned commit, "
        f"which caches it by the bank's content: {_dur(d1['first_s'])} once for the exact "
        f"dual, then {d1['repeat_median_s']*1e3:.0f} ms; the two calls "
        f"{d1['gla32_first_s']:.1f} and {d1['gla32_second_s']:.1f} s", since, "low")
    t6 = load("t06_phase_uniform")
    r0, r1 = op0["rtisila"], op["rtisila"]

    def rt(v):
        if v.get("status") == "finished":
            return f"{v['time_s']:.1f} s, MR-SC {v['mrsc_db']:.1f} dB"
        if v.get("status") == "timeout":
            return f"no result within {v['limit_s']:.0f} s"
        return v.get("status", "?")
    add("cool-frames", "rtisila was not RTISI-LA: not causal, no look-ahead windows (fixed)",
        f"at f5edebe, with the filter bank (its only form): {rt(r0['filter bank'])} on one "
        "2.97 s excerpt. Every update re-synthesised and re-analysed the whole signal, future "
        "frames included, instead of PHASERET's frame-by-frame update with Zhu's windows. "
        "(The run against f5edebe reported it as not finishing in 300 s: this harness's "
        "timeout helper deadlocked on the returned signal; corrected.) At the pinned commit, "
        f"rewritten as PHASERET's algorithm: {rt(r1['window'])} with the Hann window, "
        f"{rt(r1['filter bank'])} with the filter bank (T6 has both over the set)",
        since, "medium")
    q0, q1 = op0["dgtreal"], op["dgtreal"]
    a0 = np.array([complex(*v) for v in q0["sample"]])
    a1 = np.array([complex(*v) for v in q1["sample"]])
    agree = float(np.max(np.abs(a1 - a0)) / q1["peak"])
    t1 = load("t01_uniform_stft")
    lt = next((r for r in (t1 or {}).get("rows", []) if r["lib"] == "ltfatpy"), None)
    add("cool-frames", "gabor.dgtreal used the long-window factorisation for every window (fixed)",
        f"at f5edebe analysis + synthesis took {(q0['analysis_s']+q0['synthesis_s'])*1e3:.0f} "
        "ms (Hann 1024/256, L = 65536): LTFAT's short-window filter-bank algorithm was not "
        "ported. At the pinned commit, which has it: "
        f"{(q1['analysis_s']+q1['synthesis_s'])*1e3:.1f} ms, the coefficients agreeing to "
        f"{agree:.0e} of their peak"
        + (f"; ltfatpy's C backend takes "
           f"{(lt['analysis']['median_s']+lt['synthesis']['median_s'])*1e3:.1f} ms (t01)" if lt else ""),
        since, "medium")
    if t6:
        pg = next((r for r in t6["rows"] if r["library"] == "cool-frames"
                   and r["method"] == "PGHI on tifresi's Gauss input"), None)
        tf = next((r for r in t6["rows"] if r["library"] == "tifresi"), None)
        if pg and tf:
            add("cool-frames", "PGHI's heap integration is pure Python",
                f"{pg['time_s_median']*1e3:.0f} ms per excerpt vs {tf['time_s_median']*1e3:.0f} ms "
                f"for tifresi's numba PGHI on the same Gauss magnitude "
                f"({pg['time_s_median']/tf['time_s_median']:.0f}x)",
                "t06", "medium")
    from cool_frames.filters import firwin
    mid = {n: float(firwin(n, 1024)[512]) for n in ("hamming", "nuttall01", "blackman2")}
    add("cool-frames", "firwin keeps the sample at +-gl/2 of an even-length window whose edge "
        "is not zero",
        "found while checking the short-window DGT against LTFAT: with gl = 1024, sample 512 is "
        + ", ".join(f"{v:.4g} ({k})" for k, v in mid.items())
        + ", where LTFAT 2.6 sets it to zero. No task uses these windows (Hann's edge is "
        "zero). (Until 8dbbb20 the Gabor module also split that sample when extending such a "
        "window, where LTFAT's fir2long does not; fixed with G11.)",
        "t12", "low")
    t2, t3 = load("t02_constant_q"), load("t03_auditory")
    if t6:
        nn = [r for r in t6["rows"] if r["library"] == "nnAudio"]
        errs = {v.get("error") for r in nn for v in r["per_signal"].values() if "error" in v}
        if nn and all(r.get("n_ok", 0) == 0 for r in nn) and errs:
            add("nnAudio", "Griffin_Lim fails under the current PyTorch",
                sorted(errs)[0][:150], "t06", "medium")
    if t1:
        nn = next((p for p in t1["long_window"] if p["label"] == "nnAudio"), None)
        if nn and "NameError" in nn.get("exception", ""):
            add("nnAudio", "invalid STFT parameters raise NameError instead of the intended error",
                nn["exception"], "t01", "low")
    fu0 = followup_before("1f581bc")
    fu = followup_probes()
    fixed = "t12 (fixed before the f5edebe run)"
    (r1, r2), (n1, n2) = fu0["reassign"], fu["reassign"]
    add("cool-frames", "filterbankreassign moved energy to about twice its frequency (fixed)",
        f"at 1f581bc a {r1['f0']:.0f} Hz tone went to the {r1['channel_hz']:.0f} Hz channel "
        f"(nearest centre {r1['nearest_hz']:.0f} Hz) and a {r2['f0']:.0f} Hz tone to "
        f"{r2['channel_hz']:.0f} Hz: the kernel added the channel centre to an instantaneous "
        "frequency that filterbankphasegrad already returns absolute. At the pinned commit: "
        f"{n1['channel_hz']:.0f} and {n2['channel_hz']:.0f} Hz", fixed, "high")
    sq0, sq = fu0["synchrosqueeze"], fu["synchrosqueeze"]
    add("cool-frames", "filterbanksynchrosqueeze moved energy in time, not in frequency (fixed)",
        f"at 1f581bc, on an ERB bank with every hop 1, the energy at each instant changed by "
        f"{100*sq0['time_marginal_change']:.0f} % and the energy per channel by "
        f"{sq0['channel_energy_change']:.0e}: it zeroed the instantaneous frequency instead of "
        f"the group delay. At the pinned commit: {sq['time_marginal_change']:.0e} at each "
        "instant", fixed, "high")
    cq0, cq = fu0["cqt_fractional"], fu["cqt_fractional"]
    ov = cq0["channels_over"]
    add("cool-frames", "cqtfilters(sampling='fractional') was not painless, and the check "
        "missed it (fixed)",
        f"at 1f581bc round trip {cq0['roundtrip_err']:.1e} at 24/oct"
        + (f"; channel {ov[-1]['m']} had {ov[-1]['support']} non-zero bins on N = "
           f"{ov[-1]['N']:.0f}" if ov else "")
        + ("; filterbankdual did not warn" if not cq0["dual_warned"] else "")
        + f". At the pinned commit: {cq['roundtrip_err']:.1e}. No task uses fractional "
        "sampling", fixed, "high")
    e0 = [fu0[k] for k in ("audfilters_erb", "audfilters_mel", "waveletfilters")]
    e1 = [fu[k] for k in ("audfilters_erb", "audfilters_mel", "waveletfilters")]
    add("cool-frames", "audfilters and waveletfilters sampled their DC and Nyquist channels "
        "far above their bandwidth (fixed)",
        f"at 1f581bc, ERB: N = {e0[0]['dc']['N']:.0f} and {e0[0]['nyquist']['N']:.0f} for "
        f"{e0[0]['dc']['support']} and {e0[0]['nyquist']['support']} non-zero bins; the two "
        f"channels held {100*e0[0]['edge_share']:.0f} % of the ERB bank's coefficients, "
        f"{100*e0[1]['edge_share']:.0f} % of the mel bank's and {100*e0[2]['edge_share']:.0f} % "
        f"of the wavelet bank's. At the pinned commit: {100*e1[0]['edge_share']:.0f}, "
        f"{100*e1[1]['edge_share']:.0f} and {100*e1[2]['edge_share']:.1f} %, and the banks have "
        f"{100*(1-e1[0]['coeffs']/e0[0]['coeffs']):.0f}, "
        f"{100*(1-e1[1]['coeffs']/e0[1]['coeffs']):.0f} and "
        f"{100*(1-e1[2]['coeffs']/e0[2]['coeffs']):.0f} % fewer coefficients", fixed, "medium")
    gb0, gb = fu0["gabframebounds"], fu["gabframebounds"]
    add("cool-frames", "gabframebounds factorised a padded painless window (fixed)",
        f"at 1f581bc {gb0['time_s']*1e3:.0f} ms at L = {gb0['L']} (Hann 1024/256/1024), where "
        f"the operator is diagonal; the bounds were right. At the pinned commit: "
        f"{gb['time_s']*1e3:.1f} ms", fixed, "low")
    rs0, rs = fu0["reassigned_spectrogram"], fu["reassigned_spectrogram"]
    add("cool-frames", "reassigned_spectrogram reported the wrong instantaneous-frequency "
        "deviation (fixed)",
        f"at 1f581bc {rs0['reported_dev_hz']:+.1f} Hz for a {rs0['f0']:.0f} Hz tone in the "
        f"{rs0['channel_hz']:.0f} Hz channel, where the deviation is "
        f"{rs0['expected_dev_hz']:+.1f} Hz: an unweighted absolute frequency, too small by pi. "
        f"At the pinned commit: {rs['reported_dev_hz']:+.1f} Hz. Not used by any task",
        fixed, "low")
    rp0, rp = fu0["readme_path"], fu["readme_path"]

    def span(v, keys):
        r = [e["ratio"] for e in v if e["bank"] in keys]
        lo, hi = (f"{q:.{0 if q >= 10 else 1}f}" for q in (min(r), max(r)))
        return f"{lo}x" if lo == hi else f"{lo}-{hi}x"
    cq, au = ("cqt12", "cqt24", "cqt48"), ("erb", "mel")
    add("cool-frames", "the README quick-start path was up to "
        f"{max(e['ratio'] for e in rp0):.0f}x slower than necessary (fixed)",
        f"at 1f581bc filterbank() on the README path, which re-evaluates every filter on every "
        f"call, was {span(rp0, cq)} slower than with filters prepared once by filterbankwin() "
        f"for the T2 constant-Q banks and {span(rp0, au)} for the T3 auditory banks: every "
        "evaluation of the DC and Nyquist filters re-summed the whole bank. At the pinned "
        f"commit, which caches them: {span(rp, cq)} and {span(rp, au)}, the cost of "
        "evaluating the filters at all; "
        + (lambda m: "identical output" if m == 0 else f"outputs agree to {m:.0e}")(
            max(e["max_rel_diff"] for e in rp0 + rp)), fixed, "medium")
    add("nsgt", "importing nsgt replaces numpy.fft for the whole process",
        "with pyFFTW installed, nsgt.fft sets np.fft = pyfftw.interfaces.numpy_fft at import, "
        "silently changing the FFT of every other library in the process; reverted here, and "
        "nsgt with pyFFTW timed in a separate process", "_adapters._nsgt", "medium")
    add("nsgt", "0.19 fails on construction under current NumPy",
        "np.clip(M, min_win, np.inf, out=M) on an integer array violates same-kind casting; "
        "run here through a one-expression in-memory shim (env/SHIMS.md)", "all nsgt rows", "high")
    if t3 and t5:
        hy = [r for sc in ("erb", "mel") for r in t3["rows"][sc] if r["lib"] == "hybra"]
        lv = [c["level_ratio_B"] for c in t5["cases"] if c["library"] == "hybra"]
        add("hybra", "decoder normalisation does not match its encoder for real signals",
            f"frame_bounds reports A, B at {np.mean(lv):.3f}x the one-sided operator's; "
            "the real part of decoder() needs a gain of "
            f"{min(h['oracle_gain_median'] for h in hy):.2f}--{max(h['oracle_gain_median'] for h in hy):.2f} "
            "across its four option settings; as shipped the round trip errs by "
            f"{min(h['err_median'] for h in hy):.2f}--{max(h['err_median'] for h in hy):.2f}",
            "t03, t05", "high")
    sh = [h["share"] for h in hdp]
    add("hybra", "decoder() recomputes the frame bounds on every call",
        f"a Python loop over the polyphase components; {100*min(sh):.0f}--{100*max(sh):.0f} % of "
        "decoder() time here. The padded length it derives from the stride is "
        + ", ".join(f"{h['Ls']} ({h['scale']}, largest prime factor {h['largest_prime']})" for h in hdp),
        "t12, t03", "medium")
    try:
        import inspect
        import re

        import hybra._fit_dual as fd
        bad = []
        for fn in (fd.fit, fd.tight):
            src = inspect.getsource(fn)
            if "while loss_item" in src and len(re.findall(r"\bloss_item\s*=", src)) == 1:
                bad.append(fn.__name__)
        if bad:
            hy_rows = [r for sc in ("erb", "mel") for r in (t3 or {}).get("rows", {}).get(sc, [])
                       if r.get("lib") == "hybra" and ("tighten" in r["label"] or "fit" in r["label"])]
            su = [r["setup_s"] for r in hy_rows if "setup_s" in r]
            add("hybra", "tighten / fit_decoder never meet their stopping criterion",
                f"in {', '.join(bad)}() the loop tests loss_item, which is set once before the loop "
                "and never updated, so every call runs max_iter iterations"
                + (f" (set-up {min(su):.1f}--{max(su):.1f} s here)" if su else ""),
                "hybra/_fit_dual.py; t03", "medium")
    except Exception as exc:  # recorded, not hidden
        add("hybra", "source check failed", f"{type(exc).__name__}: {exc}", "t12", "n/a")
    if t2:
        pr = t2.get("librosa_nbins_probe", [])
        mx = [p for p in pr if p["octaves"] == "max"]
        if mx:
            add("librosa", "icqt diverges when the top bins approach Nyquist",
                "median round-trip error " + ", ".join(f"{p['err_median']:.3g} ({p['bpo']}/oct)" for p in mx)
                + " at the most bins cqt accepts; ~1 at 12/oct even at 8 octaves", "t02", "medium")

    def order(f):
        """cool-frames first -- open items, then those fixed after the f5edebe
        run, then those fixed before it -- then every other library in the
        order found."""
        if f["library"] != "cool-frames":
            return (1, 0)
        src = f["source"]
        return (0, 2 if src.startswith("t12 (fixed before") else
                1 if src.startswith("t12 (fixed after") else 0)
    F.sort(key=order)
    rr = r">{\raggedright\arraybackslash}"
    body = [rf"\begin{{tabular}}{{l{rr}p{{4.4cm}}{rr}p{{9.2cm}}{rr}p{{2.1cm}}}}", r"\toprule",
            r"library & finding & evidence & task \\", r"\midrule"]
    for f in F:
        body.append(f"{f['library']} & {tex_escape(f['finding'])} & {tex_escape(f['evidence'])} & "
                    f"{tex_escape(f['source'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    emit_tex("tab_t12_findings", "\n".join(body))
    emit("t12_findings", {"findings": F, "open_items_probes": op,
                          "gabfilters_band": {"at_5d4c2b3": band0, "at_pin": band1},
                          "open_items_probes_f5edebe": op0,
                          "hybra_decoder_probe": hdp, "followup_probes": fu,
                          "followup_probes_1f581bc": fu0},
         fills="tab:findings; the threats-to-validity paragraph")


if __name__ == "__main__":
    main()
