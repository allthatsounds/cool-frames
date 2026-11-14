"""Task 5: frame diagnostics -- bounds, condition number, and whether they are right.

Question answered: *can the library tell me whether my transform is stable
and invertible, and is what it tells me true?*

For every library that reports frame bounds, the reported (A, B, kappa) is
compared with an **oracle**: the extreme eigenvalues of the frame operator
of the library's *own* analysis operator, built densely by analysing the
identity matrix.  For real input the frame operator is S = Re(T^H T), where
T stacks all coefficients the library returns; the oracle is therefore
computed from exactly what a user gets back, not from anyone's closed form.
Bounds are reported in different normalisations (one-sided vs two-sided
coefficient sets differ by a factor of 2), so the table shows the *level
ratio* reported/oracle -- exactly 1 or 2 means the same operator -- and the
relative error of kappa, which is normalisation-free.

Dense oracles cost O(L^2) memory, so part (a) runs at fs = 8 kHz with
L = 2048 (each designer may round L up; its own L is used).  Part (b) times
the *reported* bounds at the benchmark length (22.05 kHz, 2**16 samples),
where no oracle is feasible.

cool-frames' ``filterbankbounds`` has four constructions: Gabor's closed form
(``gabframebounds``) for an unedited ``gabfilters`` bank; the closed form for
a painless bank; for any other uniform bank the eigenvalues of the frame
operator's polyphase blocks, as LTFAT's ``filterbankrealbounds``; and for a
non-uniform bank that is not painless the extreme eigenvalues of the frame
operator's connected blocks in the DFT domain.  Each case records which one
it took, decided from the bank itself.

Libraries without a bounds API (SciPy, librosa, nsgt, torchaudio, nnAudio,
ssqueezepy) are listed as such.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from _common import FS, LS, emit, emit_tex, fmt_err, quiet, set_torch_threads, tex_escape

FS_O, L_O = 8000, 2048


# --------------------------------------------------------------------------
# oracles
# --------------------------------------------------------------------------


def _eig_bounds(T: np.ndarray) -> tuple[float, float]:
    S = np.real(T.conj().T @ T)
    ev = np.linalg.eigvalsh((S + S.T) / 2)
    return float(ev[0]), float(ev[-1])


def cf_case(name, design):
    from cool_frames.filterbanks import (filterbank, filterbankbounds,
                                         filterbankwin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, a, fc, L, info = design()
    gw = filterbankwin(g, a, L)[0]
    T = np.concatenate([np.asarray(c) for c in filterbank(np.eye(L), gw, a, L)], axis=0)
    A0, B0 = _eig_bounds(T)
    t0 = time.perf_counter()
    A, B = filterbankbounds(g, a, L, real=True)
    t = time.perf_counter() - t0
    return {"library": "cool-frames", "bank": name, "L": L, "M": len(g),
            "method": "filterbankbounds", "construction": _construction(g, a, L),
            "A": float(A), "B": float(B), "A_oracle": A0, "B_oracle": B0, "time_s": t}


def _construction(g, a, L) -> str:
    """Which of filterbankbounds' constructions the bank ``g`` takes, decided
    by the tests ``filterbankbounds`` itself makes."""
    from cool_frames.numpy.filterbanks import _frame as F
    from cool_frames.numpy.filterbanks._utils import normalise_a, prepare_filters
    a_norm = normalise_a(a, len(g))
    if F._gabor_bank(g, a_norm, L, True) is not None:
        return "exact, Gabor closed form (gabframebounds)"
    g_ready = prepare_filters(g, a_norm, L)[0]
    if not F._nonpainless_channels(g_ready, a_norm, L):
        return "closed form (painless)"
    if F._uniform_hop(a_norm, L) is not None:
        return "exact, polyphase (uniform, not painless)"
    return "exact, connected blocks (not painless)"


def hybra_case(scale, M, tighten=False):
    import contextlib
    import io

    import hybra
    import torch
    from hybra.utils import circ_conv
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fb = hybra.ISAC(fs=FS_O, L=L_O, num_channels=M, scale=scale, tighten=tighten)
    L = int(fb.Ls)
    k = fb.kernels.to(torch.complex128)
    I = torch.eye(L, dtype=torch.float64)[:, None, :]              # (L, 1, L)
    C = circ_conv(I, k, int(fb.stride))                             # (L, M, N)
    T = C.reshape(L, -1).T.numpy()                                  # (M*N, L)
    A0, B0 = _eig_bounds(T)
    from hybra.utils import frame_bounds
    t0 = time.perf_counter()
    A, B = frame_bounds(fb.kernels.squeeze(), int(fb.stride), L)
    t = time.perf_counter() - t0
    kap = fb.condition_number
    kap = float(kap() if callable(kap) else kap)
    lab = f"ISAC {scale}" + (" tightened" if tighten else "")
    return {"library": "hybra", "bank": lab, "L": L, "M": M,
            "method": "frame_bounds / condition_number", "A": float(A), "B": float(B),
            "kappa_api": kap, "A_oracle": A0, "B_oracle": B0, "time_s": t}


def ltfatpy_case(win, a, M):
    from ltfatpy import dgt
    from ltfatpy.gabor.gabframediag import gabframediag
    from scipy.signal import get_window
    g = np.fft.fftshift(get_window("hann", win, fftbins=True))
    L = L_O
    c = dgt(np.eye(L), g, a, M)[0]                                  # (M, N, W)
    T = c.reshape(-1, L)
    A0, B0 = _eig_bounds(T)
    # ltfatpy ships no gabframebounds; for a painless frame the bounds are
    # the extremes of the frame-operator diagonal, which it does ship.
    t0 = time.perf_counter()
    d = gabframediag(g, a, M, L)
    A, B = float(np.min(d)), float(np.max(d))
    t = time.perf_counter() - t0
    return {"library": "ltfatpy", "bank": f"Gabor Hann {win}/{a}/{M}", "L": L, "M": M,
            "method": "gabframediag (min/max; painless)", "A": float(A), "B": float(B),
            "A_oracle": A0, "B_oracle": B0, "time_s": t}


def cf_gabor_case(win, a, M):
    from cool_frames.filters import firwin
    from cool_frames.gabor import dgt, gabframebounds
    g = firwin("hann", win)
    L = L_O
    T = np.stack([dgt(e, g, a, M).reshape(-1) for e in np.eye(L)], axis=1)
    A0, B0 = _eig_bounds(T)
    t0 = time.perf_counter()
    A, B = gabframebounds(g, a, M, L)
    t = time.perf_counter() - t0
    return {"library": "cool-frames", "bank": f"Gabor Hann {win}/{a}/{M}", "L": L, "M": M,
            "method": "gabor.gabframebounds", "A": float(A), "B": float(B),
            "A_oracle": A0, "B_oracle": B0, "time_s": t}


def finish(r):
    r["kappa_reported"] = r.get("kappa_api", r["B"] / r["A"] if r["A"] > 0 else float("inf"))
    r["kappa_oracle"] = r["B_oracle"] / r["A_oracle"]
    r["kappa_relerr"] = abs(r["kappa_reported"] - r["kappa_oracle"]) / r["kappa_oracle"]
    r["level_ratio_A"] = r["A"] / r["A_oracle"]
    r["level_ratio_B"] = r["B"] / r["B_oracle"]
    print(f"  {r['library']:12s} {r['bank']:28s} L={r['L']:5d} kappa rep {r['kappa_reported']:.6g} "
          f"oracle {r['kappa_oracle']:.6g} relerr {r['kappa_relerr']:.1e}  A/A0 {r['level_ratio_A']:.4f} "
          f"B/B0 {r['level_ratio_B']:.4f}")
    return r


# --------------------------------------------------------------------------
# part (b): cost of the reported bounds at the benchmark length
# --------------------------------------------------------------------------


def cost_at_benchmark_length() -> list[dict]:
    import contextlib
    import io

    from _common import bench
    from cool_frames.filterbanks import filterbankbounds
    from cool_frames.filters import audfilters, cqtfilters, gabfilters, waveletfilters
    out = []
    for name, fn in (("audfilters erb", lambda: audfilters(FS, LS, scale="erb")),
                     ("cqtfilters 12/oct", lambda: cqtfilters(FS, LS, fmin=32.70319566257483, bins=12)),
                     ("cqtfilters 48/oct", lambda: cqtfilters(FS, LS, fmin=32.70319566257483, bins=48)),
                     ("waveletfilters", lambda: waveletfilters(FS, LS)),
                     ("gabfilters Hann 1024/256", lambda: gabfilters(FS, LS, M=1024, a=256))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g, a, fc, L, info = fn()
        b = bench(lambda: filterbankbounds(g, a, L, real=True), min_rounds=3, min_time=0.1)
        out.append({"library": "cool-frames", "bank": name, "L": L, "time": b,
                    "construction": _construction(g, a, L)})
        print(f"  cost: cool-frames {name:20s} L={L} {b['median_s']*1e3:9.1f} ms")
    import hybra
    import torch
    from hybra.utils import frame_bounds
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fb = hybra.ISAC(fs=FS, L=LS, num_channels=38, scale="erb")
    b = bench(lambda: frame_bounds(fb.kernels.squeeze(), int(fb.stride), int(fb.Ls)),
              min_rounds=3, min_time=0.1)
    out.append({"library": "hybra", "bank": "ISAC erb", "L": int(fb.Ls), "time": b})
    print(f"  cost: hybra ISAC erb L={fb.Ls} {b['median_s']*1e3:9.1f} ms")
    from ltfatpy.gabor.gabframediag import gabframediag
    from scipy.signal import get_window
    g = np.fft.fftshift(get_window("hann", 1024, fftbins=True))
    b = bench(lambda: (lambda d: (d.min(), d.max()))(gabframediag(g, 256, 1024, LS)),
              min_rounds=3, min_time=0.1)
    out.append({"library": "ltfatpy", "bank": "Gabor Hann 1024/256", "L": LS, "time": b})
    print(f"  cost: ltfatpy Gabor L={LS} {b['median_s']*1e3:9.1f} ms")
    from cool_frames.filters import firwin
    from cool_frames.gabor import gabframebounds as cfgfb
    gg = firwin("hann", 1024)
    b = bench(lambda: cfgfb(gg, 256, 1024, LS), min_rounds=3, min_time=0.1)
    out.append({"library": "cool-frames", "bank": "Gabor Hann 1024/256", "L": LS, "time": b})
    print(f"  cost: cool-frames Gabor L={LS} {b['median_s']*1e3:9.1f} ms")
    return out


def main() -> None:
    quiet()
    set_torch_threads()
    from cool_frames.filters import audfilters, cqtfilters, gabfilters, waveletfilters
    print(f"Task 5 -- frame diagnostics vs dense oracle, fs={FS_O}, L~{L_O}")
    cases = []
    for name, fn in (("audfilters erb", lambda: audfilters(FS_O, L_O, scale="erb")),
                     ("audfilters mel", lambda: audfilters(FS_O, L_O, scale="mel")),
                     ("cqtfilters 12/oct", lambda: cqtfilters(FS_O, L_O, fmin=100.0, bins=12)),
                     ("waveletfilters", lambda: waveletfilters(FS_O, L_O)),
                     ("gabfilters Hann 256/64", lambda: gabfilters(FS_O, L_O, M=256, a=64))):
        cases.append(finish(cf_case(name, fn)))
    cases.append(finish(cf_gabor_case(256, 64, 256)))
    cases.append(finish(ltfatpy_case(256, 64, 256)))
    for scale, M in (("erb", 29), ("mel", 23)):
        cases.append(finish(hybra_case(scale, M)))
        cases.append(finish(hybra_case(scale, M, tighten=True)))
    cost = cost_at_benchmark_length()

    body = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
            r"library & bank & API & $L$ & $\kappa$ reported & $\kappa$ oracle & rel.\ err. & $B/B_{\mathrm{oracle}}$ \\",
            r"\midrule"]
    for r in cases:
        body.append(f"{r['library']} & {tex_escape(r['bank'])} & \\texttt{{{tex_escape(r['method'].split(' ')[0])}}} & "
                    f"{r['L']} & {r['kappa_reported']:.4f} & {r['kappa_oracle']:.4f} & "
                    f"{fmt_err(r['kappa_relerr'])} & {r['level_ratio_B']:.3f} \\\\")
    body += [r"\midrule",
             r"\multicolumn{8}{l}{\emph{No bounds API:} SciPy, librosa, nsgt, torchaudio, nnAudio, ssqueezepy, PyWavelets.} \\",
             r"\bottomrule", r"\end{tabular}"]
    emit_tex("tab_t05_bounds", "\n".join(body))
    emit("t05_frame_diagnostics", {"fs_oracle": FS_O, "L_oracle_nominal": L_O,
                                   "cases": cases, "cost_at_benchmark_length": cost},
         fills="tab:t05 (bounds vs oracle); the diagnostics-cost sentence")


if __name__ == "__main__":
    main()
