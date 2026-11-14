"""Task 10: how cost scales with signal length.

Question answered: *my signals are minutes long, not three seconds -- does the
ranking change?*  Setup, analysis and synthesis time for signal lengths
2**14 ... 2**20 samples (0.74 s ... 47.6 s at 22.05 kHz), white noise, one
thread, for the transforms of t01-t03 that have an inverse (plus nnAudio's
CQT, analysis only).  Setup is timed on the second call at each length (the
first pays imports and JIT compilation).
"""

from __future__ import annotations

import numpy as np

from _common import FS, bench, emit, once, quiet, run_isolated, set_torch_threads
from _adapters import (CFAud, CFCQT, CFGabor, HybraISAC, LibrosaCQT, LibrosaSTFT,
                       LtfatpySTFT, NnAudioCQT, NSGTAud, NSGTCQ, ScipySTFT, TorchSTFT)

import os
LENGTHS = [2 ** k for k in range(int(os.environ.get('W52_SCALING_KMIN', 14)),
                                 int(os.environ.get('W52_SCALING_KMAX', 20)) + 1)]


def erb_nsgt():
    cf = CFAud("erb")
    cf.setup(2 ** 16, FS)
    fc = np.asarray(cf.fc, float)
    return lambda: NSGTAud("erb", fmin=float(fc[1]), fmax=float(fc[-2]), bnds=len(fc) - 2)


FAMILIES = {
    "stft": [lambda: CFGabor(), lambda: LtfatpySTFT(), lambda: ScipySTFT(),
             lambda: LibrosaSTFT(), lambda: TorchSTFT()],
    "cqt12": [lambda: CFCQT(12), lambda: NSGTCQ(12), lambda: LibrosaCQT(12),
              lambda: NnAudioCQT(12)],
    "erb": [lambda: CFAud("erb"), None, lambda: HybraISAC("erb", M=38)],
}


def main() -> None:
    quiet()
    set_torch_threads()
    FAMILIES["erb"][1] = erb_nsgt()
    rng = np.random.default_rng(20260919)
    out = {}
    for fam, makers in FAMILIES.items():
        out[fam] = []
        for mk in makers:
            ad = mk()
            rec = {"label": ad.label, "lib": ad.lib, "points": []}
            for L in LENGTHS:
                x = rng.standard_normal(L)
                p = {"L": L, "seconds": L / FS}

                def measure(mk=mk, L=L, x=x):
                    ad = mk()
                    ad.setup(L, FS)
                    r = {}
                    _, r["setup_s"] = once(lambda: ad.setup(L, FS))
                    c = ad.analysis(x)
                    # At least seven rounds: with three, the longest lengths'
                    # medians moved by up to a third between two runs on the
                    # same machine, enough to flip a verdict.
                    r["analysis"] = bench(lambda: ad.analysis(x), min_rounds=7, min_time=0.4)
                    if ad.inverse != "none":
                        r["synthesis"] = bench(lambda: ad.synthesis(c), min_rounds=7,
                                               min_time=0.4)
                    return r
                try:
                    if ad.lib == "hybra":
                        # hybra's float64 decoder outgrows this machine's memory
                        # at the longest lengths; measured in a child process
                        # under a 5 GiB limit so that is recorded, not fatal.
                        p.update(run_isolated(measure, 1800, 5 * 2 ** 30))
                    else:
                        p.update(measure())
                except Exception as exc:
                    p["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                rec["points"].append(p)
                a = p.get("analysis", {}).get("median_s")
                s = p.get("synthesis", {}).get("median_s")
                print(f"  {fam:6s} {ad.label:34s} L=2^{int(np.log2(L)):2d} "
                      f"setup {p.get('setup_s', float('nan'))*1e3:9.1f} ms  ana "
                      f"{(a or float('nan'))*1e3:9.1f} ms  syn {(s or float('nan'))*1e3:9.1f} ms"
                      + (f"  ERROR {p['error']}" if "error" in p else ""), flush=True)
            out[fam].append(rec)
    emit("t10_scaling", {"fs": FS, "lengths": LENGTHS, "families": out},
         fills="fig:scaling; the scaling sentences")


if __name__ == "__main__":
    main()
