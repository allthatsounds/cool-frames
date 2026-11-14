"""Task 6b: how far PGHI's T6 median depends on rounding in its input.

PGHI (``filterbankconstphase``) integrates the phase along a heap that
starts at the largest magnitude and always continues from the largest one
it has reached, as LTFAT's does. Where magnitudes are equal, which one the
heap takes first depends on their last bits. This task computes each T6
magnitude twice, with the bank of T6 (which ``filterbank`` analyses through
the DGT) and with a copy of it whose responses are writeable (which it
analyses with the generic filter-bank kernels), runs PGHI on both and
scores both as T6 does. Nothing is timed.

Per signal it records the largest difference between the two magnitude sets
relative to the largest magnitude, the share of coefficients above PGHI's
threshold whose magnitude equals another's to 1e-10, and both MR-SC values,
for PGHI alone and for PGHI followed by 32 fast Griffin--Lim iterations
(T6's best-quality row).
"""

from __future__ import annotations

import numpy as np

from _common import FS, LS, MultiResolutionSC, emit, quiet
from _phase import CFBank
from _signals import all_signals

TIE_REL = 1e-10


def _generic(g):
    """The same bank with writeable copies of its responses: ``filterbank``
    no longer recognises it as a Gabor bank and uses the generic kernels."""
    out = []
    for gm in g:
        d = dict(gm)
        d["H"] = np.array(gm["H"], copy=True)
        out.append(d)
    return out


def main() -> None:
    quiet()
    from cool_frames.filterbanks import filterbank
    from cool_frames.numpy.filterbanks._utils import _gabor_fast, normalise_a
    from cool_frames.filters import gabfilters

    signals = all_signals()
    mr = MultiResolutionSC(LS)
    cf = CFBank(lambda: gabfilters(FS, LS, M=1024, a=256), "gabfilters Hann 1024/256")
    gen = _generic(cf.g)
    a_norm = normalise_a(cf.a, len(cf.g))
    paths = {"bank": _gabor_fast(cf.g, a_norm, cf.L) is not None,
             "copy": _gabor_fast(gen, a_norm, cf.L) is not None}
    print(f"Task 6b -- PGHI and rounding; DGT path taken: bank {paths['bank']}, copy {paths['copy']}")
    per = {}
    for k, x in signals.items():
        s_dgt = cf.mags(x)
        s_gen = [np.abs(np.asarray(c)) for c in filterbank(x, gen, cf.a, cf.L)]
        smax = max(float(np.max(u)) for u in s_dgt)
        rel = max(float(np.max(np.abs(u - v))) for u, v in zip(s_dgt, s_gen)) / smax
        flat = np.concatenate([np.ravel(u) for u in s_dgt])
        big = flat[flat > 1e-6 * smax]  # filterbankconstphase's default tol
        _, counts = np.unique(np.round(np.log(big) / TIE_REL), return_counts=True)
        tied = float(counts[counts > 1].sum() / big.size)
        db, dbf = [], []
        for s in (s_dgt, s_gen):
            y, _t, _ = cf.pghi(s)
            db.append(float(mr(x, np.asarray(y, dtype=float).ravel()[:LS])["mrsc_db"]))
            y, _t, _ = cf.pghi_fgla(s, 32)  # T6's best-quality row, which the verdict scores
            dbf.append(float(mr(x, np.asarray(y, dtype=float).ravel()[:LS])["mrsc_db"]))
        per[k] = {"mag_rel_diff": rel, "tied_share": tied,
                  "mrsc_db_dgt": db[0], "mrsc_db_generic": db[1], "shift_db": db[1] - db[0],
                  "fgla_mrsc_db_dgt": dbf[0], "fgla_mrsc_db_generic": dbf[1],
                  "fgla_shift_db": dbf[1] - dbf[0]}
        print(f"  {k:12s} |ds|/max {rel:.1e}  tied {tied:5.3f}  PGHI {db[0]:7.2f} / {db[1]:7.2f} dB"
              f"  PGHI + FGLA {dbf[0]:7.2f} / {dbf[1]:7.2f} dB", flush=True)
    med = {m: float(np.median([v[f"mrsc_db_{m}"] for v in per.values()])) for m in ("dgt", "generic")}
    medf = {m: float(np.median([v[f"fgla_mrsc_db_{m}"] for v in per.values()]))
            for m in ("dgt", "generic")}
    print(f"  median PGHI: DGT {med['dgt']:.2f} dB, generic kernels {med['generic']:.2f} dB")
    print(f"  median PGHI + FGLA: DGT {medf['dgt']:.2f} dB, generic kernels {medf['generic']:.2f} dB")
    emit("t06b_pghi_ties", {"bank": cf.name, "paths_fast": paths, "tie_rel": TIE_REL,
                            "per_signal": per, "median_dgt": med["dgt"],
                            "median_generic": med["generic"], "fgla_median_dgt": medf["dgt"],
                            "fgla_median_generic": medf["generic"]},
         fills="the sentence on PGHI's sensitivity to rounding (T6)")


if __name__ == "__main__":
    main()
