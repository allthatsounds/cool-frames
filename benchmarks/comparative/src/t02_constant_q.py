"""Task 2: the invertible constant-Q transform.

Question answered: *I need a constant-Q analysis I can edit and invert -- which
library?*  fmin = C1 (32.7 Hz), up to Nyquist, 12 / 24 / 48 bins per octave,
22.05 kHz.

Comparands and how each is matched:

* cool-frames ``cqtfilters`` -- edge filters below fmin and above the last
  geometric bin complete the frame; canonical dual.  Timed both on the
  prepared path (``filterbankwin``) and on the README quick-start path.
* nsgt ``NSGT(OctScale)`` -- fmax one bin below Nyquist, which gives exactly
  cool-frames' channel count at every resolution; canonical dual (painless).
* librosa ``cqt`` / ``icqt`` -- 8 octaves from C1 (to ~8.2 kHz), default hop
  512; ``icqt`` is documented as approximate.  Eight octaves is librosa's
  best case: at the most bins it accepts below Nyquist its inverse diverges
  (errors of 10^2-10^3, recorded by the n_bins probe below), so charging it
  with full-band coverage would be unfair.
* nnAudio ``CQT1992v2`` -- analysis only (no inverse).

Because librosa's bins stop at ~8.2 kHz, the round-trip error is also
reported in-band, 65 Hz--4 kHz (2 fmin to half librosa's top bin), where
every comparand has full coverage.
"""

from __future__ import annotations

from _common import FS, LS, emit, emit_tex, quiet, set_torch_threads
from _adapters import CFCQT, LibrosaCQT, NnAudioCQT, NSGTCQ, nsgt_pyfftw_probe, probe_row
from _roundtrip import run_adapter, tex_table
from _signals import all_signals

BAND = (65.4, 4000.0)


def librosa_nbins_probe(signals) -> list[dict]:
    """librosa icqt error vs the number of octaves covered (median over 4 signals)."""
    import numpy as np
    from _common import relerr
    res = []
    keys = ("white", "trumpet", "libri1", "brahms")
    for bpo in (12, 24, 48):
        for octs in (7, 8, "max"):
            ad = LibrosaCQT(bpo, n_octaves=octs)
            ad.setup(LS, FS)
            e = [relerr(signals[k], ad.synthesis(ad.analysis(signals[k]))) for k in keys]
            res.append({"bpo": bpo, "octaves": octs, "n_bins": ad.n_bins,
                        "fmax_hz": ad.fmax, "err_median": float(np.median(e))})
            print(f"  librosa probe bpo={bpo} octaves={octs!s:>3} n_bins={ad.n_bins} "
                  f"fmax={ad.fmax:7.0f} Hz  median err {np.median(e):.3g}")
    # the other documented knobs of cqt/icqt, at 24 bins per octave
    import librosa
    for kw in ({"sparsity": 0.0}, {"filter_scale": 2}, {"res_type": "fft"},
               {"scale": False}):
        ad = LibrosaCQT(24)
        ad.setup(LS, FS)
        e = []
        for k in keys:
            x = signals[k]
            C = librosa.cqt(x, sr=FS, fmin=ad.fmin, n_bins=ad.n_bins, bins_per_octave=24,
                            hop_length=ad.hop, **kw)
            y = librosa.icqt(C, sr=FS, fmin=ad.fmin, bins_per_octave=24, hop_length=ad.hop,
                             length=LS, **kw)
            e.append(relerr(x, y))
        res.append({"bpo": 24, "octaves": 8, "option": kw, "err_median": float(np.median(e))})
        print(f"  librosa probe bpo=24 octaves=8 {kw}: median err {np.median(e):.3g}")
    return res


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    out = {}
    for bpo in (12, 24, 48):
        print(f"Task 2 -- constant-Q, {bpo} bins/octave, fmin=C1, fs={FS}, L={LS}")
        ads = [CFCQT(bpo), CFCQT(bpo, prepared=False), NSGTCQ(bpo),
               LibrosaCQT(bpo), NnAudioCQT(bpo, variant="1992v2"),
               NnAudioCQT(bpo, variant="2010v2")]
        ads[1].label = "cool-frames (cqtfilters, README path)"
        ads[1].notes = "filters re-evaluated on every call (no filterbankwin)"
        rows = []
        for ad in ads:
            # the README path differs only in speed: skip its accuracy sweep
            rows.append(run_adapter(ad, signals, band=BAND) if ad is not ads[1]
                        else run_adapter(ad, {"white": signals["white"]}, band=BAND))
        ns = next(r for r in rows if r["lib"] == "nsgt")
        fmax = FS / 2 / 2 ** (1 / bpo)
        pr = nsgt_pyfftw_probe(f"nsgt.OctScale({32.70319566257483!r}, {fmax!r}, {bpo})", LS, FS)
        rows.insert(3, probe_row(ns, pr, "nsgt (OctScale), pyFFTW backend"))
        print(f"  {'nsgt (OctScale), pyFFTW backend':40s} {pr}")
        out[f"bpo{bpo}"] = rows
        emit_tex(f"tab_t02_cqt_bpo{bpo}", tex_table(rows, inband=True, show_kappa=True))
    probe = librosa_nbins_probe(signals)
    emit("t02_constant_q", {"fs": FS, "L": LS, "fmin": 32.70319566257483,
                            "band_inband_hz": BAND, "n_signals": len(signals),
                            "rows": out, "librosa_nbins_probe": probe},
         fills="tab:t02 (constant-Q); the librosa-icqt and prepared-path sentences")


if __name__ == "__main__":
    main()
