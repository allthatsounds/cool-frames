"""Task 3: invertible auditory-scale filterbanks (ERB and mel).

Question answered: *I want an auditory (ERB / mel) time-frequency
representation that I can edit and turn back into audio -- which library?*

Matching: cool-frames ``audfilters`` at its defaults (1 filter per ERB /
mel step from 0 Hz to Nyquist, with edge channels) fixes the channel count
M; every other invertible comparand is given the same M and the same
frequency range:

* nsgt ``NSGT`` on an ERB scale (a 10-line subclass of nsgt's own ``Scale``;
  nsgt ships none) and on its ``MelScale``, fmin/fmax = cool-frames' first
  and last non-edge centre frequency, bnds = M - 2 (nsgt adds the DC and
  Nyquist windows itself, so the totals agree).
* hybra ``ISAC`` with ``num_channels = M``, default kernel size, in all four
  combinations of its two reconstruction options, ``tighten`` and
  ``fit_decoder`` (cast to float64).  Its decoder returns a complex tensor;
  the reconstruction is its real part.  Because that is off by a
  near-constant factor, the least-squares *oracle* scalar gain is reported as
  well -- the best any normalisation fix could achieve.
* nsgt is also timed with its pyFFTW backend, in a separate process (nsgt
  patches ``numpy.fft`` for the whole process when pyFFTW is present, which
  would change every other library's FFT too).

Magnitude-only front ends (librosa / torchaudio / nnAudio mel spectrograms,
nnAudio's gammatonegram) have no inverse; they are timed for context.
"""

from __future__ import annotations

import numpy as np

from _common import FS, LS, emit, emit_tex, quiet, relerr, set_torch_threads
from _adapters import (CFAud, HybraISAC, NSGTAud, librosa_mel, nnaudio_gammatone,
                       nnaudio_mel, nsgt_pyfftw_probe, probe_row, torchaudio_mel)
from _roundtrip import run_adapter, tex_table
from _signals import all_signals


def hybra_oracle(ad, signals) -> dict:
    errs, gains = {}, {}
    for k, x in signals.items():
        y = np.asarray(ad.synthesis(ad.analysis(x)), dtype=float)
        g = float(np.dot(y, x) / np.dot(y, y))
        errs[k], gains[k] = relerr(x, g * y), g
    return {"err_oracle_gain": errs,
            "err_oracle_gain_median": float(np.median(list(errs.values()))),
            "err_oracle_gain_max": float(np.max(list(errs.values()))),
            "oracle_gain_median": float(np.median(list(gains.values()))),
            "oracle_gain_range": [float(min(gains.values())), float(max(gains.values()))]}


def run_scale(scale: str, signals: dict) -> list[dict]:
    cf = CFAud(scale)
    cf.setup(LS, FS)
    fc = np.asarray(cf.fc, float)
    M = len(fc)
    readme = CFAud(scale, prepared=False)
    readme.label += ", README path"
    readme.notes = "filters re-evaluated on every call (no filterbankwin)"
    ads = [CFAud(scale), readme,
           NSGTAud(scale, fmin=float(fc[1]), fmax=float(fc[-2]), bnds=M - 2),
           HybraISAC(scale, M=M), HybraISAC(scale, M=M, tighten=True),
           HybraISAC(scale, M=M, fit_decoder=True),
           HybraISAC(scale, M=M, tighten=True, fit_decoder=True)]
    if scale == "erb":
        ads.append(nnaudio_gammatone(64))
    else:
        ads += [librosa_mel(128), torchaudio_mel(128), nnaudio_mel(128)]
    rows = []
    for ad in ads:
        sig = {"white": signals["white"]} if ad is readme else signals
        row = run_adapter(ad, sig)
        if isinstance(ad, HybraISAC) and row.get("status") == "ok":
            row.update(hybra_oracle(ad, signals))
            print(f"      oracle gain {row['oracle_gain_median']:.3f} -> err "
                  f"{row['err_oracle_gain_median']:.2e} / {row['err_oracle_gain_max']:.2e}")
        rows.append(row)
    ns = next(r for r in rows if r["lib"] == "nsgt")
    expr = (f"ErbScale({float(fc[1])!r}, {float(fc[-2])!r}, {M - 2})" if scale == "erb"
            else f"nsgt.MelScale({float(fc[1])!r}, {float(fc[-2])!r}, {M - 2})")
    pr = nsgt_pyfftw_probe(expr, LS, FS)
    rows.insert(3, probe_row(ns, pr, f"{ns['label']}, pyFFTW backend"))
    print(f"  {ns['label'] + ', pyFFTW backend':40s} {pr}")
    return rows


def tex(rows) -> str:
    from _common import fmt_err, fmt_ms, tex_escape
    out = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
           r"library (transform) & dtype & $M$ & red. & setup & analysis & synthesis & round-trip error (median / worst) \\",
           r" & & & & ms & ms & ms & \\", r"\midrule"]
    for r in rows:
        a = r.get("analysis", {}).get("median_s")
        s = r.get("synthesis", {}).get("median_s")
        if r.get("inverse") == "none":
            err = r"\emph{no inverse}"
        elif "err_oracle_gain_median" in r:
            err = (f"{fmt_err(r['err_median'])} as shipped; "
                   f"{fmt_err(r['err_oracle_gain_median'])} with oracle gain")
        elif r.get("err_median") is None:
            err = r"\emph{speed only}"
        else:
            err = f"{fmt_err(r.get('err_median'))} / {fmt_err(r.get('err_max'))}"
        if "README" in r["label"] or r.get("sensitivity"):
            err = r"\emph{(as above; speed only)}"
        out.append(f"{tex_escape(r['label'])} & {r['dtype'].replace('float', 'f')} & "
                   f"{r.get('channels') or '---'} & {r.get('n_real_per_sample', 0):.2f} & "
                   f"{fmt_ms(r.get('setup_s'))} & {fmt_ms(a)} & {fmt_ms(s)} & {err} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    res = {}
    for scale in ("erb", "mel"):
        print(f"Task 3 -- auditory filterbanks, {scale} scale, fs={FS}, L={LS}")
        res[scale] = run_scale(scale, signals)
        emit_tex(f"tab_t03_{scale}", tex(res[scale]))
    emit("t03_auditory", {"fs": FS, "L": LS, "n_signals": len(signals), "rows": res},
         fills="tab:t03 (ERB and mel); the hybra normalisation sentence")


if __name__ == "__main__":
    main()
