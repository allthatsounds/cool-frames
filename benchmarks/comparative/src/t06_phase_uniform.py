"""Task 6: phase retrieval from an STFT magnitude.

Question answered: *I have an STFT magnitude (Hann 1024 / hop 256) and need
audio back -- which library gives the best signal, and at what cost?*

Every method receives the magnitude computed by its own library's STFT with
the same window and hop (tifresi requires its full-length Gauss window and
gets that instead -- its row is flagged).  Iterative methods are run at the
librosa / torchaudio default of 32 iterations and at 100.  All use fast
Griffin-Lim momentum 0.99 (the default everywhere it exists).

cool-frames' RTISI-LA runs in both of its forms, at its defaults
(``maxit=5``): with the Hann window, ``rtisila(s, g, a, M)`` on the
``gabor.dgtreal`` magnitude (the port of PHASERET's algorithm, look-ahead 3),
and with the filter bank that ``gabfilters`` builds from the same window and
lattice, as for the other cool-frames rows (look-ahead and frame hop derived
from the bank).

Grading, identical for every row and computed with cool-frames:

* **MR-SC** -- spectral convergence between the original and the
  reconstruction, averaged in dB over Gabor transforms with 256, 1024 and
  4096-sample Hann windows (lower is better);
* **SC (Hann 1024/256)** -- consistency with the magnitude that was given,
  measured on the reference Gabor transform.

Statistics are medians over the 15 signals (9 recordings, 6 synthetics),
with per-signal values in the JSON.
"""

from __future__ import annotations

import numpy as np

from _common import (FS, LS, GaborReference, MultiResolutionSC, db, emit, emit_tex,
                     quiet, set_torch_threads, spectral_convergence, tex_escape)
from _phase import (CFBank, cf_pghi_on_gauss, cf_rtisila_window, librosa_gla, nnaudio_gla,
                    tifresi_pghi, torchaudio_gla)
from _signals import all_signals


def methods():
    from cool_frames.filters import gabfilters
    cf = CFBank(lambda: gabfilters(FS, LS, M=1024, a=256), "gabfilters Hann 1024/256")

    def cfwrap(fn):
        def run(x):
            s = cf.mags(x)
            y, t, _ = fn(s)
            return y, t, {"n_mags": cf.n_mags(s)}
        return run

    return [
        ("cool-frames", "PGHI", cfwrap(cf.pghi)),
        ("cool-frames", "SPSI", cfwrap(cf.spsi)),
        ("cool-frames", "FGLA, 32 it.", cfwrap(lambda s: cf.fgla(s, 32))),
        ("cool-frames", "FGLA, 100 it.", cfwrap(lambda s: cf.fgla(s, 100))),
        ("cool-frames", "PGHI + FGLA, 32 it.", cfwrap(lambda s: cf.pghi_fgla(s, 32))),
        ("cool-frames", "RTISI-LA, window", lambda x: cf_rtisila_window(x)),
        ("cool-frames", "RTISI-LA, filter bank", cfwrap(cf.rtisila)),
        ("librosa", "griffinlim, 32 it.", lambda x: librosa_gla(x, 32)),
        ("librosa", "griffinlim, 100 it.", lambda x: librosa_gla(x, 100)),
        ("torchaudio", "GriffinLim, 32 it.", lambda x: torchaudio_gla(x, 32)),
        ("torchaudio", "GriffinLim, 100 it.", lambda x: torchaudio_gla(x, 100)),
        ("nnAudio", "Griffin_Lim, 32 it.", lambda x: nnaudio_gla(x, 32)),
        ("nnAudio", "Griffin_Lim, 100 it.", lambda x: nnaudio_gla(x, 100)),
        ("tifresi", "PGHI (Gauss window)", lambda x: tifresi_pghi(x)),
        ("cool-frames", "PGHI on tifresi's Gauss input", lambda x: cf_pghi_on_gauss(x)),
    ]


def run_all(meths, signals, ref, mr):
    rows = []
    for lib, name, fn in meths:
        per = {}
        for k, x in signals.items():
            try:
                y, t, info = fn(x)
                y = np.asarray(y, dtype=float).ravel()[:LS]
                m = mr(x, y)
                per[k] = {"mrsc_db": m["mrsc_db"], "per_window_db": m["per_window_db"],
                          "sc_ref_db": db(spectral_convergence(ref.mag(x), ref.mag(y))),
                          "time_s": t, "n_mags": info.get("n_mags")}
            except Exception as exc:
                per[k] = {"error": f"{type(exc).__name__}: {exc}"}
        ok = [v for v in per.values() if "mrsc_db" in v]
        row = {"library": lib, "method": name, "per_signal": per,
               "n_ok": len(ok), "n_failed": len(per) - len(ok)}
        if ok:
            row.update({
                "mrsc_db_median": float(np.median([v["mrsc_db"] for v in ok])),
                "mrsc_db_q25": float(np.percentile([v["mrsc_db"] for v in ok], 25)),
                "mrsc_db_q75": float(np.percentile([v["mrsc_db"] for v in ok], 75)),
                "sc_ref_db_median": float(np.median([v["sc_ref_db"] for v in ok])),
                "time_s_median": float(np.median([v["time_s"] for v in ok])),
                "mags_per_sample": float(np.median([v["n_mags"] for v in ok if v["n_mags"]])) / LS,
            })
            real = [per[k]["mrsc_db"] for k in per if "mrsc_db" in per[k] and k not in
                    ("white", "pink", "chirp", "fm-mix", "clicks", "vibrato")]
            syn = [per[k]["mrsc_db"] for k in per if "mrsc_db" in per[k] and k in
                   ("white", "pink", "chirp", "fm-mix", "clicks", "vibrato")]
            row["mrsc_db_median_real"] = float(np.median(real)) if real else None
            row["mrsc_db_median_synthetic"] = float(np.median(syn)) if syn else None
            print(f"  {lib:12s} {name:24s} MR-SC {row['mrsc_db_median']:6.1f} dB "
                  f"[{row['mrsc_db_q25']:6.1f}, {row['mrsc_db_q75']:6.1f}]  SC(ref) "
                  f"{row['sc_ref_db_median']:6.1f} dB  time {row['time_s_median']*1e3:8.0f} ms"
                  + (f"  FAILED {row['n_failed']}" if row["n_failed"] else ""))
        else:
            print(f"  {lib:12s} {name:24s} ALL FAILED: {list(per.values())[0]}")
        rows.append(row)
    return rows


def tex(rows, own_label="SC (Hann 1024/256)") -> str:
    from _common import fmt_ms
    out = [r"\begin{tabular}{llrrrrr}", r"\toprule",
           r"library & method & MR-SC & IQR & " + own_label + r" & time & mags/sample \\",
           r" & & dB & dB & dB & ms & \\", r"\midrule"]
    for r in rows:
        if "mrsc_db_median" not in r:
            out.append(f"{r['library']} & {tex_escape(r['method'])} & \\multicolumn{{5}}{{l}}{{\\emph{{failed}}}} \\\\")
            continue
        out.append(f"{r['library']} & {tex_escape(r['method'])} & {r['mrsc_db_median']:.1f} & "
                   f"[{r['mrsc_db_q25']:.1f}, {r['mrsc_db_q75']:.1f}] & {r['sc_ref_db_median']:.1f} & "
                   f"{fmt_ms(r['time_s_median'])} & {r['mags_per_sample']:.2f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    ref, mr = GaborReference(LS), MultiResolutionSC(LS)
    print(f"Task 6 -- phase retrieval from |STFT| (Hann 1024/256), fs={FS}, L={LS}")
    rows = run_all(methods(), signals, ref, mr)
    emit_tex("tab_t06_phase_stft", tex(rows))
    emit("t06_phase_uniform", {"fs": FS, "L": LS, "window": "hann", "win": 1024, "hop": 256,
                               "metric": "MR-SC over Hann 256/1024/4096 Gabor (cool-frames)",
                               "n_signals": len(signals), "rows": rows},
         fills="tab:t06 (phase retrieval, STFT); the PGHI-speed sentence")


if __name__ == "__main__":
    main()
