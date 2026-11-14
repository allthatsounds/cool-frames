"""The shared protocol of the reconstruction-and-throughput tasks (t01-t04).

For each adapter:

* ``setup_s``   -- one timed call of ``setup`` (filters, duals, plans), at the
                   excerpt length;
* ``analysis``  -- ``bench`` of ``analysis(x)`` on the white-noise excerpt;
* ``synthesis`` -- ``bench`` of ``synthesis(c)``;
* ``err``       -- relative L2 round-trip error on every signal of the set
                   (9 real excerpts + 6 synthetics), summarised as median and
                   worst case;
* ``err_inband``-- the same, restricted to a frequency band the comparand is
                   designed to cover (only where the task passes one), so an
                   approximate inverse that ignores out-of-band content is
                   not charged for it;
* ``n_real``    -- real numbers stored per input sample (redundancy).

Content does not change the cost of any of these transforms, so timing on one
signal is enough; accuracy is content-dependent for approximate inverses, so
it runs on all fifteen.
"""

from __future__ import annotations

import traceback

import numpy as np

from _common import LS, FS, bench, once, relerr


def inband_err(x, y, fs, band) -> float:
    lo, hi = band
    X = np.fft.rfft(x)
    Y = np.fft.rfft(np.asarray(y, dtype=float).ravel()[: x.size], x.size)
    f = np.fft.rfftfreq(x.size, 1.0 / fs)
    m = (f >= lo) & (f <= hi)
    return float(np.linalg.norm(Y[m] - X[m]) / np.linalg.norm(X[m]))


def run_adapter(ad, signals: dict, *, L=LS, fs=FS, band=None,
                timing_key="white", time_it=True) -> dict:
    row = dict(ad.describe())
    try:
        # First call pays imports, JIT compilation and one-off caches; the
        # second is the cost of building a transform for a new length.
        ad.setup(L, fs)
        _, t_setup = once(lambda: ad.setup(L, fs))
        row["setup_s"] = t_setup
    except Exception as exc:
        row["status"] = f"setup failed: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=3)
        print(f"  {ad.label:40s} SETUP FAILED {type(exc).__name__}: {exc}")
        return row
    x0 = signals[timing_key]
    try:
        c0 = ad.analysis(x0)
        row["channels"] = ad.channels()
        row["n_real_per_sample"] = ad.n_real(c0) / L
        if time_it:
            row["analysis"] = bench(lambda: ad.analysis(x0))
    except Exception as exc:
        row["status"] = f"analysis failed: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=3)
        print(f"  {ad.label:40s} ANALYSIS FAILED {type(exc).__name__}: {exc}")
        return row
    if ad.inverse != "none":
        try:
            y0 = ad.synthesis(c0)
            if time_it:
                row["synthesis"] = bench(lambda: ad.synthesis(c0))
            errs, errs_b = {}, {}
            for k, x in signals.items():
                y = ad.synthesis(ad.analysis(x)) if k != timing_key else y0
                errs[k] = relerr(x, y)
                if band is not None:
                    errs_b[k] = inband_err(x, y, fs, band)
            row["err"] = errs
            row["err_median"] = float(np.median(list(errs.values())))
            row["err_max"] = float(np.max(list(errs.values())))
            if band is not None:
                row["err_inband"] = errs_b
                row["err_inband_median"] = float(np.median(list(errs_b.values())))
                row["err_inband_max"] = float(np.max(list(errs_b.values())))
        except Exception as exc:
            row["status"] = f"synthesis failed: {type(exc).__name__}: {exc}"
            row["traceback"] = traceback.format_exc(limit=3)
            print(f"  {ad.label:40s} SYNTHESIS FAILED {type(exc).__name__}: {exc}")
            return row
    if hasattr(ad, "kappa"):
        try:
            row["kappa_reported"] = ad.kappa()
        except Exception as exc:
            row["kappa_reported"] = f"failed: {type(exc).__name__}"
    row.setdefault("status", "ok")
    a = row.get("analysis", {}).get("median_s")
    s = row.get("synthesis", {}).get("median_s")
    print(f"  {ad.label:40s} M={row.get('channels')!s:>4} red={row['n_real_per_sample']:5.2f} "
          f"setup={row['setup_s']*1e3:8.1f} ms ana={'' if a is None else f'{a*1e3:8.2f}'} ms "
          f"syn={'' if s is None else f'{s*1e3:8.2f}'} ms "
          f"err={row.get('err_median', float('nan')):.2e}/{row.get('err_max', float('nan')):.2e}"
          + (f" inband={row.get('err_inband_median', float('nan')):.2e}" if band else ""))
    return row


# --------------------------------------------------------------------------
# table
# --------------------------------------------------------------------------


def tex_table(rows, *, inband=False, show_kappa=False) -> str:
    from _common import fmt_err, fmt_ms, tex_escape
    cols = "llrrrrr" + ("r" if inband else "") + ("r" if show_kappa else "")
    head = (r"library (transform) & dtype & $M$ & red. & setup & analysis & synthesis"
            r" & err.\ (median / worst)" + (r" & in-band err." if inband else "")
            + (r" & $\kappa$" if show_kappa else "") + r" \\")
    out = [r"\begin{tabular}{" + cols + "r}", r"\toprule", head,
           r" & & & & ms & ms & ms & " + (" & " if inband else "")
           + (" & " if show_kappa else "") + r"\\", r"\midrule"]
    for r in rows:
        if r.get("status", "ok") != "ok" and "analysis" not in r:
            out.append(f"{tex_escape(r['label'])} & {r['dtype']} & \\multicolumn{{"
                       f"{6 + inband + show_kappa}}}{{l}}{{\\emph{{{tex_escape(r['status'][:60])}}}}} \\\\")
            continue
        a = r.get("analysis", {}).get("median_s")
        s = r.get("synthesis", {}).get("median_s")
        if r.get("inverse") == "none":
            err = r"\emph{no inverse}"
        else:
            err = f"{fmt_err(r.get('err_median'))} / {fmt_err(r.get('err_max'))}"
        line = (f"{tex_escape(r['label'])} & {r['dtype'].replace('float', 'f')} & "
                f"{r.get('channels') or '---'} & {r.get('n_real_per_sample', 0):.2f} & "
                f"{fmt_ms(r.get('setup_s'))} & {fmt_ms(a)} & {fmt_ms(s)} & {err}")
        if inband:
            line += (" & ---" if r.get("inverse") == "none"
                     else f" & {fmt_err(r.get('err_inband_median'))}")
        if show_kappa:
            k = r.get("kappa_reported")
            line += f" & {k:.2f}" if isinstance(k, float) else " & ---"
        out.append(line + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)
