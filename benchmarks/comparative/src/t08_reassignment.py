"""Task 8: sharpened time-frequency pictures -- reassignment and synchrosqueezing.

Question answered: *how accurately does each library locate the
instantaneous frequency (IF) of the components in a signal, and at what
cost?*

Ground truth comes from two synthetic signals with known IF tracks: a
three-component mix (a 1200 +- 300 Hz sinusoidal FM tone, a 150 -> 600 Hz
exponential chirp, a 4 kHz tone) and a 100 Hz -> 8 kHz linear chirp.

Every method returns a per-coefficient IF estimate (the quantity that
reassignment and synchrosqueezing move energy to):

* cool-frames -- ``filterbankphasegrad`` (the gradient that
  ``filterbankreassign`` / ``filterbanksynchrosqueeze`` use), on a Gabor
  filterbank (``gabfilters``, Hann 1024/256 -- the closest cool-frames
  analogue of the STFT methods, though its responses are band-limited to
  1024 bins) and on its default ERB bank and a 24/oct CQT bank;
* librosa -- ``reassigned_spectrogram`` (Hann 1024/256);
* ssqueezepy -- the phase transform ``w`` of ``ssq_stft`` (Hann 1024/256)
  and of ``ssq_cwt`` (generalized Morse, defaults).

Score: over coefficients within 40 dB of the maximum and away from the
first/last 0.1 s, the energy-weighted fraction whose IF estimate lies
within +-1 % and +-3 % of the nearest true component, and the
energy-weighted median relative IF error.  On clean signals every method
saturates, so the same signals are also scored with white noise added at
10 dB and 0 dB SNR (fixed seed): the IF is estimated from the noisy
signal, and the weights are the *clean* signal's coefficient energies in the
same transform (the transforms are linear), so the score measures how well
each method still finds the components where they are, rather than
rewarding it for placing noise energy anywhere.  The weights are each
method's own coefficient energies (an IF estimate exists only per
coefficient of that method's transform), so a method's sampling density
shapes its weighting; this is the one score in the bundle not computed on a
common grid.  Fractions of energy tie within +-2 percentage points (t11).
Time: one call of the library's full reassignment / synchrosqueezing
routine.
"""

from __future__ import annotations

import warnings

import numpy as np

from _common import FS, LS, bench, emit, emit_tex, quiet, set_torch_threads, tex_escape
from _signals import fm_mix, linear_chirp


def score(t, f_hat, e, tracks, edge=0.1, e_clean=None):
    """Energy-weighted IF accuracy of estimates f_hat (Hz) at times t (s)."""
    t = np.asarray(t, float).ravel()
    f_hat = np.asarray(f_hat, float).ravel()
    e = np.asarray(e if e_clean is None else e_clean, float).ravel()
    keep = (e > 1e-4 * e.max()) & (t > edge) & (t < LS / FS - edge) & np.isfinite(f_hat)
    t, f_hat, e = t[keep], f_hat[keep], e[keep]
    idx = np.clip(np.round(t * FS).astype(int), 0, LS - 1)
    rel = np.min(np.stack([np.abs(f_hat - tr[idx]) / tr[idx] for tr in tracks]), axis=0)
    w = e / e.sum()
    order = np.argsort(rel)
    cw = np.cumsum(w[order])
    return {"within_1pct": float(w[rel <= 0.01].sum()),
            "within_3pct": float(w[rel <= 0.03].sum()),
            "median_rel_err": float(rel[order][np.searchsorted(cw, 0.5)]),
            "n_coeffs": int(keep.sum())}


def cf_method(design, label):
    from cool_frames.filterbanks import filterbankwin
    from cool_frames.phase import filterbankphasegrad, filterbankreassign
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, a, fc, L, info = design()
    gw = filterbankwin(g, a, L)[0]
    a_arr = np.broadcast_to(np.asarray(a, float).reshape(len(g), -1)[:, 0], (len(g),))
    fcn = np.asarray(fc, float) / FS * 2

    def estimates(x):
        tg, fg, s, _ = filterbankphasegrad(x, gw, a, L)
        T, F, E = [], [], []
        for m in range(len(g)):
            n = np.arange(len(s[m]))
            T.append(n * a_arr[m] / FS)
            F.append(np.asarray(tg[m]) * FS / 2)
            # ``s`` is already the squared magnitude; squaring it again (as
            # the first run did) weighted cool-frames by |c|^4 and every
            # other method by |X|^2, and moved its 40 dB floor to 20 dB.
            E.append(np.asarray(s[m], dtype=float))
        return np.concatenate(T), np.concatenate(F), np.concatenate(E)

    def full(x):
        return filterbankreassign(x, gw, a, L, fcn)

    return ("cool-frames", label, estimates, full)


def librosa_method():
    import librosa

    def run(x):
        return librosa.reassigned_spectrogram(x, sr=FS, n_fft=1024, hop_length=256)

    def estimates(x):
        freqs, times, mags = run(x)
        T = np.broadcast_to(np.arange(freqs.shape[1]) * 256 / FS, freqs.shape)
        return T, freqs, np.abs(mags) ** 2

    return ("librosa", "reassigned_spectrogram (STFT 1024/256)", estimates, run)


def ssq_stft_method():
    import ssqueezepy as sq

    def run(x):
        return sq.ssq_stft(x, window="hann", n_fft=1024, win_len=1024, hop_len=256,
                           fs=FS, get_w=True, dtype="float64")

    def estimates(x):
        Tx, Sx, ssq_freqs, Sfs, w = run(x)[:5]
        T = np.broadcast_to(np.arange(Sx.shape[1]) * 256 / FS, Sx.shape)
        return T, w, np.abs(Sx) ** 2

    return ("ssqueezepy", "ssq_stft (STFT 1024/256)", estimates, run)


def ssq_cwt_method():
    import ssqueezepy as sq
    wav = sq.Wavelet("gmw", dtype="float64")

    def run(x):
        return sq.ssq_cwt(x, wav, fs=FS, get_w=True)

    def estimates(x):
        Tx, Wx, ssq_freqs, scales, w = run(x)[:5]
        T = np.broadcast_to(np.arange(Wx.shape[1]) / FS, Wx.shape)
        return T, w, np.abs(Wx) ** 2

    return ("ssqueezepy", "ssq_cwt (GMW, default voices)", estimates, run)


def unit_check(meths):
    """A 4 kHz tone must come out at 4 kHz: guards every unit conversion above."""
    t = np.arange(LS) / FS
    x = np.sin(2 * np.pi * 4000.0 * t)
    out = {}
    for lib, lab, est, _ in meths:
        T, F, E = (np.asarray(v).ravel() for v in est(x))
        k = E > 0.5 * E.max()
        med = float(np.median(F[k]))
        out[f"{lib}: {lab}"] = med
        assert abs(med - 4000.0) < 40.0, f"unit check failed for {lib} {lab}: {med}"
    return out


def main() -> None:
    quiet()
    set_torch_threads()
    from _adapters import FMIN_CQT
    from cool_frames.filters import audfilters, cqtfilters, gabfilters
    meths = [cf_method(lambda: gabfilters(FS, LS, M=1024, a=256), "Gabor bank (Hann 1024/256)"),
             cf_method(lambda: audfilters(FS, LS, scale="erb"), "ERB bank (38 ch.)"),
             cf_method(lambda: cqtfilters(FS, LS, fmin=FMIN_CQT, bins=24), "CQT bank (24/oct)"),
             librosa_method(), ssq_stft_method(), ssq_cwt_method()]
    uc = unit_check(meths)
    print("Task 8 -- IF accuracy; unit check (4 kHz tone):",
          ", ".join(f"{k.split(':')[0]} {v:.1f}" for k, v in uc.items()))
    x1, tr1, _ = fm_mix()
    x2, tr2 = linear_chirp()
    rng = np.random.default_rng(20260919)
    noise = rng.standard_normal(LS)
    conds = {}
    for name, x, tracks in (("fm-mix", x1, tr1), ("chirp", x2, [tr2])):
        for snr in (None, 10, 0):
            if snr is None:
                conds[name] = (x, x, tracks)
            else:
                nz = noise * np.sqrt(np.mean(x ** 2) / np.mean(noise ** 2) / 10 ** (snr / 10))
                conds[f"{name}, {snr} dB SNR"] = (x + nz, x, tracks)
    rows = []
    for lib, lab, est, full in meths:
        r = {"library": lib, "method": lab}
        for name, (xn, xc, tracks) in conds.items():
            T, F, E = est(xn)
            Ec = None if xn is xc else est(xc)[2]
            r[name] = score(T, F, E, tracks, e_clean=Ec)
        r["time"] = bench(lambda: full(x1), min_rounds=3, min_time=0.2)
        rows.append(r)
        print(f"  {lib:12s} {lab:36s} " + " | ".join(
            f"{k}: {r[k]['within_3pct']*100:5.1f}%/{r[k]['median_rel_err']*100:5.2f}%"
            for k in conds) + f" | {r['time']['median_s']*1e3:7.0f} ms")
    from _common import fmt_ms
    cols = ["fm-mix", "fm-mix, 10 dB SNR", "fm-mix, 0 dB SNR",
            "chirp", "chirp, 10 dB SNR", "chirp, 0 dB SNR"]
    body = [r"\begin{tabular}{ll" + "r" * (len(cols) + 1) + "}", r"\toprule",
            r" & & \multicolumn{3}{c}{three-component mix} & \multicolumn{3}{c}{linear chirp} & \\",
            r"library & method & clean & 10\,dB & 0\,dB & clean & 10\,dB & 0\,dB & time (ms) \\",
            r"\midrule"]
    for r in rows:
        body.append(f"{r['library']} & {tex_escape(r['method'])} & "
                    + " & ".join(f"{r[c]['within_3pct']*100:.1f}" for c in cols)
                    + f" & {fmt_ms(r['time']['median_s'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    emit_tex("tab_t08_reassign", "\n".join(body))
    emit("t08_reassignment", {"fs": FS, "L": LS, "unit_check_hz": uc,
                               "conditions": list(conds), "rows": rows},
         fills="tab:t08 (IF accuracy)")


if __name__ == "__main__":
    main()
