"""Measurement behind filterbankconstphase's LTFAT options (2026-09-25).

Reproduces the numbers quoted in ``filterbankconstphase``'s docstring and in
``tests/regressions/test_ltfat_constphase_options.py``: spectral convergence of
PGHI on five banks and ten signals, for

* LTFAT's defaults for the magnitude-only estimate (``scaling='natural'``,
  ``phasemagrel='gabor'``) against the old hard-coded choice
  (``'peak'``, ``'wavelet'``);
* the heap ordered by the scaled magnitudes (LTFAT) or by the magnitudes as
  given, on the magnitude path and on the signal path;
* LTFAT's two-pass ``tol = [1e-1, 1e-10]`` against a single ``1e-6``.

Usage::

    python tests/crosslang/constphase_options_study.py SIGNAL_DIR [SIGNAL_DIR ...]

The measurement used 3 s (or the whole file, if shorter) of gspi,
cocktailparty (from 1 s), linus, traindoppler (from 2 s), greasy, Clar and
Piano2 from LTFAT 2.6.0's ``signals/`` folder, 3 s from 2 s into kongas and
nature1 from LibreOffice's ``gallery/sounds/``, and the synthetic signal
below; every file is resampled to 16 kHz and peak-normalised.  Files it does
not find are skipped.  It takes about an hour on one core.
"""

from __future__ import annotations

import json
import sys
import warnings
from math import gcd
from pathlib import Path

import numpy as np

FS = 16000
FILES = {
    "gspi": ("gspi.wav", 0.0),
    "cocktail": ("cocktailparty.wav", 1.0),
    "linus": ("linus.wav", 0.0),
    "traindop": ("traindoppler.wav", 2.0),
    "greasy": ("greasy.wav", 0.0),
    "clar": ("Clar.wav", 0.0),
    "piano2": ("Piano2.wav", 0.0),
    "kongas": ("kongas.wav", 2.0),
    "nature1": ("nature1.wav", 2.0),
}


def _load(path, start, secs=3.0):
    import soundfile as sf
    from scipy.signal import resample_poly

    x, fs = sf.read(path)
    if x.ndim > 1:
        x = x.mean(1)
    g = gcd(FS, int(fs))
    x = resample_poly(x, FS // g, int(fs) // g)
    x = x[int(start * FS) : int(start * FS) + int(secs * FS)]
    return x / np.max(np.abs(x))


def _synth(secs=2.0):
    t = np.arange(int(secs * FS)) / FS
    x = 0.5 * np.cos(2 * np.pi * (300 * t + 400 * t**2)) + 0.3 * np.cos(2 * np.pi * 1200 * t) * (
        1 + 0.5 * np.sin(2 * np.pi * 3 * t)
    )
    x[int(0.7 * FS) : int(0.72 * FS)] += np.random.default_rng(1).standard_normal(int(0.02 * FS))
    return x


def _bank(name, Ls):
    from cool_frames.numpy.filters import audfilters, cqtfilters, greenwoodfilters, waveletfilters

    g, a, fc, L, info = {
        "aud": lambda: audfilters(FS, Ls),
        "aud05": lambda: audfilters(FS, Ls, spacing=0.5),
        "cqt": lambda: cqtfilters(FS, Ls, fmin=50, bins=24),
        "wav": lambda: waveletfilters(FS, Ls, fmin=50, bins=12),
        "green": lambda: greenwoodfilters(FS, Ls),
    }[name]()
    tfr = info["tfr"]
    tfr = tfr(L) if callable(tfr) else np.asarray(tfr, float)
    return g, a, np.asarray(fc, float), L, np.sqrt(np.broadcast_to(tfr, (len(g),)).astype(float))


def _row(x, bank):
    from cool_frames.numpy.filterbanks import filterbank, filterbankdual, ifilterbank
    from cool_frames.numpy.filterbanks._utils import normalise_a
    from cool_frames.numpy.phase import filterbankconstphase, filterbankphasegrad
    from cool_frames.numpy.phase._constphase import heap_pghi
    from cool_frames.numpy.phase._fbphasegradfrommag import (
        comp_filterbankneighbors,
        comp_filterbankphasegradfrommag,
    )

    g, a, fc, L, sq = bank
    M = len(g)
    gd = filterbankdual(g, a, L)
    an = normalise_a(a, M)
    ar = an[:, 0] / an[:, 1]
    s = [np.abs(np.asarray(ci)).ravel() for ci in filterbank(x, g, a, L)]
    N = np.array([len(v) for v in s])
    S = np.concatenate(s)
    fcn = fc / FS * 2
    off = np.concatenate([[0], np.cumsum(N)])

    def score(c):
        y = np.real(ifilterbank(c, gd, a, Ls=len(x)))[: len(x)]
        S2 = np.concatenate([np.abs(np.asarray(v)).ravel() for v in filterbank(y, g, a, L)])
        return float(20 * np.log10(np.linalg.norm(S2 - S) / np.linalg.norm(S)))

    def from_phase(ph, heap_abss):
        low = heap_abss <= heap_abss.max() * 1e-6
        ph[low] = np.random.default_rng(0).uniform(0, 2 * np.pi, int(low.sum()))
        return [s[m] * np.exp(1j * ph[off[m] : off[m + 1]]) for m in range(M)]

    r = {}
    for lab, kw in (
        ("default", {}),
        ("old options", dict(scaling="peak", phasemagrel="wavelet")),
        ("two-pass tol", dict(tol=(1e-1, 1e-10))),
    ):
        r[lab] = score(filterbankconstphase(s, a, fc, sqtfr=sq, fs=FS, rng=0, **kw)[0])
    nat = 1 / np.sqrt(ar)
    ab = np.concatenate([v * nat[m] for m, v in enumerate(s)])
    NEIGH, pos = comp_filterbankneighbors(ar, M, N, do_real=True)
    tg, fg, _ = comp_filterbankphasegradfrommag(ab, N, ar, M, sq, fcn, NEIGH, pos, do_tfrdiff=True)
    r["default, heap on scaled"] = score(
        from_phase(heap_pghi(ab, tg, fg, list(N), list(ar), fcn, tol=1e-6), ab)
    )
    r["signal"] = score(filterbankconstphase(x, g, a, L, fc, rng=0)[0])
    tgs, fgs, _, _ = filterbankphasegrad(x, g, a, L)
    tgs = np.concatenate([np.asarray(v).ravel() for v in tgs])
    fgs = np.concatenate([np.asarray(v).ravel() for v in fgs])
    r["signal, heap on scaled"] = score(
        from_phase(heap_pghi(ab, tgs, fgs, list(N), list(ar), fcn, tol=1e-6), ab)
    )
    return r


def main(dirs):
    warnings.filterwarnings("ignore")
    sigs = {}
    for name, (fname, start) in FILES.items():
        for d in dirs:
            p = Path(d) / fname
            if p.exists():
                sigs[name] = _load(p, start)
                break
    sigs["synth"] = _synth()
    out = {}
    for b in ("aud", "aud05", "cqt", "green", "wav"):
        for sn, x in sigs.items():
            out[f"{b}/{sn}"] = r = _row(x, _bank(b, len(x)))
            print(f"{b:6s} {sn:9s} " + " ".join(f"{k}={v:7.2f}" for k, v in r.items()), flush=True)

    def compare(p, q):
        d = np.array([v[p] - v[q] for v in out.values()])
        print(
            f"{p} vs {q}: better on {int((d < -0.05).sum())}, worse on {int((d > 0.05).sum())} "
            f"of {d.size}; mean {d.mean():+.2f} dB, from {d.min():+.2f} to {d.max():+.2f}"
        )

    compare("default", "old options")
    compare("two-pass tol", "default")
    compare("default, heap on scaled", "default")
    compare("signal, heap on scaled", "signal")
    Path("constphase_options_study.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
