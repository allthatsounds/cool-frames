"""
numpy/layer3/_phasegrad.py
==========================
Phase-gradient computation for non-uniform filterbanks.

MATLAB originals
----------------
  layer3/phase_processing/comp_filterbankphasegrad.m
  layer3/phase_processing/comp_phasegradfilters.m
"""

from __future__ import annotations

import numpy as np

from ..filterbanks._core import filterbank
from ..filterbanks._utils import normalise_a
from ..filters._design import filterbanklength
from ..filters._hval import eval_H as _eval_H

# ---------------------------------------------------------------------------
# comp_phasegradfilters – build derivative filters ch and cd
# ---------------------------------------------------------------------------


def comp_phasegradfilters(g: list[dict], a, L: int) -> tuple[list[dict], list[dict]]:
    """Build the time-derivative (cd) and frequency-derivative (ch) filter banks.

    For a band-limited filter with transfer function H_m:
      - cd[m] = H_m * (-j * 2*pi * k / L)    (time derivative, multiply by freq)
      - ch[m] = H_m * (-j * n)                (freq derivative, multiply by time-ramp)

    Both operate in the frequency domain by pointwise multiplication of
    the filter's frequency response.

    Parameters
    ----------
    g : list of M filter dicts
    a : hop sizes
    L : DFT length

    Returns
    -------
    ch : list of M filter dicts (group-delay derivative)
    cd : list of M filter dicts (instantaneous-frequency derivative)

    Examples
    --------
    >>> from cool_frames.numpy.filters import audfilters
    >>> from cool_frames.numpy.phase._phasegrad import comp_phasegradfilters
    >>> g, a, fc, L, _info = audfilters(8000, 8000)
    >>> ch, cd = comp_phasegradfilters(g, a, L)
    >>> len(ch) == len(g) and len(cd) == len(g)
    True
    """
    len(g)
    ch = []
    cd = []

    for _m, gm in enumerate(g):
        if "H" in gm:
            # Filter dicts from different design functions store H either as
            # a callable (lazy: audfilters, cqtfilters) or as a precomputed
            # ndarray (eager: gabfilters). Normalise to a callable so the
            # derivative-filter constructors below can treat them uniformly.
            _H_raw = gm["H"]
            if callable(_H_raw):
                H_callable = _H_raw
            else:
                _H_arr_static = np.asarray(_H_raw)

                def H_callable(L_=None, _Hc=_H_arr_static):
                    return _Hc

            _fo_raw = gm["foff"]
            if callable(_fo_raw):
                fo_callable = _fo_raw
            else:

                def fo_callable(L_=None, _fc=int(_fo_raw)):
                    return _fc

            # --- gd: frequency-weighted (for instantaneous frequency / tgrad) ---
            # MATLAB: gd.H = fftindex(tempind) .* g.H
            # Multiply compact filter by centered DFT indices (Nyquist set to 0).
            def _make_cd(H_c, fo_c, L_):
                """Create frequency-weighted derivative filter (instantaneous frequency).

                Multiplies the filter response by centered DFT indices, implementing
                the time-domain derivative in the frequency domain.
                """
                H_vals = np.asarray(_eval_H(H_c, L_), dtype=complex)
                n_h = len(H_vals)
                fo_v = int(fo_c(L_)) if callable(fo_c) else int(fo_c)
                # Signed DFT indices over the filter's own support.
                #
                # These must stay CONTIGUOUS.  Reducing each index mod L and
                # then centring it about L/2 independently -- which is what
                # this did until v0.2.0 -- splits any channel whose support
                # crosses L/2: the lower half keeps indices near +L/2 and the
                # upper half is thrown to near -L/2.  The frequency-weighted
                # response then very nearly cancels, and the instantaneous
                # frequency this filter exists to measure comes out at roughly
                # zero instead of roughly Nyquist.
                #
                # Exactly one channel per bank crosses L/2: the Nyquist
                # complement, which is symmetric about the fold because a real
                # filterbank's top channel has to be.  On cqtfilters at
                # fs = 8000, Ls = 4096 it occupies bins 2774..3058 with
                # L/2 = 2916, and the split put its phase-gradient deviation
                # at -5106.8 Hz where MATLAB LTFAT reports 0.0; every other
                # channel already agreed with LTFAT to about 0.6 Hz.  With the
                # support kept contiguous that channel lands at 18.0 Hz and
                # the rest are untouched.
                #
                # Shifting by a whole multiple of L keeps the mapping to DFT
                # bins exact while putting the support's midpoint in
                # [-L/2, L/2], which is the branch a real bank wants.  There is
                # no separate "Nyquist = 0" clause any more: an index lands on
                # L/2 only when the support contains that bin, and that is
                # precisely the straddling case, where zeroing it would remove
                # the centre of the very channel being measured.
                if n_h == 0:
                    return H_vals  # narrower than a bin: nothing to weight
                k_cent = np.arange(fo_v, fo_v + n_h).astype(float)
                k_cent -= L_ * np.round(0.5 * (k_cent[0] + k_cent[-1]) / L_)
                return k_cent * H_vals

            # --- gh: time-weighted (for group delay / fgrad) ---
            # MATLAB: gh.H = L/Lg * real(fftshift(ifft(1j*n*fft(fftshift(H)))))
            # Compute the periodic time-derivative of the compact filter.
            def _make_ch(H_c, fo_c, L_):
                """Create time-weighted derivative filter (group delay).

                Computes the periodic time-domain derivative of the compact filter
                using FFT roundtrip, scaling by L/n_h for proper normalization.
                """
                H_vals = np.asarray(_eval_H(H_c, L_), dtype=complex)
                n_h = len(H_vals)
                if n_h == 0:
                    return np.zeros(0)  # an empty channel (DEFECT_REGISTER N3)
                # fftindex(Lg, 0): centered indices of length n_h, Nyquist=0
                n_idx = np.arange(n_h, dtype=float)
                nyq_n = n_h // 2
                n_idx[n_idx > nyq_n] -= n_h
                if n_h % 2 == 0:
                    n_idx[int(nyq_n)] = 0.0  # Nyquist to 0
                # Time-domain derivative via FFT roundtrip
                H_cent = np.fft.fftshift(H_vals)
                H_fft = np.fft.fft(H_cent)
                H_deriv = np.fft.ifft(1j * n_idx * H_fft)
                return (L_ / n_h) * np.real(np.fft.fftshift(H_deriv))

            H_ref = H_callable
            fo_ref = fo_callable

            cd_m = dict(gm)
            cd_m["H"] = lambda L_, _H=H_ref, _fo=fo_ref: _make_cd(_H, _fo, L_)
            cd_m["foff"] = fo_ref

            ch_m = dict(gm)
            ch_m["H"] = lambda L_, _H=H_ref, _fo=fo_ref: _make_ch(_H, _fo, L_)
            ch_m["foff"] = fo_ref

        else:
            # FIR filter: derive time-domain via differentiation
            h = np.asarray(gm.get("h", np.array([])))
            n = np.arange(len(h))
            cd_m = dict(gm)
            cd_m["h"] = h * (-1j * 2 * np.pi / L * n)
            ch_m = dict(gm)
            ch_m["h"] = h * (-1j * n)

        cd.append(cd_m)
        ch.append(ch_m)

    return ch, cd


# ---------------------------------------------------------------------------
# comp_filterbankphasegrad – core computation
# ---------------------------------------------------------------------------


def comp_filterbankphasegrad(
    c: list[np.ndarray], ch: list[np.ndarray], cd: list[np.ndarray], L: int, minlvl: float = 1e-6
) -> tuple:
    """Compute phase gradients from filterbank coefficients.

    Ports ``comp_filterbankphasegrad.m``. cool_frames deviation: the returned
    spectrogram is the *true* ``s[m] = abs(c[m])^2`` (so ``s`` equals the
    coefficient power to float precision), while the ``minlvl`` floor
    ``sden[m] = max(abs(c[m])^2, minlvl*max(abs(c))^2)`` is applied ONLY as the
    division denominator for the gradients (avoiding divide-by-zero). MATLAB
    returns the floored value as ``s``, which leaks the floor into the
    spectrogram (and into reassignment, which uses ``s`` as an energy weight).
      s[m]     = abs(c[m])^2
      tgrad[m] = real(cd[m] * conj(c[m]) / sden[m]) / L * 2,  clipped to [-2,2]
      fgrad[m] = imag(ch[m] * conj(c[m]) / sden[m])

    Parameters
    ----------
    c, ch, cd : lists of M coefficient arrays (phase-gradient filter outputs)
    L         : signal length (DFT length)
    minlvl    : relative floor for the spectrogram denominator

    Returns
    -------
    tgrad : list of M real arrays
        Normalized instantaneous frequency.
    fgrad : list of M real arrays
        Group delay in samples.
    s     : list of M non-negative arrays
        Spectrogram (squared magnitude).

    Examples
    --------
    >>> import numpy as np
    >>> from cool_frames.numpy.phase._phasegrad import (
    ...     comp_filterbankphasegrad
    ... )
    >>> c = [np.random.randn(10, 2) + 1j*np.random.randn(10, 2) for _ in range(3)]
    >>> ch = [np.random.randn(10, 2) + 1j*np.random.randn(10, 2) for _ in range(3)]
    >>> cd = [np.random.randn(10, 2) + 1j*np.random.randn(10, 2) for _ in range(3)]
    >>> tgrad, fgrad, s = comp_filterbankphasegrad(c, ch, cd, 8000)
    >>> len(tgrad) == 3
    True
    """
    # Global maximum for the floor
    all_abs = np.concatenate([np.abs(np.asarray(cm)).ravel() for cm in c])
    lvl = minlvl * float(np.max(all_abs**2)) if all_abs.size > 0 else minlvl

    tgrad_out = []
    fgrad_out = []
    s_out = []

    for m in range(len(c)):
        cm = np.asarray(c[m])
        chm = np.asarray(ch[m])
        cdm = np.asarray(cd[m])

        sm = np.abs(cm) ** 2  # true spectrogram |c|^2
        sm_den = np.maximum(sm, lvl)  # floored ONLY as the gradient
        # denominator (avoid divide-by-zero)

        tg = np.real(cdm * np.conj(cm) / sm_den) / L * 2
        # Clip to [-2, 2] (as in MATLAB)
        tg = tg * (np.abs(tg) <= 2)

        fg = np.imag(chm * np.conj(cm) / sm_den)

        tgrad_out.append(tg.real)
        fgrad_out.append(fg.real)
        s_out.append(sm.real)  # return the true |c|^2, not the floor

    return tgrad_out, fgrad_out, s_out


# ---------------------------------------------------------------------------
# filterbankphasegrad – public API
# ---------------------------------------------------------------------------


def filterbankphasegrad(f, g: list[dict], a, L: int | None = None, minlvl: float = 1e-6) -> tuple:
    """Compute phase gradients for a filterbank.

    Parameters
    ----------
    f     : signal (Ls,)
    g     : list of M filter dicts
    a     : hop sizes
    L     : DFT length (computed from Ls and a if omitted)
    minlvl: relative spectrogram floor

    Returns
    -------
    tgrad : list of M real arrays  (normalised instantaneous frequency)
    fgrad : list of M real arrays  (group delay in samples)
    s     : list of M non-negative arrays  (spectrogram)
    c     : list of M complex arrays  (filterbank coefficients)

    Examples
    --------
    >>> import numpy as np
    >>> from cool_frames.numpy.filters import audfilters
    >>> from cool_frames.numpy.phase import filterbankphasegrad
    >>> x = np.random.randn(8000)
    >>> g, a, fc, L, _info = audfilters(8000, len(x))
    >>> tgrad, fgrad, s, c = filterbankphasegrad(x, g, a, L)
    >>> len(tgrad) == len(g)  # same number of channels
    True
    >>> all(tg.shape[0] > 0 for tg in tgrad)  # all non-empty
    True
    """
    f = np.asarray(f)
    M = len(g)
    a_norm = normalise_a(a, M)

    if L is None:
        L = filterbanklength(len(f), a_norm)

    gab = _gabor_derivative_coefficients(f, g, a_norm, L)
    if gab is not None:
        c, ch_c, cd_c = gab
    else:
        # Build derivative filters
        ch, cd = comp_phasegradfilters(g, a_norm, L)

        # Run all three filterbanks
        c = filterbank(f, g, a_norm, L=L)
        ch_c = filterbank(f, ch, a_norm, L=L)
        cd_c = filterbank(f, cd, a_norm, L=L)

    tgrad, fgrad, s = comp_filterbankphasegrad(c, ch_c, cd_c, L, minlvl)
    return tgrad, fgrad, s, c


# ---------------------------------------------------------------------------
# Gabor banks: the derivative coefficients through the DGT
# ---------------------------------------------------------------------------
#
# A ``gabfilters`` channel stores the whole L-point transform of its window,
# so the derivative banks above -- responses evaluated from callables, one
# L-point FFT pair per channel for ``ch`` -- cost O(M2 L) twice: 3 s for a
# 1024/256 bank at L = 2**16.  Channel k of an unedited bank stores
# ``s_k * G`` at offset ``foff_k``, one response G for every channel.  So
#
#   ch_k = s_k * _make_ch(G)                        a Gabor bank of one window;
#   cd_k = (foff_k - L r_k + L//2) * H_k + s_k * (i - L//2) * G[i]
#                                                    (``_make_cd``'s centred
#        index, split into the channel's centre and an offset from it),
#
# and both take the Gabor transform of ``filterbank``'s fast path.


def _gabor_derivative_coefficients(f, g: list[dict], a_norm, L: int):
    """``(c, ch_c, cd_c)`` for an unedited Gabor bank with an interior
    channel (edge scale 1), equal to the generic derivative banks' to
    rounding; otherwise ``None``."""
    from ..core._core import involute
    from ..filterbanks._utils import _gabor_fast
    from ..filters._gabfilters import _gab_bank, _gab_edge_scale

    gab = _gabor_fast(g, a_norm, L)
    if gab is None or len(g) < 3:
        return None
    _win, a, M, real = gab
    scale = _gab_edge_scale(M, real, len(g))
    ref = int(np.flatnonzero(scale == 1.0)[0]) if np.any(scale == 1.0) else None
    if ref is None:
        return None
    G = np.asarray(g[ref]["H"], dtype=complex)
    fs = g[0].get("fs")

    def window_of(R):
        """The window ``_gab_bank`` turns into the response R."""
        return involute(np.fft.ifft(np.fft.ifftshift(R)))

    h = L // 2
    ch_ref = comp_phasegradfilters([{"H": G, "foff": 0}], np.array([[a, 1]]), L)[0][0]["H"](L)
    ch_bank = _gab_bank(window_of(np.asarray(ch_ref, dtype=complex)), a, M, L, fs, real)
    cd_bank = _gab_bank(window_of((np.arange(L) - h) * G), a, M, L, fs, real)
    c = filterbank(f, g, a_norm, L=L)
    ch_c = filterbank(f, ch_bank, a_norm, L=L)
    cd_off = filterbank(f, cd_bank, a_norm, L=L)
    cd_c = []
    for gm, cm, dm in zip(g, c, cd_off):
        fo = int(gm["foff"])
        r = int(np.round(0.5 * (2 * fo + L - 1) / L))
        cd_c.append((fo - L * r + h) * cm + dm)
    return c, ch_c, cd_c
