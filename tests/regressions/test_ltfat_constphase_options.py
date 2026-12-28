"""
test_ltfat_constphase_options.py
================================
Regression tests for ``filterbankconstphase`` against LTFAT's own options, and
for the defects found while comparing the two (2026-09-25).

1. The magnitude path hard-coded the equivalent of LTFAT's ``'peakscaling'``
   and ``'wavelet'``, where LTFAT defaults to ``'naturalscaling'`` and
   ``'gabor'``, and offered no way to choose.  Both are now options with
   LTFAT's defaults, applied to the magnitude-only gradient estimate.
   Measured spectral convergence of LTFAT's defaults against the old choice
   (dB, negative = better), magnitude path, fs = 16 kHz, 3 s of seven of
   LTFAT's test signals and three others, 50 signal-bank pairs:

   =================================  ===============  ==================
   bank                               mean difference  range
   =================================  ===============  ==================
   waveletfilters(fmin=50, 12/oct)    -1.97 dB         -4.09 to +0.25 dB
   audfilters(spacing=0.5)            -0.25 dB         -1.06 to +0.28 dB
   audfilters (1 ERB, default)        -0.11 dB         -0.55 to +0.03 dB
   greenwoodfilters                   +0.01 dB         -0.22 to +0.13 dB
   cqtfilters(24/oct)                 -0.00 dB         -0.17 to +0.19 dB
   =================================  ===============  ==================

   Better on 28 pairs, worse on 9 (by at most 0.28 dB).  LTFAT also orders
   its heap by the scaled magnitudes; that was worse on 28 pairs with exact
   gradients and no better on average with estimated ones, so the heap keeps
   the magnitudes as given.
2. The heap accepted ``tol`` and ignored it: it integrated through the
   coefficients below the threshold (randomising them only afterwards), so an
   island separated from the seed by the noise floor was entered at its
   quietest edge along a path through noise instead of being seeded at its
   own peak.  It now follows LTFAT's ``comp_filterbankheapint``: below-``tol``
   coefficients are closed, and each island is seeded at its loudest
   coefficient.  A sequence of thresholds runs LTFAT's multi-pass
   (``comp_filterbankmaskedheapint``).  LTFAT's default ``[1e-1, 1e-10]`` is
   available but not the default: against a single ``1e-6`` it lost on 20 of
   the 50 pairs above, by up to 7.3 dB, and gained on 9, by up to 2.9 dB.
3. Fractional hops were truncated to their numerator (a hop of 16000/55
   became 16000) on both paths, in the estimator's neighbour positions and in
   the heap's time steps.  Magnitude-path PGHI on
   ``audfilters(sampling='fractional')`` scored -4.8 dB against -9.7 dB for
   the same bank with integer hops.
4. ``waveletfilters`` appended its Nyquist highpass complement even when the
   top wavelet already sat at Nyquist -- the default, since ``fmax`` defaults
   to fs/2 -- adding a second channel at fs/2 a few bins wide.  The magnitude
   estimator divides by the centre-frequency gap between adjacent channels,
   so that channel pair was NaN, and the heap spread the NaN into 8-52 % of
   the phases (five configurations, default ones among them).  The designer no longer adds the complement there, and the
   estimator (both backends) leaves out a side whose gap is zero.
5. The torch estimator looped over coefficients in Python: about 300x slower
   than the vectorised form now in place (1.4 s against 5 ms on a 4000-sample
   ERB bank), which is bit-identical to the NumPy estimator in float64.  Its
   neighbour positions were float32, exact only up to 2**24 samples.

6. ``waveletfilters`` left the sampling rate off its wavelets and stamped its
   complements with the normalised 2.0 of their construction; the signal path
   of ``filterbankconstphase`` read ``fs`` from the first filter alone, so it
   took fs = 2 and put every centre frequency at thousands of times its value.
   PGHI with exact gradients scored -4 dB on a wavelet bank where the
   magnitude path reached -30 dB.  Every filter now carries fs in Hz, and the
   signal path uses an explicit ``fs`` first, then the filters' own, which
   must agree.

7. ``waveletfilters`` computes each channel's ``tfr`` from an equivalent
   Cauchy order, which LTFAT finds with ``wpghi_findalpha`` for every wavelet
   but the Cauchy one.  The port left it undefined, so ``info['tfr']`` was 0
   on every channel of a Morlet or spline bank and 80-94 % of the
   magnitude-path phases were NaN.  ``wpghi_findalpha``'s search is ported.

Each test fails on 53bb8d2, the commit before these fixes, except those that
guard what the fixes must not change.
"""

from __future__ import annotations

import time
import warnings

import pytest

import numpy as np
from cool_frames.numpy.filterbanks import filterbank, filterbankdual, ifilterbank
from cool_frames.numpy.filters import audfilters, waveletfilters
from cool_frames.numpy.phase import filterbankconstphase
from cool_frames.numpy.phase._constphase import heap_pghi
from cool_frames.numpy.phase._fbphasegradfrommag import (
    comp_filterbankneighbors,
    comp_filterbankphasegradfrommag,
)


def _sc_db(g, a, L, s, c_rec, Ls):
    gd = filterbankdual(g, a, L)
    y = np.real(ifilterbank(c_rec, gd, a, Ls=Ls))[:Ls]
    c2 = filterbank(y, g, a, L)
    S = np.concatenate([np.asarray(v).ravel() for v in s])
    S2 = np.concatenate([np.abs(np.asarray(v)).ravel() for v in c2])
    return 20 * np.log10(np.linalg.norm(S2 - S) / np.linalg.norm(S))


def _signal(fs, Ls):
    t = np.arange(Ls) / fs
    return (
        np.cos(2 * np.pi * (200 * t + 600 * t**2))
        + 0.5 * np.cos(2 * np.pi * 1500 * t) * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))
        + 0.05 * np.random.default_rng(0).standard_normal(Ls)
    )


def _magnitudes(g, a, L, x):
    return [np.abs(np.asarray(ci)) for ci in filterbank(x, g, a, L)]


# ---------------------------------------------------------------------------
# 1. LTFAT's scaling and phase-magnitude relation
# ---------------------------------------------------------------------------


def test_ltfat_defaults_beat_the_old_hard_coded_choice_on_a_wavelet_bank():
    fs, Ls = 8000, 8000
    g, a, fc, L, info = waveletfilters(fs, Ls, fmin=50, bins=12)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    sq = np.sqrt(np.asarray(info["tfr"], float))
    new, _ = filterbankconstphase(s, a, fc, sqtfr=sq, fs=fs, rng=0)
    old, _ = filterbankconstphase(
        s, a, fc, sqtfr=sq, fs=fs, rng=0, scaling="peak", phasemagrel="wavelet"
    )
    sc_new, sc_old = _sc_db(g, a, L, s, new, Ls), _sc_db(g, a, L, s, old, Ls)
    # measured -33.1 against -27.5
    assert sc_new < sc_old - 3.0, (sc_new, sc_old)


def test_the_options_do_what_ltfat_documents():
    """'natural' scales channel m by 1/sqrt(a_m) in the gradient estimate,
    'gabor' switches on the tfr-difference term, the heap orders by the
    magnitudes as given, and so do the output magnitudes."""
    fs, Ls = 8000, 4000
    g, a, fc, L, info = audfilters(fs, Ls, spacing=0.5)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    M = len(g)
    sq = np.sqrt(np.asarray(info["tfr"], float))
    a_arr = np.asarray(a, float)
    fcn = np.asarray(fc, float) / fs * 2
    N = np.array([len(v) for v in s])
    NEIGH, pos = comp_filterbankneighbors(a_arr, M, N, do_real=True)

    for scaling, scal in (
        ("natural", 1 / np.sqrt(a_arr)),
        ("peak", np.ones(M)),
        (np.linspace(1, 2, M), np.linspace(1, 2, M)),
    ):
        for rel, tfrdiff in (("gabor", True), ("wavelet", False)):
            ab = np.concatenate([v * scal[m] for m, v in enumerate(s)])
            tg, fg, _ = comp_filterbankphasegradfrommag(
                ab, N, a_arr, M, sq, fcn, NEIGH, pos, gderivweight=0.5, do_tfrdiff=tfrdiff
            )
            # the heap orders by the magnitudes as given
            ph = heap_pghi(np.concatenate(s), tg, fg, list(N), list(a_arr), fcn, tol=1e-6)
            c, used = filterbankconstphase(
                s, a, fc, sqtfr=sq, fs=fs, rng=0, scaling=scaling, phasemagrel=rel
            )
            got = np.concatenate([np.angle(v) for v in c])
            u = np.concatenate(used)
            assert np.allclose(np.exp(1j * got[u]), np.exp(1j * ph[u]), atol=1e-12)
            assert np.allclose(
                np.concatenate([np.abs(v) for v in c]), np.concatenate(s), rtol=1e-12
            )


def test_invalid_options_raise():
    fs, Ls = 8000, 2000
    g, a, fc, L, info = audfilters(fs, Ls)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    sq = np.sqrt(np.asarray(info["tfr"], float))
    for kw in (
        dict(scaling="energy"),
        dict(scaling=np.ones(3)),
        dict(phasemagrel="cauchy"),
        dict(tol=(1e-10, 1e-1)),
        dict(tol=-1.0),
    ):
        with pytest.raises(ValueError):
            filterbankconstphase(s, a, fc, sqtfr=sq, fs=fs, rng=0, **kw)


# ---------------------------------------------------------------------------
# 2. tol is honoured, islands are seeded at their peak, multi-pass
# ---------------------------------------------------------------------------


def test_the_heap_does_not_integrate_through_the_noise_floor():
    """One channel, two loud islands separated by one quiet coefficient.  The
    second island must be seeded at its own peak with phase 0, not reached
    through the quiet coefficient."""
    abss = np.array([1.0, 0.9, 1e-9, 0.5, 0.8, 0.6])
    tgrad = np.full(6, 0.1)
    fgrad = np.zeros(6)
    phase = heap_pghi(abss, tgrad, fgrad, [6], [4], np.array([0.0]), tol=1e-3)
    step = 4 * 0.1 * np.pi
    assert phase[0] == 0.0 and phase[1] == pytest.approx(step)
    assert phase[2] == 0.0  # closed: left for the caller
    assert phase[4] == 0.0  # the second island's seed
    assert phase[3] == pytest.approx(-step)
    assert phase[5] == pytest.approx(step)
    # with the threshold below the quiet coefficient, one path runs through it
    through = heap_pghi(abss, tgrad, fgrad, [6], [4], np.array([0.0]), tol=1e-12)
    assert through[4] == pytest.approx(4 * step)


def test_tol_zero_reproduces_the_single_seed_heap():
    """With nothing below the threshold, the heap is the one the loudest-path
    tests pin (every coefficient is reachable from the global maximum)."""
    rng = np.random.default_rng(3)
    N, a_int = [30, 25, 40], [16, 19, 12]
    fc = np.array([0.1, 0.4, 0.8])
    abss = rng.random(sum(N)) + 0.1
    tg, fg = rng.standard_normal(sum(N)) * 0.1, rng.standard_normal(sum(N))
    p0 = heap_pghi(abss, tg, fg, N, a_int, fc, tol=0.0)
    p1 = heap_pghi(abss, tg, fg, N, a_int, fc, tol=1e-3)  # still nothing below
    assert np.array_equal(p0, p1)
    assert p0[int(np.argmax(abss))] == 0.0


def test_a_tolerance_sequence_continues_from_the_first_pass():
    fs, Ls = 8000, 4000
    g, a, fc, L, info = audfilters(fs, Ls, spacing=0.5)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    sq = np.sqrt(np.asarray(info["tfr"], float))
    one, used1 = filterbankconstphase(s, a, fc, sqtfr=sq, fs=fs, rng=0, tol=1e-1)
    two, used2 = filterbankconstphase(s, a, fc, sqtfr=sq, fs=fs, rng=0, tol=(1e-1, 1e-6))
    u1, u2 = np.concatenate(used1), np.concatenate(used2)
    p1 = np.concatenate([np.angle(v) for v in one])
    p2 = np.concatenate([np.angle(v) for v in two])
    assert u1.sum() < u2.sum() and np.all(u2[u1])
    # the first pass's phases are kept exactly
    assert np.allclose(np.exp(1j * p1[u1]), np.exp(1j * p2[u1]), atol=1e-12)
    # the usedmask of the last pass is the last threshold on the magnitudes
    ab = np.concatenate(s)
    assert np.array_equal(u2, ab > ab.max() * 1e-6)


# ---------------------------------------------------------------------------
# 3. fractional hops
# ---------------------------------------------------------------------------


def test_fractional_hops_are_not_truncated():
    fs, Ls = 16000, 16000
    x = _signal(fs, Ls)
    scores = {}
    for sampling in ("regsampling", "fractional"):
        g, a, fc, L, info = audfilters(fs, Ls, sampling=sampling)
        s = _magnitudes(g, a, L, x)
        sq = np.sqrt(np.asarray(info["tfr"], float))
        c, _ = filterbankconstphase(s, a, fc, sqtfr=sq, fs=fs, rng=0)
        scores[sampling] = _sc_db(g, a, L, s, c, Ls)
        if sampling == "fractional":
            a_arr = np.asarray(a)
            assert a_arr.ndim == 2 and np.any(a_arr[:, 1] != 1)
            N = np.array([len(v) for v in s])
            _, pos = comp_filterbankneighbors(a_arr[:, 0] / a_arr[:, 1], len(g), N, do_real=True)
            last = np.cumsum(N) - 1
            assert np.allclose(pos[1, last] + a_arr[:, 0] / a_arr[:, 1], L)
            sig, _ = filterbankconstphase(x, g, a, L, fc, rng=0)
            scores["fractional signal"] = _sc_db(g, a, L, s, sig, Ls)
    # truncated hops scored 4.9 dB worse than the integer-hop bank
    assert scores["fractional"] < scores["regsampling"] + 1.0, scores
    assert scores["fractional signal"] < -15.0, scores


# ---------------------------------------------------------------------------
# 4. no duplicate Nyquist channel, no NaN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fs,Ls,kw",
    [
        (16000, 16000, {}),
        (16000, 16000, dict(fmin=50, bins=12)),
        (16000, 16000, dict(fmin=50, bins=12, lowpass="repeat")),
        (8000, 4096, {}),
    ],
)
def test_waveletfilters_has_one_channel_per_centre_frequency(fs, Ls, kw):
    g, a, fc, L, info = waveletfilters(fs, Ls, **kw)
    assert np.all(np.diff(np.asarray(fc, float)) > 0)
    x = np.random.default_rng(0).standard_normal(Ls)
    c = filterbank(x, g, a, L)
    y = np.real(ifilterbank(c, filterbankdual(g, a, L), a, Ls=Ls))[:Ls]
    assert np.linalg.norm(y - x) / np.linalg.norm(x) < 1e-10
    s = [np.abs(ci) for ci in c]
    cr, _ = filterbankconstphase(
        s, a, fc, sqtfr=np.sqrt(np.asarray(info["tfr"], float)), fs=fs, rng=0
    )
    assert all(np.all(np.isfinite(np.angle(v))) for v in cr)


def test_waveletfilters_still_adds_the_complement_below_nyquist():
    _g, _a, fc, _L, _info = waveletfilters(16000, 16000, fmin=50, fmax=6400, bins=12)
    assert fc[-1] == pytest.approx(8000.0) and fc[-2] == pytest.approx(6400.0)


def test_the_estimator_skips_a_side_with_zero_centre_frequency_gap():
    """Channels 1 and 2 share a centre frequency.  Channel 1's upper side and
    channel 2's lower side are left out, as if absent -- in both backends."""
    rng = np.random.default_rng(1)
    M, N, a = 4, np.array([20, 20, 20, 20]), np.array([8.0, 8.0, 8.0, 8.0])
    fcn = np.array([0.2, 0.5, 0.5, 0.8])
    abss = rng.random(80) + 0.1
    sq = np.ones(M)
    NEIGH, pos = comp_filterbankneighbors(a, M, N, do_real=True)
    tg, fg, _ = comp_filterbankphasegradfrommag(abss, N, a, M, sq, fcn, NEIGH, pos)
    assert np.all(np.isfinite(tg)) and np.all(np.isfinite(fg))
    # channel 1 with its upper side removed equals channel 1 of a bank that
    # has no channel above it
    tg3, _, _ = comp_filterbankphasegradfrommag(
        abss[:40],
        N[:2],
        a[:2],
        2,
        sq[:2],
        fcn[:2],
        *comp_filterbankneighbors(a[:2], 2, N[:2], do_real=True),
    )
    assert np.array_equal(tg[20:40], tg3[20:40])

    torch = pytest.importorskip("torch")
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankneighbors as t_neighbors,
    )
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankphasegradfrommag as t_grad,
    )

    NEt, post = t_neighbors(torch.as_tensor(a), M, torch.as_tensor(N), do_real=True)
    ab = torch.as_tensor(abss).requires_grad_(True)
    tgt, fgt, _ = t_grad(ab, N, a, M, sq, fcn, NEt, post)
    assert np.array_equal(tgt.detach().numpy(), tg)
    (tgt.sum() + fgt.sum()).backward()
    assert torch.all(torch.isfinite(ab.grad))


# ---------------------------------------------------------------------------
# 5. the torch estimator is vectorised and equals the NumPy one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tfrdiff", [False, True])
def test_torch_estimator_equals_numpy_and_is_vectorised(tfrdiff):
    torch = pytest.importorskip("torch")
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankneighbors as t_neighbors,
    )
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankphasegradfrommag as t_grad,
    )

    fs, Ls = 8000, 4000
    for g, a, fc, L, info in (
        audfilters(fs, Ls),
        waveletfilters(fs, Ls, fmin=50, bins=8),
        audfilters(fs, Ls, sampling="fractional"),
    ):
        M = len(g)
        s = _magnitudes(g, a, L, _signal(fs, Ls))
        a_arr = np.asarray(a, float)
        a_arr = a_arr[:, 0] / a_arr[:, 1] if a_arr.ndim == 2 else a_arr
        N = np.array([len(v) for v in s])
        ab = np.concatenate(s)
        sq = np.sqrt(np.asarray(info["tfr"], float))
        fcn = np.asarray(fc, float) / fs * 2
        tg, fg, lg = comp_filterbankphasegradfrommag(
            ab,
            N,
            a_arr,
            M,
            sq,
            fcn,
            *comp_filterbankneighbors(a_arr, M, N, do_real=True),
            do_tfrdiff=tfrdiff,
        )
        NEt, post = t_neighbors(torch.as_tensor(a_arr), M, torch.as_tensor(N), do_real=True)
        assert post.dtype == torch.float64
        t0 = time.perf_counter()
        tgt, fgt, lgt = t_grad(
            torch.as_tensor(ab), N, a_arr, M, sq, fcn, NEt, post, do_tfrdiff=tfrdiff
        )
        elapsed = time.perf_counter() - t0
        # equal to rounding: which last bits agree depends on the processor and the library versions
        for got, want in ((tgt, tg), (fgt, fg), (lgt, lg)):
            np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-14 * np.abs(want).max())
        # the loop took 1.2-4.0 s on these banks
        assert elapsed < 0.5, elapsed


def test_torch_estimator_gradient_is_correct():
    torch = pytest.importorskip("torch")
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankneighbors as t_neighbors,
    )
    from cool_frames.torch.phase._fbphasegradfrommag import (
        comp_filterbankphasegradfrommag as t_grad,
    )

    fs, Ls = 8000, 800
    g, a, fc, L, info = audfilters(fs, Ls)
    M = len(g)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    N = np.array([len(v) for v in s])
    a_arr = np.asarray(a, float)
    sq = np.sqrt(np.asarray(info["tfr"], float))
    fcn = np.asarray(fc, float) / fs * 2
    NEt, post = t_neighbors(torch.as_tensor(a_arr), M, torch.as_tensor(N), do_real=True)
    ab = torch.as_tensor(np.concatenate(s)).requires_grad_(True)

    def f(z):
        tg, fg, _ = t_grad(z, N, a_arr, M, sq, fcn, NEt, post, do_tfrdiff=True)
        return (tg**2).sum() + (fg**2).sum()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert torch.autograd.gradcheck(f, (ab,), eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True)


# ---------------------------------------------------------------------------
# 6. the sampling rate on the signal path
# ---------------------------------------------------------------------------


def test_waveletfilters_stamps_the_sampling_rate_on_every_filter():
    for fs in (8000, 16000, 22050):
        g, *_ = waveletfilters(fs, 4000, fmin=50, bins=8)
        assert {gm.get("fs") for gm in g} == {fs}


def test_signal_path_pghi_works_on_a_wavelet_bank():
    fs, Ls = 8000, 8000
    g, a, fc, L, info = waveletfilters(fs, Ls, fmin=50, bins=12)
    x = _signal(fs, Ls)
    s = _magnitudes(g, a, L, x)
    sig, _ = filterbankconstphase(x, g, a, L, fc, rng=0)
    mag, _ = filterbankconstphase(
        s, a, fc, sqtfr=np.sqrt(np.asarray(info["tfr"], float)), fs=fs, rng=0
    )
    sc_sig, sc_mag = _sc_db(g, a, L, s, sig, Ls), _sc_db(g, a, L, s, mag, Ls)
    # measured -4 dB on 53bb8d2, where the magnitude path reached -30 dB
    assert sc_sig < -25.0 and sc_sig < sc_mag + 3.0, (sc_sig, sc_mag)


def test_signal_path_sampling_rate_explicit_first_then_the_filters():
    fs, Ls = 8000, 2000
    g, a, fc, L, _info = audfilters(fs, Ls)
    x = _signal(fs, Ls)
    ref, _ = filterbankconstphase(x, g, a, L, fc, rng=0)
    same, _ = filterbankconstphase(x, g, a, L, fc, rng=0, fs=fs)
    assert all(np.array_equal(u, v) for u, v in zip(ref, same))
    mixed = [dict(gm) for gm in g]
    mixed[0]["fs"] = 2.0
    with pytest.raises(ValueError, match="disagree"):
        filterbankconstphase(x, mixed, a, L, fc, rng=0)
    fixed, _ = filterbankconstphase(x, mixed, a, L, fc, rng=0, fs=fs)
    assert all(np.array_equal(u, v) for u, v in zip(ref, fixed))


# ---------------------------------------------------------------------------
# 7. every wavelet type has a time-frequency ratio
# ---------------------------------------------------------------------------


def _width_ratio(y, v, thr=0.2):
    v = v / v.max()
    idx = np.flatnonzero(v >= thr)
    return (y[idx[-1]] - y[idx[0]]) / y[np.argmax(v)]


def _cauchy_width_ratio(alpha):
    order = (alpha - 1) / 2
    peak = order / (2 * np.pi)
    y = np.linspace(peak * 1e-3, peak * 4, 400001)
    lv = order * np.log(y) - 2 * np.pi * y
    return _width_ratio(y, np.exp(lv - lv.max()))


@pytest.mark.parametrize(
    "wavelet,span,rtol",
    [
        (["morlet", 4], 10.0, 1e-3),
        (["morlet", 2], 10.0, 1e-3),
        (["fbsp", 4, 2], 3.0, 1e-3),
        # LTFAT measures these two on an envelope of the sinc power, not on the
        # response itself; the port follows it
        (["cplxsp", 4, 2], 3.0, 1e-2),
        (["analyticsp", 4, 2], 3.0, 1e-2),
    ],
)
def test_equivalent_cauchy_order_matches_the_bandwidth(wavelet, span, rtol):
    """The Cauchy order a non-Cauchy wavelet's tfr is computed from (LTFAT's
    wpghi_findalpha) is the one whose width at 0.2 of the peak, relative to
    the peak frequency, equals the wavelet's -- checked against a brute-force
    search on sampled responses."""
    from scipy.optimize import brentq

    from cool_frames.numpy.filters._wavelet import wavelet_generator_func

    fun, _fsupp, _peak, alpha = wavelet_generator_func(wavelet)
    y = np.linspace(0.0, span, 400001)
    target = _width_ratio(y, np.abs(np.real(fun(y))))
    brute = brentq(lambda al: _cauchy_width_ratio(al) - target, 2.5, 5000.0)
    assert alpha == pytest.approx(brute, rel=rtol)


@pytest.mark.parametrize("wavelet", [["morlet", 4], ["fbsp", 4, 2], ["cplxsp", 4, 2]])
def test_magnitude_path_pghi_works_on_non_cauchy_wavelet_banks(wavelet):
    """info['tfr'] was 0 on every channel of these banks, and 80-94 % of the
    magnitude-path phases came out NaN."""
    fs, Ls = 8000, 8000
    g, a, fc, L, info = waveletfilters(fs, Ls, fmin=50, bins=12, wavelet=wavelet)
    tfr = np.asarray(info["tfr"], float)
    assert np.all(tfr > 0)
    s = _magnitudes(g, a, L, _signal(fs, Ls))
    c, _ = filterbankconstphase(s, a, fc, sqtfr=np.sqrt(tfr), fs=fs, rng=0)
    assert all(np.all(np.isfinite(np.angle(v))) for v in c)
    assert _sc_db(g, a, L, s, c, Ls) < -15.0
