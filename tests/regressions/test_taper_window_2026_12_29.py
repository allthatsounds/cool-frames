"""
Regression tests for the tapering window (found 2026-12-29).

``firwin_taper``, the window of ``blfilter({'hann', 'taper', ratio}, ...)``,
read ``n / M`` in [0, 1) as the distance from the peak.  Only one flank faded
and the other was cut off, the slope was half as steep as it should be, and the
window's name was not read.  It now is LTFAT's ``firwin(name, M, 'taper', t)``.
"""

from __future__ import annotations

import pytest

import numpy as np
from cool_frames.numpy.filters._filters import comp_transferfunction
from cool_frames.numpy.filters._firwin import firwin, firwin_taper
from cool_frames.numpy.filters.lowlevel import blfilter


@pytest.mark.parametrize("name", ["hann", "sine", "blackman", "tria"])
@pytest.mark.parametrize("ratio", [0.1, 0.25, 0.4, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("M", [16, 17, 64, 101])
def test_both_flanks_are_alike(name, ratio, M):
    g = firwin_taper(name, "taper", ratio, M)
    assert g.shape == (M,)
    np.testing.assert_allclose(g[1:], g[:0:-1], atol=1e-14)
    assert np.all(np.diff(g[: M // 2 + 1]) <= 1e-14)


def test_the_flanks_are_the_named_windows():
    # 64 samples, half of them flanks: 16 ones, 32 samples of Hann, 16 ones
    g = firwin_taper("hann", "taper", 0.5, 64)
    n = np.arange(32)
    np.testing.assert_allclose(g[16:48], 0.5 + 0.5 * np.cos(2 * np.pi * n / 32), atol=1e-14)
    assert np.all(g[:17] == 1.0) and np.all(g[48:] == 1.0)
    assert g[32] == pytest.approx(0.0, abs=1e-15)
    assert not np.allclose(g, firwin_taper("sine", "taper", 0.5, 64), atol=1e-3)


def test_an_odd_flat_section_puts_the_peak_between_two_samples():
    # 17 samples, 4 of them flanks at (n + 1/2) / 4 from the peak
    g = firwin_taper("tria", "taper", 0.25, 17)
    np.testing.assert_allclose(g[7:11], [0.75, 0.25, 0.25, 0.75], atol=1e-14)


@pytest.mark.parametrize("M", [16, 33])
def test_the_ends_of_the_ratio(M):
    np.testing.assert_allclose(firwin_taper("hann", "taper", 1.0, M), firwin("hann", M))
    np.testing.assert_array_equal(firwin_taper("hann", "taper", 0.0, M), np.ones(M))
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="ratio"):
            firwin_taper("hann", "taper", bad, M)


@pytest.mark.parametrize("ratio", [0.25, 0.5, 0.8])
def test_blfilter_with_a_taper_is_symmetric_about_its_centre(ratio):
    L, fs, fc, width = 4096, 16000.0, 2000.0, 1000.0
    H = np.abs(comp_transferfunction(blfilter(["hann", "taper", ratio], width, fc, fs=fs), L))
    centre = round(L * fc / fs)
    k = np.arange(1, round(L * width / fs / 2) + 5)
    peak = H.max()
    np.testing.assert_allclose(H[centre + k], H[centre - k], atol=1e-12 * peak)
    flat = int((1 - ratio) * L * width / fs / 2) - 1
    np.testing.assert_allclose(H[centre - flat : centre + flat + 1], peak)
    edge = round(L * width / fs / 2)
    assert H[centre + edge - 1] < 0.02 * peak
