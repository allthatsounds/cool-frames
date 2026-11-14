"""Regression: with ``M`` given, ``audfilters`` and ``greenwoodfilters`` build M channels.

Found 2026-11-14 (``DEFECT_REGISTER.md`` H1). With ``M`` given, the spacing
is span / (M - 1) and the number of inner channels was
floor(span / spacing) + 1. In floating point span / spacing can land a hair
below M - 1, and floor() then dropped a channel: on a sweep of 2380 calls
per designer (fs 8 to 48 kHz, fmax below Nyquist, M = 2..120) 127
``audfilters`` and 137 ``greenwoodfilters`` banks came out one channel short,
and stopped short of fmax. The fix had sat uncommitted in an older clone of
the repository since August and never reached it.

The cases below are taken from that sweep; each built M - 1 channels before
the fix.
"""

from __future__ import annotations

import warnings

import pytest

from cool_frames.numpy.filters import audfilters, greenwoodfilters

AUD_CASES = [
    (8000, 100.0, 3000.0, 62),
    (16000, 100.0, 6000.0, 50),
    (22050, 100.0, 8268.75, 8),
    (44100, 100.0, 16537.5, 120),
    (48000, 100.0, 18000.0, 60),
    (8000, 50.0, 3600.0, 12),
    (8000, 50.0, 3600.0, 23),
    (8000, 50.0, 3600.0, 45),
]

GREENWOOD_CASES = [
    (8000, 100.0, 3000.0, 30),
    (16000, 100.0, 6000.0, 62),
    (22050, 100.0, 8268.75, 12),
    (44100, 100.0, 16537.5, 14),
    (48000, 100.0, 18000.0, 54),
    (8000, 100.0, 3000.0, 59),
    (8000, 100.0, 3000.0, 117),
    (8000, 100.0, 3000.0, 120),
]


def _inner_fc(fn, fs, fmin, fmax, M):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = fn(fs, 4096, fmin=fmin, fmax=fmax, M=M)[2]
    return fc[1:-1]  # drop the DC and Nyquist complements


@pytest.mark.parametrize("fs, fmin, fmax, M", AUD_CASES)
def test_audfilters_builds_M_channels(fs, fmin, fmax, M):
    inner = _inner_fc(audfilters, fs, fmin, fmax, M)
    assert len(inner) == M
    assert inner[-1] == pytest.approx(fmax, rel=1e-9)


@pytest.mark.parametrize("fs, fmin, fmax, M", GREENWOOD_CASES)
def test_greenwoodfilters_builds_M_channels(fs, fmin, fmax, M):
    inner = _inner_fc(greenwoodfilters, fs, fmin, fmax, M)
    assert len(inner) == M
    assert inner[-1] == pytest.approx(fmax, rel=1e-9)
