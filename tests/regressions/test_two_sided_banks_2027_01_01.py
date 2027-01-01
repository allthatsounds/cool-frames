"""Two-sided banks and short banks (DEFECT_REGISTER N1 to N10)."""

import pytest

import numpy as np
from cool_frames.numpy.filterbanks import (
    filterbank,
    filterbank_is_real,
    filterbankfreqz,
    filterbankiter,
    ifilterbank,
    ifilterbankiter,
)
from cool_frames.numpy.filters import (
    gabfilters,
    greenwoodfilters,
    warpedfilters,
    waveletfilters,
)
from cool_frames.numpy.phase import filterbankphasegrad, filterbankreassign


def _erb(f):
    return 9.2645 * np.sign(f) * np.log(1 + np.abs(f) * 0.00437)


def _erb_inv(e):
    return np.sign(e) * (np.exp(np.abs(e) / 9.2645) - 1) / 0.00437


def _mag(g, a, L):
    H = np.abs(np.asarray(filterbankfreqz(g, a, L)))
    return H if H.shape[0] == L else H.T


@pytest.mark.parametrize("sampling", ["regsampling", "uniform", "fractional"])
def test_complex_wavelet_fc_belongs_to_its_channel(sampling):
    g, a, fc, L, _ = waveletfilters(16000, 4096, freqrange="complex", sampling=sampling)
    H = _mag(g, a, L)
    bins = np.round(np.asarray(fc) / 16000 * L).astype(int)
    for m in range(1, len(g)):
        near = max(H[(bins[m] + d) % L, m] for d in (-1, 0, 1))
        assert near > 0.8 * H[:, m].max(), (m, fc[m])


@pytest.mark.parametrize("sampling", ["regsampling", "uniform", "fractional"])
def test_complex_warped_channels_mirror_when_the_warp_is_defined_at_zero(sampling):
    g, a, fc, L, _ = warpedfilters(
        _erb, _erb_inv, 16000, 0, 8000, 1, 1024, freqrange="complex", sampling=sampling
    )
    H = _mag(g, a, L)
    pairs = 0
    for m in np.flatnonzero(np.asarray(fc) < 0):
        p = int(np.argmin(np.abs(np.asarray(fc) + fc[m])))
        assert np.array_equal(np.roll(H[::-1, p], 1), H[:, m])
        pairs += 1
    assert pairs == 32


def test_phase_gradient_and_reassignment_accept_empty_channels():
    with pytest.warns(UserWarning, match="narrower than one bin"):
        g, a, _fc, L, _ = waveletfilters(16000, 384)
    f = np.random.default_rng(0).standard_normal(L)
    filterbankphasegrad(f, g, a, L)
    r = filterbankreassign(f, g, a, L)
    r = r[0] if isinstance(r, tuple) else r
    e = sum(np.sum(np.abs(u) ** 2) for u in filterbank(f, g, a, L))
    assert sum(np.sum(np.abs(u)) for u in r) == pytest.approx(e)


@pytest.mark.parametrize("Ls", [256, 512, 1024, 4096])
def test_short_single_sided_banks_are_recognised(Ls):
    g, a, _fc, L, _ = greenwoodfilters(16000, Ls, sampling="uniform")
    assert filterbank_is_real(g, a, L)
    f = np.random.default_rng(0).standard_normal(L)
    x, _relres, _n = ifilterbankiter(filterbank(f, g, a, L), g, a)
    assert np.linalg.norm(x - f) < 1e-10 * np.linalg.norm(f)


def _complex_setup():
    g, a, _fc, L, _ = gabfilters(16000, 512, M=16, a=4, real=False)
    q = np.random.default_rng(0)
    return g, a, L, q.standard_normal(L) + 1j * q.standard_normal(L)


def test_iterative_inverse_keeps_a_complex_signal():
    g, a, L, f = _complex_setup()
    x, relres, _n = ifilterbankiter(filterbank(f, g, a, L), g, a)
    assert np.linalg.norm(x - f) < 1e-10 * np.linalg.norm(f) and relres < 1e-10
    y, *_ = ifilterbankiter(filterbank(f.real, g, a, L), g, a)
    assert not np.iscomplexobj(y)


def test_iterative_analysis_keeps_a_complex_signal():
    g, a, L, f = _complex_setup()
    c, *_ = filterbankiter(f, g, a, L, tol=1e-12)
    assert np.linalg.norm(ifilterbank(c, g, a, L, real=False) - f) < 1e-8 * np.linalg.norm(f)


def test_torch_iterative_solvers_keep_a_complex_signal():
    torch = pytest.importorskip("torch")
    from cool_frames.torch import filterbanks as tb

    g, a, L, f = _complex_setup()
    ft = torch.as_tensor(f)
    x, *_ = tb.ifilterbankiter(tb.filterbank(ft, g, a, L), g, a)
    assert torch.linalg.norm(x - ft) < 1e-10 * torch.linalg.norm(ft)
    for alg in ("cg", "pcg"):
        c, *_ = tb.filterbankiter(ft, g, a, L, tol=1e-12, alg=alg)
        y = tb.ifilterbank(c, g, a, Ls=L, real=False)
        assert torch.linalg.norm(y - ft) < 1e-8 * torch.linalg.norm(ft)


def _fir_bank(mixed):
    from cool_frames.numpy.filters.lowlevel import blfilter, firfilter

    fc = np.arange(9) / 8
    g = [
        blfilter("hann", 0.25, float(c)) if mixed and m % 2 else firfilter("hann", 32, float(c))
        for m, c in enumerate(fc)
    ]
    return g, np.full(9, 4), 256


@pytest.mark.parametrize("mixed", [False, True])
def test_modulated_fir_banks_are_single_sided(mixed):
    g, a, L = _fir_bank(mixed)
    assert filterbank_is_real(g, a, L)
    f = np.random.default_rng(0).standard_normal(L)
    x, *_ = ifilterbankiter(filterbank(f, g, a, L), g, a, tol=1e-10, maxit=400)
    assert np.linalg.norm(x - f) < 1e-7 * np.linalg.norm(f)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("real", [True, False])
def test_torch_fir_synthesis_equals_numpy(mixed, real):
    torch = pytest.importorskip("torch")
    from cool_frames.torch import filterbanks as tb

    g, a, L = _fir_bank(mixed)
    c = filterbank(np.random.default_rng(0).standard_normal(L), g, a, L)
    y = tb.ifilterbank([torch.as_tensor(u) for u in c], g, a, L, real=real)
    want = ifilterbank(c, g, a, L, real=real)
    assert np.linalg.norm(y.resolve_conj().numpy() - want) < 1e-12 * np.linalg.norm(want)


@pytest.mark.parametrize("sampling", ["regsampling", "uniform", "fractional"])
@pytest.mark.parametrize("Ls", [384, 4096])
def test_complex_wavelet_channels_mirror(sampling, Ls):
    g, a, fc, L, _ = waveletfilters(
        16000, Ls, fmin=300, bins=6, freqrange="complex", sampling=sampling
    )
    H = _mag(g, a, L)
    M = (len(g) - 1) // 2
    for m in range(1, M + 1):
        twin = len(g) - m
        assert fc[twin] == pytest.approx(-fc[m])
        assert np.array_equal(np.asarray(a)[m], np.asarray(a)[twin])
        np.testing.assert_allclose(np.roll(H[::-1, m], 1), H[:, twin], rtol=1e-12)


@pytest.mark.parametrize("Ls", [256, 1024, 4096])
def test_warped_channels_peak_at_their_centre(Ls):
    g, a, fc, L, _ = warpedfilters(_erb, _erb_inv, 16000, 0, 8000, 1, Ls, sampling="uniform")
    H = _mag(g, a, L)
    for m in range(len(g)):
        if H[:, m].max() > 0:
            k = int(round(fc[m] / 16000 * L))
            assert max(H[(k + d) % L, m] for d in (-1, 0, 1)) > 0.8 * H[:, m].max()
