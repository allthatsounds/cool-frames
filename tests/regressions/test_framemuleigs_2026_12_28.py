"""framemuleigs against the eigenvalues of the multiplier's full matrix.

The iterative solver (L > 200) handed complex vectors to `framemul`, which in
real mode takes the real part of its result, so the operator it saw was not
linear: with a complex symbol the leading eigenvalue came out as 1.830 instead
of 1.728.  The torch version symmetrised every multiplier.
"""

import pytest

import numpy as np
from cool_frames.filterbanks import filterbank, filterbanktight
from cool_frames.filters import audfilters
from cool_frames.operators import framemul, framemuleigs

CASES = ["real", "real, complex dtype", "complex", "unequal frames"]


def _multiplier(Ls, case):
    g, a, _fc, L, _info = audfilters(8000, Ls)
    tight = filterbanktight(g, a, L)
    r = np.random.default_rng(1)
    sigma = [1 + r.random(len(c)) for c in filterbank(np.zeros(L), tight, a, L=L)]
    if case == "complex":
        sigma = [s * np.exp(1j * r.uniform(-1, 1, len(s))) for s in sigma]
    elif case == "real, complex dtype":
        sigma = [s + 0j for s in sigma]
    return (g if case == "unequal frames" else tight), tight, a, sigma, L


def _largest(matrix, K):
    e = np.linalg.eigvals(matrix)
    return np.sort(np.abs(e))[::-1][:K]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("Ls", [96, 300])
def test_numpy(Ls, case):
    ga, gs, a, sigma, L = _multiplier(Ls, case)
    assert (L > 200) == (Ls == 300)
    want = _largest(np.stack([framemul(e, ga, gs, a, sigma, L) for e in np.eye(L)], 1), 4)
    got = framemuleigs(ga, gs, a, sigma, L, K=4)
    np.testing.assert_allclose(np.abs(got), want, rtol=1e-7)
    assert np.isrealobj(got) == case.startswith("real")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("Ls", [96, 300])
def test_torch(Ls, case):
    torch = pytest.importorskip("torch")
    from cool_frames.torch.operators import framemuleigs as t_eigs

    ga, gs, a, sigma, L = _multiplier(Ls, case)
    want = np.abs(framemuleigs(ga, gs, a, sigma, L, K=4))
    got = t_eigs(ga, gs, a, [torch.as_tensor(s) for s in sigma], L, K=4)
    np.testing.assert_allclose(got.abs().numpy(), want, rtol=1e-6)
    assert torch.is_complex(got) != case.startswith("real")
