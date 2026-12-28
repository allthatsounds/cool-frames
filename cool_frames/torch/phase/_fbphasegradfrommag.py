"""
torch/phase/_fbphasegradfrommag.py
==================================
Phase gradient estimation from magnitude for **non-uniform** filterbanks (PyTorch).

Ports ``numpy/phase/_fbphasegradfrommag.py`` to fully differentiable torch operations.

For non-uniform filterbanks the channels may have different lengths and hop sizes,
so a neighbor-lookup structure (NEIGH, posInfo) is precomputed to map each
coefficient to its frequency neighbors.
"""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# pderiv – periodic discrete derivative (order 2 central differences)
# ---------------------------------------------------------------------------


def _pderiv(f: torch.Tensor, difforder: int = 2) -> torch.Tensor:
    """Periodic derivative of a 1-D tensor using central differences.

    Port of ``pderiv.m`` (1-D case only).
    The result is scaled by *L* (the length of *f*), matching MATLAB
    where ``pderiv(f, 1, difforder)`` returns ``L * (shift-based diff)``.

    Parameters
    ----------
    f : torch.Tensor, shape (L,)
    difforder : int, {2, 4}

    Returns
    -------
    df : torch.Tensor, shape (L,)
    """
    L = f.shape[0]
    if difforder == 2:
        return L * (torch.roll(f, -1, dims=0) - torch.roll(f, 1, dims=0)) / 2.0
    elif difforder == 4:
        return (
            L
            * (
                -torch.roll(f, -2, dims=0)
                + 8 * torch.roll(f, -1, dims=0)
                - 8 * torch.roll(f, 1, dims=0)
                + torch.roll(f, 2, dims=0)
            )
            / 12.0
        )
    else:
        raise ValueError(f"pderiv: difforder must be 2 or 4, got {difforder}")


# ---------------------------------------------------------------------------
# comp_filterbankneighbors – neighbour lookup for non-uniform filterbanks
# ---------------------------------------------------------------------------


def comp_filterbankneighbors(
    a: np.ndarray | torch.Tensor,
    M: int,
    N: np.ndarray | torch.Tensor,
    do_real: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the neighbour structure for a non-uniform filterbank.

    Port of ``comp_filterbankneighbors.m``.

    Parameters
    ----------
    a : (M,) int array/tensor — hop sizes per channel
    M : int — number of channels
    N : (M,) int array/tensor — number of time frames per channel
    do_real : bool — True for real (non-cyclic) filterbanks

    Returns
    -------
    NEIGH : (6, Nsum) int tensor
        Neighbour indices (0-based).  Rows:
        row 0 — left time neighbour (same channel),
        row 1 — right time neighbour (same channel, unused in MATLAB but reserved),
        rows 2–3 — below (lower channel) neighbour range [low, high],
        rows 4–5 — above (upper channel) neighbour range [low, high].
        A value of -1 means "no neighbour".

    posInfo : (2, Nsum) float tensor
        Row 0: channel index (0-based).
        Row 1: time position (sample offset = frame_index * a[m]).

    Note
    ----
    The MATLAB version uses 1-based indices.  We use **0-based** and encode
    "no neighbour" as -1 (MATLAB uses 0 after the ``NEIGH = NEIGH - 1``
    adjustment that happens in ``filterbankconstphase.m``).
    """
    # Convert to numpy for computation, then convert back to torch
    a_np = np.asarray(a, dtype=float).ravel()  # rational for a fractional bank
    N_np = np.asarray(N, dtype=int).ravel()
    assert len(a_np) == M and len(N_np) == M

    Nsum = int(np.sum(N_np))
    chanStart = np.concatenate([[0], np.cumsum(N_np)])  # length M+1

    # Initialise to -1 (no neighbour)
    NEIGH = -np.ones((6, Nsum), dtype=int)

    LIM = 0.8  # time-distance limit for vertical neighbours

    # --- Horizontal (time) neighbours within each channel ---
    for kk in range(M):
        cs = chanStart[kk]
        Nk = N_np[kk]
        if Nk >= 2:
            # left neighbour (row 0): first sample wraps? MATLAB sets to idx+1
            NEIGH[0, cs] = cs + 1
            NEIGH[0, cs + Nk - 1] = cs + Nk - 2
            for nn in range(1, Nk - 1):
                NEIGH[0, cs + nn] = cs + nn - 1  # left
                NEIGH[1, cs + nn] = cs + nn + 1  # right

    # --- Vertical (frequency) neighbours: one channel above ---
    for kk in range(M - 1):
        cs = chanStart[kk]
        cs_above = chanStart[kk + 1]
        aTemp = a_np[kk] / a_np[kk + 1]
        n_idx = np.arange(N_np[kk])
        POSlow = cs_above + np.clip(
            np.ceil((n_idx - LIM) * aTemp).astype(int), 0, N_np[kk + 1] - 1
        )
        POShigh = cs_above + np.clip(
            np.floor((n_idx + LIM) * aTemp).astype(int), 0, N_np[kk + 1] - 1
        )
        NEIGH[4, cs : cs + N_np[kk]] = POSlow
        NEIGH[5, cs : cs + N_np[kk]] = POShigh

    # Wrap-around for complex (non-real) filterbanks
    if not do_real:
        cs_last = chanStart[M - 1]
        aTemp = a_np[M - 1] / a_np[0]
        n_idx = np.arange(N_np[M - 1])
        POSlow = chanStart[0] + np.clip(np.ceil((n_idx - LIM) * aTemp).astype(int), 0, N_np[0] - 1)
        POShigh = chanStart[0] + np.clip(
            np.floor((n_idx + LIM) * aTemp).astype(int), 0, N_np[0] - 1
        )
        NEIGH[4, cs_last : cs_last + N_np[M - 1]] = POSlow
        NEIGH[5, cs_last : cs_last + N_np[M - 1]] = POShigh

    # Where low == high, clear the high entry (single neighbour only)
    mask_eq = NEIGH[5, :] == NEIGH[4, :]
    NEIGH[5, mask_eq] = -1

    # --- Vertical (frequency) neighbours: one channel below ---
    for kk in range(1, M):
        cs = chanStart[kk]
        cs_below = chanStart[kk - 1]
        aTemp = a_np[kk] / a_np[kk - 1]
        n_idx = np.arange(N_np[kk])
        POSlow = cs_below + np.clip(
            np.ceil((n_idx - LIM) * aTemp).astype(int), 0, N_np[kk - 1] - 1
        )
        POShigh = cs_below + np.clip(
            np.floor((n_idx + LIM) * aTemp).astype(int), 0, N_np[kk - 1] - 1
        )
        NEIGH[2, cs : cs + N_np[kk]] = POSlow
        NEIGH[3, cs : cs + N_np[kk]] = POShigh

    if not do_real:
        cs_first = chanStart[0]
        aTemp = a_np[0] / a_np[M - 1]
        n_idx = np.arange(N_np[0])
        POSlow = chanStart[M - 1] + np.clip(
            np.ceil((n_idx - LIM) * aTemp).astype(int), 0, N_np[M - 1] - 1
        )
        POShigh = chanStart[M - 1] + np.clip(
            np.floor((n_idx + LIM) * aTemp).astype(int), 0, N_np[M - 1] - 1
        )
        NEIGH[2, cs_first : cs_first + N_np[0]] = POSlow
        NEIGH[3, cs_first : cs_first + N_np[0]] = POShigh

    mask_eq2 = NEIGH[3, :] == NEIGH[2, :]
    NEIGH[3, mask_eq2] = -1

    # --- posInfo ---
    posInfo = np.zeros((2, Nsum))
    for kk in range(M):
        cs = chanStart[kk]
        posInfo[0, cs : cs + N_np[kk]] = kk
        posInfo[1, cs : cs + N_np[kk]] = np.arange(N_np[kk]) * a_np[kk]

    # Convert to torch
    NEIGH_t = torch.from_numpy(NEIGH).to(torch.int64)
    # float64: the positions are sample indices up to L, which float32 holds
    # exactly only up to 2**24 (about six minutes at 44.1 kHz).
    posInfo_t = torch.from_numpy(posInfo).to(torch.float64)

    return NEIGH_t, posInfo_t


# ---------------------------------------------------------------------------
# comp_filterbankphasegradfrommag – main algorithm (fully torch-based)
# ---------------------------------------------------------------------------


def comp_filterbankphasegradfrommag(
    abss: torch.Tensor,
    N: np.ndarray | torch.Tensor,
    a: np.ndarray | torch.Tensor,
    M: int,
    sqtfr: np.ndarray | torch.Tensor,
    fc: np.ndarray | torch.Tensor,
    NEIGH: torch.Tensor,
    posInfo: torch.Tensor,
    gderivweight: float = 0.5,
    do_tfrdiff: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase gradient estimation from magnitude for a non-uniform filterbank.

    Port of ``comp_filterbankphasegradfrommag.m`` (fully differentiable).

    Parameters
    ----------
    abss : torch.Tensor, shape (Nsum,)
        Magnitude vector (all channels concatenated).
    N : (M,) int array/tensor
        Number of frames per channel.
    a : (M,) hop sizes per channel (array or tensor).
    M : int
        Number of channels.
    sqtfr : (M,) sqrt of time-frequency ratios (array or tensor).
    fc : (M,) normalised centre frequencies (array or tensor).
    NEIGH : (6, Nsum) int tensor
        Neighbour indices (0-based, -1 = no neighbour).
    posInfo : (2, Nsum) float tensor
        Position info [channel; time_position].
    gderivweight : float
        Weight for tfr-difference correction (default 0.5).
    do_tfrdiff : bool
        Whether to include sqtfr-difference correction.

    Returns
    -------
    tgrad : torch.Tensor, shape (Nsum,)
        Time-direction phase gradient.
    fgrad : torch.Tensor, shape (Nsum,)
        Frequency-direction phase gradient.
    logs : torch.Tensor, shape (Nsum,)
        Log-magnitude.
    """
    abss = abss.ravel()
    dev, dt = abss.device, abss.dtype
    N_np = np.asarray(N, dtype=int).ravel()
    a_np = np.asarray(a, dtype=float).ravel()
    sqtfr_t = torch.as_tensor(sqtfr, dtype=dt, device=dev).ravel()
    fc_t = torch.as_tensor(fc, dtype=dt, device=dev).ravel()

    Nsum = int(np.sum(N_np))
    assert abss.shape[0] == Nsum
    assert NEIGH.shape == (6, Nsum)
    assert posInfo.shape == (2, Nsum)

    L = float(a_np[0] * N_np[0])  # transform length (the NumPy estimator's float)
    fac = gderivweight

    # Vectorised.  Until 0.2.0 this looped over coefficients in Python and
    # wrote each result into a tensor in place: one second of an ERB bank took
    # seconds forward and longer backward, 14.6 s per training step against
    # 0.17 s for this form (measured in the W22 paper's package, which carried
    # a vendored copy of it).  Every expression below is the loop's, applied to
    # all coefficients at once through gathers over ``NEIGH``.
    starts = np.concatenate([[0], np.cumsum(N_np)])
    chan = np.repeat(np.arange(M), N_np)
    n_in = np.arange(Nsum) - starts[chan]
    ch = torch.as_tensor(chan, device=dev)

    logs = torch.log(abss + torch.finfo(dt).tiny)

    # ----- fgrad: frequency-direction phase gradient -----
    # Per-channel periodic derivative of log-magnitude along time
    # (``_pderiv(logs[channel], 2) / Nm``).
    nxt = torch.as_tensor(starts[chan] + (n_in + 1) % N_np[chan], device=dev)
    prv = torch.as_tensor(starts[chan] + (n_in - 1) % N_np[chan], device=dev)
    Nm_e = torch.as_tensor(N_np[chan], dtype=dt, device=dev)
    fgrad = Nm_e * (logs[nxt] - logs[prv]) / 2.0 / Nm_e

    # ----- tgrad: time-direction phase gradient -----
    # Mean over the valid neighbours on each side of the one-sided difference
    # of log-magnitude, moved to the centre coefficient's time instant with
    # ``dist * fgrad``.  The above side forms ``logs[nb] - logs[w]`` and
    # subtracts the correction; the below side forms the difference the other
    # way round, so the same correction is ADDED (the sign this backend once
    # had wrong: 1.53e-02 in tgrad on interior channels).
    w_idx = torch.arange(Nsum, device=dev)
    pos = posInfo[1].to(device=dev, dtype=torch.float64)
    a_elem = torch.as_tensor(a_np[chan], dtype=torch.float64, device=dev)

    def _side(rows, sign):
        acc = torch.zeros_like(logs)
        cnt = torch.zeros(Nsum, dtype=torch.int64, device=dev)
        for jj in rows:
            nb = NEIGH[jj].to(dev)
            ok = nb >= 0
            nbs = torch.where(ok, nb, w_idx)
            dist = ((pos[nbs] - pos) / a_elem).to(dt)
            if sign > 0:
                term = logs[nbs] - logs - dist * fgrad
            else:
                term = logs - logs[nbs] + dist * fgrad
            acc = acc + torch.where(ok, term, torch.zeros_like(term))
            cnt = cnt + ok.to(torch.int64)
        return acc / cnt.clamp(min=1).to(dt), cnt > 0

    above, _ = _side((4, 5), +1)
    below, _ = _side((2, 3), -1)

    # Per-channel constants.  A side whose neighbour channel has the same
    # centre frequency carries no frequency derivative and is left out, as if
    # the neighbour were absent; dividing by its zero gap made the channel NaN
    # (waveletfilters used to append a second Nyquist channel that did this).
    gap_above = torch.zeros(M, dtype=dt, device=dev)
    gap_below = torch.zeros(M, dtype=dt, device=dev)
    if M > 1:
        gap_above[:-1] = fc_t[1:] - fc_t[:-1]
        gap_below[1:] = fc_t[1:] - fc_t[:-1]
    has_above = gap_above != 0
    has_below = gap_below != 0
    nom_above = torch.zeros(M, dtype=dt, device=dev)
    nom_below = torch.zeros(M, dtype=dt, device=dev)
    if do_tfrdiff and M > 1:
        nom_above[:-1] = fac * (sqtfr_t[1:] - sqtfr_t[:-1]) / sqtfr_t[:-1]
        nom_below[1:] = fac * (sqtfr_t[1:] - sqtfr_t[:-1]) / sqtfr_t[1:]
    one = torch.ones_like(gap_above)
    side_a = (above + nom_above[ch]) / torch.where(has_above, gap_above, one)[ch]
    side_b = (below + nom_below[ch]) / torch.where(has_below, gap_below, one)[ch]
    zero = torch.zeros_like(logs)

    # Each side estimates the same frequency derivative; interior channels
    # have both and their SUM is taken, the DC and Nyquist complements have
    # one and come out at half the interior scaling.  That is LTFAT's rule
    # and the NumPy backend's default (``edge_mode='ltfat'``), where the table
    # of measurements behind the choice lives.
    temp = torch.where(has_above[ch], side_a, zero) + torch.where(has_below[ch], side_b, zero)

    # ``fc`` is a *normalised* centre frequency in [0, 2] (2 == fs).  The
    # difference quotient estimates the *deviation* of the instantaneous
    # frequency from the channel's centre; the heap integrator consumes the
    # absolute value, so the centre frequency is added back.
    denom = (sqtfr_t**2 * (np.pi * L))[ch]
    tgrad = temp / denom + fc_t[ch]

    # ----- Scale fgrad by tfr / (2 pi) * N(m) -----
    fgrad = fgrad * (sqtfr_t**2)[ch] / (2 * np.pi) * Nm_e

    return tgrad, fgrad, logs
