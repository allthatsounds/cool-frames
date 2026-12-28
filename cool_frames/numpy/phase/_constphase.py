"""
numpy/layer3/_constphase.py
===========================
Phase reconstruction via heap-based PGHI (Weighted Phase Gradient Heap
Integration) for non-uniform filterbanks.

The traversal order follows a max-heap on coefficient magnitudes: the
highest-magnitude coefficient is the seed, and propagation ripples outward
through immediate time and frequency neighbours until every coefficient
is visited.  This matches the MATLAB ``comp_filterbankheapint`` /
``trapezheap_fb`` integration rules (trapezoidal rule in time and frequency).

MATLAB original: layer3/phase_processing/comp_filterbankconstphase.m
"""

from __future__ import annotations

import heapq
import math
import warnings

import numpy as np

from ..filterbanks._core import filterbank
from ..filterbanks._utils import normalise_a
from ..filters._design import filterbanklength
from ._phasegrad import filterbankphasegrad

# ---------------------------------------------------------------------------
# comp_filterbankneighbors – build the neighbour graph
# ---------------------------------------------------------------------------


def build_neighbor_map(N: list[int], a_int: list[int]) -> list[dict]:
    """Pre-compute time and frequency neighbour addresses for each subband.

    For subband m with N[m] samples and hop size a[m]:
      - time neighbours:   (m,  n±1)  → same subband, adjacent frame
      - freq neighbours:   (m±1, n')  → adjacent subband, nearest-time index

    Parameters
    ----------
    N : list of M ints
        Number of samples in each subband.
    a_int : list of M ints
        Integer hop sizes for each subband.

    Returns
    -------
    neighbors : list of M dicts, each containing:
        ``'time_prev'``, ``'time_next'`` : (N_m,) index arrays (same subband)
        ``'freq_prev'`` : tuple (m-1, indices) or None
        ``'freq_next'`` : tuple (m+1, indices) or None

    Examples
    --------
    >>> from cool_frames.numpy.phase._constphase import build_neighbor_map
    >>> N = [10, 12, 11]
    >>> a_int = [32, 32, 32]
    >>> nbrs = build_neighbor_map(N, a_int)
    >>> len(nbrs) == 3
    True
    """
    M = len(N)
    nbrs = []
    for m in range(M):
        Nm = N[m]
        am = a_int[m]

        t_prev = (np.arange(Nm) - 1) % Nm
        t_next = (np.arange(Nm) + 1) % Nm

        # Frequency-lower neighbour (m-1 → m)
        fp_m = None
        if m > 0:
            Nm_prev = N[m - 1]
            am_prev = a_int[m - 1]
            # Map time index in subband m → nearest time index in subband m-1
            fp_m = (np.arange(Nm) * am / am_prev).astype(int) % Nm_prev

        fn_m = None
        if m < M - 1:
            Nm_next = N[m + 1]
            am_next = a_int[m + 1]
            fn_m = (np.arange(Nm) * am / am_next).astype(int) % Nm_next

        nbrs.append(
            {
                "time_prev": t_prev,
                "time_next": t_next,
                "freq_prev": (m - 1, fp_m) if fp_m is not None else None,
                "freq_next": (m + 1, fn_m) if fn_m is not None else None,
            }
        )
    return nbrs


# ---------------------------------------------------------------------------
# fixed-order phase integration
# ---------------------------------------------------------------------------


def heap_pghi(
    abss: np.ndarray,
    tgrad: np.ndarray,
    fgrad: np.ndarray,
    N: list[int],
    a_int: list[int],
    fc_norm: np.ndarray,
    tol: float = 1e-6,
    phasetype: int = 0,
    known: np.ndarray | None = None,
    known_phase: np.ndarray | None = None,
) -> np.ndarray:
    """Heap-based phase gradient integration (WPGHI) for filterbanks.

    Reconstructs phase using weighted phase gradient heap integration [constphase-balazs]_
    and non-iterative STFT phase reconstruction [constphase-prusa]_.

    Implements the MATLAB ``comp_filterbankheapint`` / ``trapezheap_fb``
    integration rules: trapezoidal rule in both time and frequency, with
    a max-heap on coefficient magnitudes driving the traversal order.

    The highest-magnitude coefficient is the seed (phase = 0).  Its
    immediate neighbours are pushed onto the heap with their integrated
    phases.  The heap always pops the highest-magnitude unvisited
    coefficient next, ensuring that phase propagates outward through
    reliable (high-energy) paths first, and among the proposals for one
    coefficient it takes the one integrated from the loudest neighbour
    (see the comment on the heap key below).

    Coefficients at or below ``tol`` times the peak magnitude are never
    integrated and never integrated *through*: their phase is left at 0 for
    the caller to fill in.  When the heap runs dry, the loudest coefficient
    not yet reached is the seed of the next island, with phase 0 -- LTFAT's
    ``comp_filterbankheapint`` rule.  (Until 0.1.1 ``tol`` was accepted and
    ignored here: the heap integrated through the noise floor, so an island
    separated from the seed by quiet coefficients was entered at its quietest
    edge along a path through noise instead of being seeded at its peak.)

    ``known`` / ``known_phase`` continue an earlier pass, as LTFAT's
    ``comp_filterbankmaskedheapint`` does: the coefficients in ``known`` keep
    their phase and every one of them that borders an unknown coefficient
    proposes a phase for it.

    Parameters
    ----------
    abss    : (Nsum,) magnitude array (concatenated over channels)
    tgrad   : (Nsum,) normalised instantaneous frequency (from filterbankphasegrad)
    fgrad   : (Nsum,) group delay (from filterbankphasegrad)
    N       : list of M subband lengths
    a_int   : list of M integer hop sizes
    fc_norm : (M,) normalised centre frequencies in [0, 2]
              (fc_Hz / fs * 2, so 0 = DC, 1.0 = Nyquist)
    tol     : relative magnitude threshold; coefficients at or below
              ``tol * max(abss)`` are not integrated
    phasetype : 0 = freq-invariant, 1 = time-invariant
    known   : (Nsum,) bool, optional.  Coefficients whose phase is given.
    known_phase : (Nsum,) float, optional.  Their phase (read where ``known``).

    Returns
    -------
    phase : (Nsum,) phase array
        Reconstructed phase values.

    Examples
    --------
    >>> import numpy as np
    >>> from cool_frames.numpy.phase._constphase import heap_pghi
    >>> abss = np.array([1.0, 0.8, 0.6, 0.5])
    >>> tgrad = np.zeros(4)
    >>> fgrad = np.zeros(4)
    >>> N = [4]
    >>> a_int = [32]
    >>> fc_norm = np.array([0.0])
    >>> phase = heap_pghi(abss, tgrad, fgrad, N, a_int, fc_norm)
    >>> phase.shape
    (4,)

    References
    ----------
    .. [constphase-balazs] P. Balazs, M. Dörfler, N. Holighaus, F. Jaillet, G. Velasco, "Theory, implementation
           and applications of nonstationary Gabor frames," J. Comput. Appl. Math., vol. 236,
           no. 6, pp. 1481–1496, 2011.
    .. [constphase-prusa] Z. Průša, P. Balazs, P. L. Søndergaard, "A non-iterative method for STFT phase
           (re)construction," IEEE/ACM Trans. Audio, Speech, Lang. Process., vol. 25, no. 5,
           pp. 1091–1101, 2017. doi:10.1109/TASLP.2017.2678166
    """
    M = len(N)
    abss = np.asarray(abss, dtype=float)
    Nsum = int(sum(N))
    phase = np.zeros(Nsum)
    if Nsum == 0:
        return phase

    # Channel offset table
    offsets = np.zeros(M + 1, dtype=int)
    for m in range(M):
        offsets[m + 1] = offsets[m] + N[m]
    chan_of = np.repeat(np.arange(M), N)

    # Below-threshold coefficients are closed from the start: never pushed,
    # never popped, never a step of anyone's path.
    absthr = float(np.max(abss)) * tol
    blocked = abss <= absthr
    visited = np.zeros(Nsum, dtype=bool)
    if known is not None:
        known = np.asarray(known, dtype=bool).ravel()
        if known_phase is None:
            raise ValueError("heap_pghi: known_phase is required with known")
        phase[known] = np.asarray(known_phase, dtype=float).ravel()[known]
        visited |= known

    order = 0  # push counter, the heap's last tie-break

    # --- Convert gradients to radians ---
    tgradw = np.asarray(tgrad, dtype=float) * math.pi
    fgradw = -np.asarray(fgrad, dtype=float) * math.pi

    # --- Helper: push all open neighbours of coefficient fi onto the heap ---
    #
    # A coefficient is usually proposed by several neighbours, each carrying a
    # phase integrated along its own path, and the first proposal popped wins.
    # The heap key therefore decides which path a coefficient's phase comes
    # from.  It has three parts:
    #
    #   1. minus the *target's* magnitude -- LTFAT's rule: the loudest
    #      coefficient is integrated first, so phase spreads through reliable
    #      regions before it reaches the noise floor;
    #   2. minus the *source's* magnitude -- among the proposals for one
    #      target, the one integrated from the loudest neighbour wins.  That is
    #      the whole argument of PGHI: a step of the trapezoidal rule is only
    #      as good as the gradient estimate at its ends, and that estimate is
    #      only reliable where the magnitude is.  Ties used to fall through to
    #      the proposed phase value, so the numerically smallest phase won --
    #      an artefact of tuple comparison, not a criterion, and worth 0.3-0.4
    #      dB of spectral convergence on the W52 benchmark's STFT task;
    #   3. a push counter, so that equal keys keep insertion order and the
    #      result never depends on how floats happen to compare.
    heap: list = []

    def _push_neighbours(fi: int) -> None:
        nonlocal order
        m = int(chan_of[fi])
        n = fi - int(offsets[m])
        src_phase = phase[fi]
        src_mag = -abss[fi]

        def _push(fi_t: int, p: float) -> None:
            nonlocal order
            heapq.heappush(heap, (-abss[fi_t], src_mag, order, fi_t, p))
            order += 1

        # -- Time neighbours (same channel; no circular wrap) --
        if n + 1 < N[m]:
            fi_next = fi + 1
            if not visited[fi_next] and not blocked[fi_next]:
                _push(fi_next, src_phase + a_int[m] * (tgradw[fi] + tgradw[fi_next]) / 2)
        if n > 0:
            fi_prev = fi - 1
            if not visited[fi_prev] and not blocked[fi_prev]:
                _push(fi_prev, src_phase - a_int[m] * (tgradw[fi] + tgradw[fi_prev]) / 2)

        # -- Frequency neighbours (across channels) --
        t_w = n * a_int[m]

        if m + 1 < M:
            n_fn = int(round(n * a_int[m] / a_int[m + 1])) % N[m + 1]
            fi_fn = int(offsets[m + 1]) + n_fn
            if not visited[fi_fn] and not blocked[fi_fn]:
                dt = n_fn * a_int[m + 1] - t_w
                df = fc_norm[m + 1] - fc_norm[m]
                if df < 0:
                    df += 2.0
                _push(
                    fi_fn,
                    src_phase
                    + dt * (tgradw[fi] + tgradw[fi_fn]) / 2
                    + df * (fgradw[fi] + fgradw[fi_fn]) / 2,
                )

        if m > 0:
            n_fp = int(round(n * a_int[m] / a_int[m - 1])) % N[m - 1]
            fi_fp = int(offsets[m - 1]) + n_fp
            if not visited[fi_fp] and not blocked[fi_fp]:
                dt = n_fp * a_int[m - 1] - t_w
                df = fc_norm[m - 1] - fc_norm[m]
                if df > 0:
                    df -= 2.0
                _push(
                    fi_fp,
                    src_phase
                    + dt * (tgradw[fi] + tgradw[fi_fp]) / 2
                    + df * (fgradw[fi] + fgradw[fi_fp]) / 2,
                )

    # A continued pass starts from the border of what is known.
    if known is not None:
        for fi in np.flatnonzero(known):
            _push_neighbours(int(fi))

    # Seeds in descending magnitude; ties go to the lower index, as
    # ``np.argmax`` and LTFAT's ``findmaxinarraywrtmask`` do.
    seeds = np.argsort(-abss, kind="stable")
    ptr = 0
    while True:
        # --- Main loop: pop the loudest open coefficient, propagate ---
        while heap:
            _neg_mag, _neg_src_mag, _order, fi, p = heapq.heappop(heap)
            if visited[fi]:
                continue
            phase[fi] = p
            visited[fi] = True
            _push_neighbours(fi)
        # --- Next island: the loudest coefficient not reached, phase 0 ---
        while ptr < Nsum and (visited[seeds[ptr]] or blocked[seeds[ptr]]):
            ptr += 1
        if ptr >= Nsum:
            break
        seed = int(seeds[ptr])
        phase[seed] = 0.0
        visited[seed] = True
        _push_neighbours(seed)

    return phase


# Keep the old name as an alias for backward compatibility
fixed_order_pghi = heap_pghi


def _real_hops(a, M: int) -> np.ndarray:
    """Hop sizes as numbers of samples, from (M,) or (M, 2) numerator/denominator."""
    arr = np.atleast_1d(np.asarray(a, dtype=float))
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            return arr[:, 0] / arr[:, 1]
        return arr[:, 0]
    if arr.size == 1 and M > 1:
        return np.full(M, float(arr[0]))
    return arr.ravel()


def _channel_scaling(scaling, a_real: np.ndarray, M: int) -> np.ndarray:
    """LTFAT's ``naturalscaling`` / ``peakscaling`` / ``custscaling``."""
    if isinstance(scaling, str):
        if scaling == "natural":
            return 1.0 / np.sqrt(np.asarray(a_real, dtype=float))
        if scaling == "peak":
            return np.ones(M)
        raise ValueError(
            f"filterbankconstphase: scaling must be 'natural', 'peak' or an array "
            f"of {M} weights, got {scaling!r}."
        )
    scal = np.asarray(scaling, dtype=float).ravel()
    if scal.size != M or not np.all(np.isfinite(scal)) or np.any(scal <= 0):
        raise ValueError(
            f"filterbankconstphase: a custom scaling needs {M} positive finite "
            f"weights, got {scal.size}."
        )
    return scal


def _do_tfrdiff(phasemagrel: str) -> bool:
    if phasemagrel == "gabor":
        return True
    if phasemagrel == "wavelet":
        return False
    raise ValueError(
        f"filterbankconstphase: phasemagrel must be 'gabor' or 'wavelet', got {phasemagrel!r}."
    )


# ---------------------------------------------------------------------------
# filterbankconstphase – public API
# ---------------------------------------------------------------------------


def filterbankconstphase(
    f,
    g,
    a=None,
    L: int | None = None,
    fc: np.ndarray | None = None,
    tol: float = 1e-6,
    tgrad: list[np.ndarray] | None = None,
    fgrad: list[np.ndarray] | None = None,
    sqtfr: np.ndarray | None = None,
    fs: float | None = None,
    rng: np.random.Generator | int | None = None,
    *,
    scaling: str | np.ndarray = "natural",
    phasemagrel: str = "gabor",
    gderivweight: float = 0.5,
) -> tuple:
    """Reconstruct phase for a filterbank using fixed-order PGHI.

    Phase reconstruction via heap-based phase gradient integration [constphase-balazs]_
    and non-iterative methods [constphase-prusa]_.

    Handles both uniform and non-uniform filter banks through the same
    flattened heap integrator (a uniform bank is simply all-equal hops; the
    former ``comp_ufilterbankconstphase`` 2-D specialisation is subsumed here).

    Two calling conventions:
    1. Signal path: filterbankconstphase(signal, filters, hops, L, fc)
    2. Magnitude path: filterbankconstphase(magnitudes_list, a_hops, fc_frequencies)

    Parameters
    ----------
    f     : signal (Ls,) or list of magnitude arrays
            Signal for computing c, tgrad, fgrad if not provided.
            OR pre-computed list of magnitude arrays.
    g     : list of M filter dicts (signal path) or hop sizes (magnitude path)
    a     : array-like or None
            Hop sizes (signal path) or centre frequencies (magnitude path).
    L     : DFT length (signal path only)
    fc    : (M,) centre frequencies in Hz (optional when f is signal).
    tol   : relative magnitude threshold, or a descending sequence of them.
            Coefficients at or below ``tol * max`` are not integrated and get
            a random phase.  With a sequence, the first pass integrates what
            lies above ``tol[0]``, each further pass continues from the phase
            already found down to the next threshold (LTFAT's multi-pass,
            whose default is ``[1e-1, 1e-10]``).  The default here is a single
            ``1e-6``: on 50 signal-bank pairs (ten signals; audfilters at 1
            and 0.5 ERB, cqtfilters, greenwoodfilters, waveletfilters) LTFAT's
            two passes lost spectral convergence against one on 20, by up to
            7.3 dB, and gained on 9, by up to 2.9 dB (``tests/regressions/
            test_ltfat_constphase_options.py`` records the measurement).
    tgrad : precomputed instantaneous frequencies (optional).  Same convention
            as ``filterbankphasegrad``: absolute normalised instantaneous
            frequency in [0, 2] with 2 == fs, *not* a deviation from ``fc``.
    fgrad : precomputed group delays (optional)
    sqtfr : (M,) sqrt of the per-channel time-frequency ratios.  Required on
            the magnitude path for the phase gradients to be estimated from
            the magnitudes; without it the gradients fall back to zero and
            PGHI degenerates to zero-phase reconstruction.

            **The convention is designer-specific**, and getting it wrong
            costs accuracy rather than raising.

            *What MATLAB LTFAT does.*  Its designers return ``info.tfr``, a
            function handle, and ``filterbankconstphase`` uses
            ``sqrt(info.tfr(L))``.  Recovered from an LTFAT export to 2e-16
            (``tests/crosslang/report_sqtfr.py``), it is strongly
            channel-dependent -- for ``audfilters`` at fs = 8 kHz, Ls = 4096 it
            spans 0.0298 to 719 across 29 channels.  cool-frames' designers do
            not currently expose an equivalent, which is the porting gap behind
            everything below.

            *Use LTFAT's convention.*  Round-trip spectral convergence (dB,
            lower better) on cool-frames' own banks, fs = 8 kHz, Ls = 4096,
            over three probes -- ``k`` scales gamma globally:

            ====================  =======  =======  =======  ======  ======
            audfilters             LTFAT    2xLTFAT  4xLTFAT  ones    signal
            ====================  =======  =======  =======  ======  ======
            sweep + tones           -9.8    -13.0    -15.7   -16.2   -27.3
            white noise             -9.9     -9.7     -8.5    -7.5   -11.2
            AM-FM                  -15.4    -15.2    -10.9   -12.6   -18.9
            ====================  =======  =======  =======  ======  ======

            ====================  =======  =======  =======  ======  ======
            cqtfilters             LTFAT    2xLTFAT  4xLTFAT  ones    signal
            ====================  =======  =======  =======  ======  ======
            sweep + tones           -5.8    -17.7    -13.6    -3.3   -25.0
            white noise            -11.3    -11.6    -10.5    -9.8   -11.4
            AM-FM                  -16.0    -10.5     -9.3    -8.4   -14.4
            ====================  =======  =======  =======  ======  ======

            ``sqrt(info.tfr(L))`` at ``k = 1`` is best or near-best on two of
            three probes for both designers, and it is what the reference
            implementation does.  Single-probe optima disagree wildly --
            ``ones`` looks 6 dB better than LTFAT on the audfilters sweep and
            2 dB *worse* on noise; ``2x`` looks 12 dB better on the cqtfilters
            sweep and 6 dB worse on AM-FM -- so tune this against your own
            material rather than trusting any one row.

            *The rule behind it.*  LTFAT publishes ``info.tfr`` as an opaque
            function handle and never states how it is built.  Recovered from
            ``tests/reference_data/sqtfr_*.mat``, it is

                tfr[m] = 1 / (2 * winbw**2) * L / W[m]**2
                W[m]   = fsupp[m] * L / fs

            with ``W_m`` the channel's *designed* bandwidth in DFT bins and
            ``winbw`` the prototype window's equivalent-bandwidth factor
            (``3/8`` for the Hann every painless designer here uses, so the
            leading constant is ``32/9``).  The product ``tfr_m * W_m^2 / L``
            is constant to **4.2e-16** over all 29 audfilters channels (tfr
            spanning 0.0298 to 719) and all 78 cqtfilters channels, which
            fixes the form; the formula then reproduces LTFAT's own numbers to
            a *uniform* 4.5e-5 and 2.1e-5 respectively -- median equal to max,
            so one scale factor, not a per-channel error, and that residual is
            the small ``fsupp`` convention difference between the packages.

            Every designer here now publishes it as ``info["tfr"]``, so::

                g, a, fc, L, info = audfilters(fs, Ls)
                c, mask = filterbankconstphase(
                    s, a, fc, sqtfr=np.sqrt(info["tfr"]), fs=fs)

            ``info["tfr_source"]`` says how far each one is validated.
            ``warpedfilters`` is the interesting case: LTFAT returns no info
            struct at all for it -- no ``fc``, no ``tfr`` -- so there is no
            reference value and no cross-language check is possible.  But it
            designs its bandwidths by the same warped rule and windows them
            with the same Hann, so the formula applies unchanged and the value
            is *derived* rather than copied.  ``greenwoodfilters`` is the same
            situation without the drama (LTFAT has no such designer).

            ``waveletfilters`` does not use this rule: its channels are
            dilations of a mother wavelet, and the designer populates
            ``info['tfr']`` from that geometry instead -- for Cauchy wavelets
            ``(alpha - 1) / (pi * fc**2 * L)``.  ``gabfilters`` likewise has
            its own, ``gamma = Cg * gl**2`` in the window length
            (``Cg_hann = 0.25645``, tabulated in ``_findgamma.py``).

            Do *not* use ``compute_tfr_from_filters``: it returns L/gamma, the
            support length, a different quantity.  Note also that measuring
            the realised response with ``comp_tfrfromwin`` and taking
            ``L/gamma`` is *not* the rule above -- it gives a Hann constant of
            3.5288 rather than 3.5556 and disagrees with LTFAT by about 1 %,
            varying channel to channel.  LTFAT uses the design bandwidth, not
            the realised one.

            The remaining gap to the signal path is not a gamma problem, and
            it is not this package's.  The derivative-filter path needs no
            gamma at all and would otherwise settle the question, but it does
            not reproduce the magnitude path on these banks under *any* gamma,
            on interior channels either -- so no choice of ``sqtfr`` closes
            it.

            *That gap is inherited from LTFAT, measured rather than assumed.*
            ``tests/compare_paths_ltfat.m`` runs LTFAT's own
            ``filterbankphasegrad`` against LTFAT's own
            ``comp_filterbankphasegradfrommag`` at its own
            ``sqrt(info.tfr(L))``, entirely inside MATLAB with no Python
            anywhere.  On cqtfilters, over the cells above -40 dB, the two
            LTFAT paths agree only to a correlation of 0.85 (tgrad) and 0.95
            (fgrad), with a *median relative difference of 0.54 and 0.67* on
            interior channels.  Per-channel least-squares slopes scatter
            around 1 with roughly 50 % spread, so this is not a units or
            convention mismatch -- the two estimators genuinely disagree.

            And the port is faithful on both sides of that comparison.  The
            magnitude path was already shown identical (median ratio
            1.00000000 under ``edge_mode='ltfat'``).  The signal path
            reproduces LTFAT's to a correlation of **0.999846** in tgrad and
            0.9755 in fgrad, once the documented ``fc`` convention is applied
            -- this package returns the absolute instantaneous frequency,
            LTFAT the deviation from the channel centre, so the comparison is
            ``tgrad - fc``.  Without that subtraction the correlation reads
            0.124, which is the shape of a convention error rather than a
            defect and is worth recognising before chasing it.

            *Which path is right?*  Neither of the above answers that -- the
            two were only ever compared against each other.  Against a signal
            whose instantaneous frequency is known analytically, the
            derivative-filter path is exact and the magnitude estimator is
            not.  Median recovered IF on isolated tones, fs = 8 kHz,
            Ls = 4096, over the cells within 10 dB of the peak:

            ==============  =========  ==================  ==================
            probe           true       signal path         magnitude path
            ==============  =========  ==================  ==================
            audfilters
            tone 440 Hz        440 Hz    440.0 Hz (0.0 %)    446.7 Hz (1.5 %)
            tone 1000 Hz      1000 Hz   1000.0 Hz (0.0 %)    892.8 Hz (10.7 %)
            tone 2500 Hz      2500 Hz   2500.0 Hz (0.0 %)   2530.7 Hz (1.2 %)
            cqtfilters
            tone 440 Hz        440 Hz    440.0 Hz (0.0 %)    438.1 Hz (0.4 %)
            tone 1000 Hz      1000 Hz   1000.0 Hz (0.0 %)    976.3 Hz (2.4 %)
            tone 2500 Hz      2500 Hz   2500.0 Hz (0.0 %)   2396.0 Hz (4.2 %)
            ==============  =========  ==================  ==================

            So the signal path is ground truth and the deviation is the
            magnitude estimator's.  Note the scale: 0.4-10.7 % on an isolated
            sinusoid against a median relative difference of 0.54 on the
            broadband probe, which is what you would expect from an estimator
            that assumes one dominant component per cell.

            What this does and does not license.  It licenses "the gap is a
            property of the PGHI magnitude-gradient estimator as specified by
            LTFAT, not of this port" -- the estimator is reproduced bit for
            bit and the reference exhibits the same gap.  It does **not**
            license "magnitude-only gradient estimation cannot do better":
            exactly one algorithm has been tested, and two faithful
            implementations of one algorithm agreeing is evidence about the
            port, not about the method class.  A different magnitude-only
            estimator may well close some of this.

    fs    : sampling rate in Hz.  On the signal path it is read from the
            filters when not given (they must agree).  On the magnitude path, supplying it is what makes ``fc``
            unambiguous: without it, an ``fc`` that looks like Hz is normalised
            by assuming the top channel sits at Nyquist, which is exact for
            every single-sided designer here but wrong by about a factor of two
            for a two-sided bank.  That inference warns.
    rng   : seed or ``numpy.random.Generator`` for the random phase assigned to
            below-threshold coefficients.  Pass one for reproducible output;
            the default draws from a fresh local generator, which varies
            between calls but — unlike the global ``np.random`` this used to
            use — leaves the caller's random stream alone.
    scaling : ``'natural'`` (default), ``'peak'`` or an (M,) array.  Relative
            weight of the channels' magnitudes in the magnitude-only gradient
            estimate, which differences log-magnitudes across channels.
            ``'natural'`` multiplies channel m by ``1/sqrt(a_m)``, which for
            energy-normalised filters (every cool-frames designer's default)
            gives every channel the same peak response; ``'peak'`` assumes the
            filters were already normalised to equal peaks and leaves the
            magnitudes as they are.  LTFAT's ``'naturalscaling'`` /
            ``'peakscaling'`` / ``'custscaling'``, same default.  LTFAT also
            orders its heap by the scaled magnitudes; here the heap and
            ``tol`` use the magnitudes as given, which measured better (see
            the comment at the integration).  The output magnitudes are
            always the ones given.  Validated on the signal path, where it
            has no other effect.
    phasemagrel : ``'gabor'`` (default) or ``'wavelet'``.  The phase-magnitude
            relation of the magnitude-only estimate: ``'gabor'`` includes the
            term in the derivative of ``sqrt(tfr)`` across channels,
            ``'wavelet'`` leaves it out.  LTFAT's flags, same default.
    gderivweight : weight of that term (LTFAT's ``gderivweight``, 1/2).

    .. versionchanged:: 0.1.1
       ``scaling``, ``phasemagrel`` and ``gderivweight`` are new, with LTFAT's
       defaults.  The magnitude path used to hard-code the equivalent of
       ``scaling='peak', phasemagrel='wavelet'``; LTFAT's defaults measured
       better on 28 of the 50 signal-bank pairs above and worse on 9, by at
       most 0.28 dB; on waveletfilters by 2.0 dB on average and up to 4.1 dB.
       Pass ``scaling='peak', phasemagrel='wavelet'`` for the old behaviour.  Hops are now used as the rational numbers they are:
       fractional banks (``sampling='fractional'``) had every hop truncated
       to its numerator, e.g. 16000 for a hop of 16000/55.

    Returns
    -------
    c_new    : list of M complex arrays with reconstructed phase
    usedmask : list of M boolean arrays, True where the phase was integrated
               rather than drawn at random because the coefficient sat below
               ``tol`` of the peak magnitude

    .. versionchanged:: 0.1.1
       Returns a 2-tuple.  It previously returned the coefficient list alone,
       while the torch backend already returned ``(c, usedmask)`` and this
       function's own annotation already said ``-> tuple`` (silenced with a
       ``# type: ignore``).  Unpack it::

           c, usedmask = filterbankconstphase(...)

    Examples
    --------
    >>> import numpy as np
    >>> from cool_frames.numpy.filters import audfilters
    >>> from cool_frames.numpy.phase import filterbankconstphase
    >>> x = np.random.randn(8000)
    >>> g, a, fc, L, _info = audfilters(8000, len(x))
    >>> c_recon, usedmask = filterbankconstphase(x, g, a, L, fc)
    >>> len(c_recon) == len(g)
    True
    >>> usedmask[0].dtype
    dtype('bool')

    References
    ----------
    .. [constphase-balazs] P. Balazs, M. Dörfler, N. Holighaus, F. Jaillet, G. Velasco, "Theory, implementation
           and applications of nonstationary Gabor frames," J. Comput. Appl. Math., vol. 236,
           no. 6, pp. 1481–1496, 2011.
    .. [constphase-prusa] Z. Průša, P. Balazs, P. L. Søndergaard, "A non-iterative method for STFT phase
           (re)construction," IEEE/ACM Trans. Audio, Speech, Lang. Process., vol. 25, no. 5,
           pp. 1091–1101, 2017. doi:10.1109/TASLP.2017.2678166
    """
    # Detect if f is a list (pre-computed magnitudes) vs signal array
    f_is_list = isinstance(f, (list, tuple))

    # Detect if g is a list of dicts (signal path) or numeric (magnitude path)
    g_is_filter_list = isinstance(g, (list, tuple)) and len(g) > 0 and isinstance(g[0], dict)

    if f_is_list and not g_is_filter_list:
        # Magnitude path: f is magnitudes list, g is hop sizes, a is frequencies
        abss_list = [np.asarray(fi) for fi in f]
        a_int_param = np.atleast_1d(g)
        fc_param = a  # In this calling convention, 3rd arg is fc
        M = len(abss_list)
        N = [len(np.asarray(ci).ravel()) for ci in abss_list]

        # Hops as numbers of samples.  A fractional bank passes (M, 2) rows of
        # numerator and denominator; taking the numerator alone made every
        # position and every time step in the estimator and the heap wrong by
        # the denominator (a hop of 16000/55 became 16000).
        a_int = [float(v) for v in _real_hops(a_int_param, M)]

        # Build fc_norm from fc_param (needed before gradient computation).
        #
        # The integrator and the gradient estimator both want centre
        # frequencies normalised to [0, 2] with 2 == fs.  When ``fs`` is given
        # that is a plain division and there is nothing to guess.
        #
        # When it is not, the sampling rate is genuinely underdetermined: `fc`
        # alone cannot distinguish a single-sided bank spanning [0, fs/2] from
        # a two-sided one spanning [0, fs).  The old code resolved this by
        # assuming the top channel sits at Nyquist, silently.  That assumption
        # turns out to be *exact* for every single-sided designer the package
        # ships — `audfilters`, `cqtfilters` (which appends a Nyquist channel
        # whatever `fmax` is set to) and `gabfilters(real=True)` all put their
        # last channel at fs/2 — and wrong by a factor of about two for a
        # two-sided bank, whose channels run past Nyquist.
        #
        # So the inference is kept, because it is right for the overwhelming
        # majority of callers and removing it would break them for no gain.
        # What is not kept is the silence: the assumption and the case it fails
        # in are now stated at the point of use, so a two-sided caller finds out
        # from a warning rather than from a bad reconstruction.
        if fc_param is None:
            fc_norm = np.zeros(M)
        else:
            fc_norm = np.asarray(fc_param, dtype=float).ravel()
            if fc_norm.size != M:
                raise ValueError(
                    f"filterbankconstphase: fc has {fc_norm.size} entries but "
                    f"there are {M} channels."
                )
            if fs is not None:
                fc_norm = fc_norm / float(fs) * 2.0
            elif np.max(np.abs(fc_norm)) > 2.0:
                fc_max = float(np.max(np.abs(fc_norm)))
                warnings.warn(
                    "filterbankconstphase: centre frequencies look like Hz "
                    f"(max {fc_max:g} > 2) but no 'fs' was given, so the "
                    f"sampling rate is being inferred as {2 * fc_max:g} Hz by "
                    "assuming the top channel is centred at Nyquist. That is "
                    "exact for audfilters, cqtfilters and gabfilters(real=True), "
                    "and wrong by about a factor of two for a two-sided bank "
                    "whose channels run past Nyquist. Pass fs=<sampling rate> "
                    "to remove the ambiguity, or normalise fc yourself to "
                    "[0, 2] where 2 corresponds to fs.",
                    stacklevel=2,
                )
                fc_norm = fc_norm / fc_max

        # When tgrad/fgrad not provided for magnitude-only input, compute them
        # from the magnitudes via comp_filterbankphasegradfrommag. Falling
        # back to zero gradients (the previous behaviour) made PGHI degenerate
        # to random-phase reconstruction — the "phase gradient" in PGHI
        # literally is the thing being integrated.
        if (tgrad is None or fgrad is None) and sqtfr is not None:
            from ._fbphasegradfrommag import (
                comp_filterbankneighbors,
                comp_filterbankphasegradfrommag,
            )

            N_arr = np.array(N, dtype=int)
            a_arr = np.array(a_int, dtype=float)
            NEIGH, posInfo = comp_filterbankneighbors(a_arr, M, N_arr, do_real=True)
            scal = _channel_scaling(scaling, a_arr, M)
            abss_flat_tmp = np.concatenate(
                [np.asarray(s, dtype=float).ravel() * scal[m] for m, s in enumerate(abss_list)]
            )
            sqtfr_arr = np.asarray(sqtfr, dtype=float).ravel()
            if sqtfr_arr.size == 1:
                sqtfr_arr = np.full(M, float(sqtfr_arr[0]))
            tgrad_flat, fgrad_flat, _logs = comp_filterbankphasegradfrommag(
                abss_flat_tmp,
                N_arr,
                a_arr,
                M,
                sqtfr_arr,
                fc_norm,
                NEIGH,
                posInfo,
                gderivweight=gderivweight,
                do_tfrdiff=_do_tfrdiff(phasemagrel),
            )
            # Re-split into per-channel arrays matching abss_list shapes
            tgrad = []
            fgrad = []
            offset = 0
            for m in range(M):
                nm = int(N_arr[m])
                tgrad.append(tgrad_flat[offset : offset + nm].reshape(abss_list[m].shape))
                fgrad.append(fgrad_flat[offset : offset + nm].reshape(abss_list[m].shape))
                offset += nm
        elif tgrad is None or fgrad is None:
            # No sqtfr given — fall back to zero gradients (degenerate but
            # preserves backward compatibility). PGHI quality will be poor.
            #
            # Audible rather than merely documented. Zero gradients turn PGHI
            # into zero-phase reconstruction, and the cost is not subtle: on a
            # 24 kHz Gabor bank it is -0.7 dB of spectral convergence against
            # -26.3 dB with the ratios supplied. A caller who simply forgot
            # sqtfr gets a result that looks like a bad codec rather than a
            # missing argument, so say so once. Passing tgrad and fgrad
            # explicitly -- zeros included -- is the documented way to ask for
            # this deliberately, and it does not warn.
            warnings.warn(
                "filterbankconstphase: no sqtfr on the magnitude path, so the "
                "phase gradients are zero and this degenerates to zero-phase "
                "reconstruction. Pass sqtfr=np.sqrt(info['tfr']) from the "
                "designer that built the bank, or pass tgrad and fgrad "
                "explicitly to ask for zero gradients on purpose.",
                UserWarning,
                stacklevel=2,
            )
            if tgrad is None:
                tgrad = [np.zeros_like(abss_list[m]) for m in range(M)]
            if fgrad is None:
                fgrad = [np.zeros_like(abss_list[m]) for m in range(M)]

        c = abss_list  # For shape preservation later
    else:
        # Signal path: f is signal, g is filters, a is hop sizes
        f = np.asarray(f)
        M = len(g)
        a_norm = normalise_a(a, M)
        a_int = [float(v) for v in _real_hops(a_norm, M)]

        if L is None:
            L = filterbanklength(len(f), a_norm)

        if tgrad is None or fgrad is None:
            tgrad_c, fgrad_c, _s_c, c = filterbankphasegrad(f, g, a_norm, L)
            if tgrad is None:
                tgrad = tgrad_c
            if fgrad is None:
                fgrad = fgrad_c
            abss_list = [np.abs(np.asarray(ci)) for ci in c]
        else:
            c = filterbank(f, g, a_norm, L=L)
            abss_list = [np.abs(np.asarray(ci)) for ci in c]

        # Normalised centre frequencies: fc_norm in [0, 2] where 2 = fs
        if fc is not None:
            # fc in Hz.  An explicit ``fs`` wins; otherwise the filters' own,
            # which must agree.  Reading ``g[0]`` alone took whatever the first
            # filter carried -- waveletfilters' DC complement carried the
            # normalised 2.0 -- and scaled every centre frequency by it.
            if fs is None:
                _fss = {
                    float(gm["fs"])
                    for gm in g
                    if isinstance(gm, dict) and gm.get("fs") is not None
                }
                if len(_fss) > 1:
                    raise ValueError(
                        "filterbankconstphase: the filters disagree about the "
                        f"sampling rate ({sorted(_fss)}); pass fs=<Hz>."
                    )
                if _fss:
                    fs = _fss.pop()
                else:
                    warnings.warn(
                        "filterbankconstphase: fc was given but neither fs nor "
                        "the filters say what the sampling rate is, so fc is "
                        f"read as DFT bins of L = {L}. Pass fs=<Hz>.",
                        stacklevel=2,
                    )
                    fs = float(L)
            fc_norm = np.asarray(fc, dtype=float) / float(fs) * 2.0
        else:
            # Estimate from filter foff: centre bin / L * 2
            fc_norm = np.zeros(M)
            for m in range(M):
                gm = g[m]
                if "H" in gm:
                    # ``H`` may be a callable(L) or an already-materialised
                    # array — both are valid filter descriptors, and the torch
                    # wrappers and ``prepare_filters`` produce the latter.
                    # Assuming callable made this branch raise
                    # ``TypeError: 'numpy.ndarray' object is not callable`` for
                    # every such bank, i.e. for the whole torch backend
                    # whenever ``fc`` was not passed explicitly.
                    H_raw = gm["H"]
                    H_vals = np.asarray(H_raw(L) if callable(H_raw) else H_raw)
                    fo = int(gm["foff"](L)) if callable(gm["foff"]) else int(gm["foff"])
                    n_h = len(H_vals)
                    # Weighted centre frequency
                    k_abs = (np.arange(fo, fo + n_h) % L).astype(float)
                    weights = np.abs(H_vals) ** 2
                    ws = weights.sum()
                    if ws > 0:
                        k_cent = k_abs.copy()
                        k_cent[k_cent > L / 2] -= L
                        fc_norm[m] = np.sum(k_cent * weights) / ws / L * 2
                    else:
                        fc_norm[m] = 0.0

        # Flatten into a single vector for the phase integrator
        N = [len(np.asarray(ci).ravel()) for ci in c]

    # Common phase integration (both paths)
    #
    # The heap orders coefficients, and ``tol`` thresholds them, on the
    # magnitudes as given.  LTFAT orders its heap by the *scaled* magnitudes
    # too.  Measured on the 50 signal-bank pairs of the ``tol`` note, that
    # order was better on 13 and worse on 28 with exact gradients (the signal
    # path; by up to 3.6 and 6.8 dB), and better on 13, worse on 19 with
    # estimated ones (0.06 dB on average, up to 4.9 dB either way on
    # waveletfilters and audfilters), so ``scaling`` acts on the gradient
    # estimate only, where it helps.
    _channel_scaling(scaling, np.asarray(a_int, dtype=float), M)  # validate
    abss_flat = np.concatenate([np.asarray(s, dtype=float).ravel() for s in abss_list])
    tgrad_flat = np.concatenate([np.asarray(tg).ravel() for tg in tgrad])
    fgrad_flat = np.concatenate([np.asarray(fg).ravel() for fg in fgrad])

    tols = np.atleast_1d(np.asarray(tol, dtype=float)).ravel()
    if tols.size == 0 or np.any(tols < 0) or np.any(np.diff(tols) > 0):
        raise ValueError(
            "filterbankconstphase: tol must be a non-negative number or a "
            f"sequence of them in descending order, got {tol!r}."
        )
    sMax = float(np.max(abss_flat)) if abss_flat.size > 0 else 1.0
    phase_flat = fixed_order_pghi(
        abss_flat, tgrad_flat, fgrad_flat, N, a_int, fc_norm, tol=float(tols[0])
    )
    integrated = abss_flat > sMax * tols[0]
    for t in tols[1:]:
        phase_flat = fixed_order_pghi(
            abss_flat,
            tgrad_flat,
            fgrad_flat,
            N,
            a_int,
            fc_norm,
            tol=float(t),
            known=integrated,
            known_phase=phase_flat,
        )
        integrated = abss_flat > sMax * t

    # Assign random phases to below-threshold coefficients.
    #
    # Randomising here is correct and deliberate: the phase of a coefficient at
    # the noise floor carries no information, and integrating through it would
    # propagate that noise into its neighbours (which the heap no longer does).
    # What was wrong is *which*
    # generator supplied it.  ``np.random.uniform`` draws from NumPy's global
    # state, which made this function (a) irreproducible — four identical calls
    # returned four different answers — and (b) a source of action at a
    # distance, silently advancing the caller's global random stream as a side
    # effect of doing a transform.
    #
    # A local Generator fixes both.  The default still varies between calls, so
    # nobody starts depending on a particular arbitrary phase, but it no longer
    # touches global state; pass ``rng=<int or Generator>`` for reproducibility.
    low_idx = np.flatnonzero(~integrated)
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    phase_flat[low_idx] = generator.uniform(0, 2 * np.pi, size=len(low_idx))

    # Re-split into per-channel arrays.
    #
    # ``usedmask`` marks the coefficients whose phase was *integrated* rather
    # than filled in at random because they sat below the threshold.  It used to
    # be accumulated here and then dropped on the floor; it is genuinely useful
    # (it tells you which part of the answer means anything) and LTFAT returns
    # it too, so it is returned rather than discarded.
    c_new = []
    usedmask = []
    offset = 0
    for m in range(M):
        nm = N[m]
        phi = phase_flat[offset : offset + nm]
        a_m = np.asarray(abss_list[m]).ravel()
        shape = np.asarray(c[m]).shape
        c_new.append((a_m * np.exp(1j * phi)).reshape(shape))
        usedmask.append(integrated[offset : offset + nm].reshape(shape))
        offset += nm

    return c_new, usedmask
