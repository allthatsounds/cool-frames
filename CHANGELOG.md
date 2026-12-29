# Changelog

## Unreleased

- Fixed: centre frequencies of `waveletfilters(freqrange='complex')` belonged to other channels; negative channels of `warpedfilters(freqrange='complex')` on warps defined at zero; a crash of the phase gradient on empty channels; short single-sided banks taken for two-sided; the real part returned for complex signals by `ifilterbankiter` and `filterbankiter`; the torch `pcg` preconditioner; banks of modulated FIR filters in the iterative inverse and in the torch synthesis; the support of negative wavelets; narrow channels of warped banks at short lengths (`DEFECT_REGISTER.md`, N1 to N10).
- **`blfilter(['hann', 'taper', ratio], ...)` is symmetric about its centre.**
  The tapering window faded on one side only and was cut off on the other, its
  slope was half as steep as documented, and the name of the window was not
  read. It is now LTFAT's `firwin(name, M, 'taper', ratio)`: the flanks of the
  named window with ones in between. The designers (`audfilters`,
  `cqtfilters`, `greenwoodfilters`, ...) do not use it and are unchanged.

## 0.2.0 — 2026-12-29

**In short.** Update if you use phase reconstruction, reassignment, wavelet,
Gabor or warped banks: several of these gave wrong numbers in 0.1.0, some of
them silently.

Your code has to change where it calls

- `filterbankconstphase`, which returns `(c, usedmask)`,
- `spsi`, which takes centre frequencies in Hz and `fs`.

Your numbers will change for most phase routines, and for banks from
`waveletfilters`, `gabfilters`, `warpedfilters`, `audfilters` and
`greenwoodfilters` in the cases described below. With `M` given, the last two
now really build M channels. To reproduce an older result, install the commit
it was made with.

New: `cool_frames.gabor` (the discrete Gabor transform), duals with a limited
support in time (`filterbankdual(..., time_support=...)`), and LTFAT's options
for `filterbankconstphase`.

What follows is the full record. Correctness release. The first half covers the phase-retrieval family; the
second covers a systematic audit of the filter designers, the filterbank core,
the operators and the PyTorch backend, which turned up ~40 further reproduced
defects. `DEFECT_REGISTER.md` records all of them, fixed and still-open, with
the measurement that established each one.

Several of these are **behavioural changes** — code that ran before will now
produce different (and correct) numbers — and two are **breaking API changes**.

### Breaking

- **`filterbankconstphase` returns a 2-tuple**: `c, usedmask = filterbankconstphase(...)`.

  NumPy previously returned the coefficient list alone while the torch backend
  already returned `(coeffs, usedmask)`, so the same code could not drive both.
  NumPy's own annotation already claimed `-> tuple` and was silenced with a
  `# type: ignore`, and LTFAT returns the mask too — so of the three ways to
  resolve the disagreement, this is the only one that does not leave something
  else wrong.

  `usedmask` is a per-channel boolean array, True where the phase was
  *integrated* rather than drawn at random because the coefficient sat below
  `tol` of the peak. It was being computed and discarded since v0.1.0; it tells
  you which part of the reconstruction carries information.

  Also aligned, non-breaking: the torch `filterbankconstphase` now forwards
  `sqtfr`, `fs` and `rng`, so magnitude-path PGHI and reproducible phase are
  reachable from either backend, and `filterbankbounds` takes `return_kappa` on
  both.

- **`spsi` now takes `fc` in Hz plus a required `fs`**: `spsi(s, a, fc, fs)`.

  It previously documented `fc` as normalised (cycles per sample) while every
  filterbank constructor in the package returns Hz. Passing the constructor's
  output straight through — the obvious thing to do, and what the tutorial
  showed — advanced the phase by a factor of `fs` too fast and produced a result
  *worse than leaving the phase at zero* (consistency 0.50 against a 0.38
  zero-phase baseline; the correct call gives 0.11).

  Callers who had already normalised should pass `fs=1.0`. A `fc` whose maximum
  exceeds `fs/2` is now rejected with an explanatory error rather than silently
  producing nonsense.

### Fixed

- **`filterbankconstphase` says so when it falls back to zero phase
  gradients.** `sqtfr` is documented as required on the magnitude path, and
  omitting it has always been a documented fallback rather than an error: the
  gradients become zero and PGHI degenerates to zero-phase reconstruction.
  Documentation cannot reach a caller who simply forgot the keyword, though,
  and the cost is not subtle -- on a 24 kHz Gabor bank with a 20 ms Hann
  window it is -0.7 dB of spectral convergence against -26.3 dB with the
  ratios supplied, which reads as a broken codec rather than a missing
  argument. The fallback now emits a `UserWarning` naming
  `sqrt(info['tfr'])` as the source. Passing `tgrad` and `fgrad` explicitly
  remains the documented way to ask for zero gradients deliberately, and
  stays silent; so does the signal path, which builds its own gradients from
  the filters. `tests/phase/test_sqtfr_warning.py` pins all four cases.

- **`decolbfgs` (NumPy) never ran its optimiser.** The analytic gradient
  contradicted the objective — it used `conj(c)` where the Wirtinger derivative
  calls for `c`, and mis-handled the factor implied by single-sided synthesis.
  A finite-difference check disagreed in sign as well as magnitude, so
  `scipy.optimize.minimize` failed its first line search and returned
  `status=2` ("ABNORMAL") with `nit == 0`. `niter` was 0 for every `maxit` and
  the output was bit-identical however long you asked it to run.

  The gradient now agrees with central finite differences to ~1e-8 in both the
  real and complex branches, and quality improves with `maxit` (consistency
  0.065 at 1 iteration, 0.0022 at 200, where it previously sat at 0.215
  regardless).

  Relatedly, the gradient's `|c|^(p-2)` term overflowed on an all-zero channel
  (`tiny**-1.33` → inf → `inf * 0` → nan); the magnitude is now floored.

- **`legla`/`flegla` were plain `gla`/`fgla`.** The documented truncated
  projection kernel did not exist: `relthr` was never read, and `'modtrunc'`
  computed `angle(c + (proj - c)) ≡ angle(proj)`, algebraically identical to
  `'trunc'`. Output was bit-identical to `gla` at every setting.

  LEGLA now builds the real projection kernel
  `k_{m,m'} = ifft(conj(G_m) · Gd_{m'})`, truncates it at `relthr`, and applies
  it as a sparse operator (see `cool_frames/numpy/phase/_leglakernel.py`).
  `relthr=0` reproduces GLA's exact projection to machine precision — the
  property the implementation is tested against — and larger values give a
  progressively cheaper, progressively different operator. `'modtrunc'`
  additionally zeroes the self-term `k_{m,m}[0]`.

  This is a trade: the kernel costs O(M²) FFTs to build, after which each
  iteration is cheaper than a full analysis-synthesis pass. On a 23-channel ERB
  bank at `Ls=512`, `legla(relthr=1e-2)` is slower than `gla` at 10 iterations
  (0.22 s vs 0.07 s) and 2.3× faster at 100 (0.29 s vs 0.66 s). For a handful
  of iterations, use `gla`.

- **`fgla`/`flegla` returned unprojected coefficients.** They applied the
  momentum step after the magnitude projection and returned the extrapolated
  point, so `|c_out| != s` — 16 % relative error at 20 iterations, 120 % at 2 —
  while every other member of the family guaranteed equality to ~1e-16. A
  caller applying the family-wide assumption got a silent gain error. They now
  re-project the extrapolate, which also measures at least as well on
  consistency as returning the last projected iterate would.

- **`gsrtisila`'s `'spsi'` and `'unwrap'` start phases used a bogus frequency
  ramp.** Both branches fell back to `fc[m] = m / M` — reaching ~0.96 cycles
  per sample, nearly twice Nyquist — because the filter dicts carry no `fc`
  entry. Centre frequencies are now recovered from the filters' own transfer
  functions (`_centerfreq.py`), accurate to well under one DFT bin. The
  "smarter" starts are now actually better than `'zero'`: consistency 0.074
  (`spsi`) and 0.103 (`unwrap`) against 0.118.

- **torch `legla` reported the wrong residual.** It built `relres` as
  `torch.abs(torch.as_tensor(cp, dtype=dtype))` with a *real* `dtype`, so the
  cast ran before `abs` and discarded the imaginary part — 0.185 at iteration 6
  where the NumPy backend reported 0.070. Coefficients were unaffected, but
  `relres` is what a caller plots and what `tol` is compared against, so the
  method also stopped at the wrong time.

- **torch `decolbfgs` could not be differentiated through.** It built its
  optimisation variable as `x0_flat.clone().requires_grad_(True)`; when
  `s_list` required grad, that was a non-leaf tensor and `torch.optim.LBFGS`
  refused it outright ("can't optimize a non-leaf Tensor"). The inner solve is
  now properly detached, and gradients reach `s` through the final magnitude
  projection — not through the L-BFGS trajectory, which is neither meaningful
  nor affordable to differentiate.

- **torch `decolbfgs` reported closure evaluations as `niter`.** L-BFGS calls
  its closure several times per iteration during the line search, so the count
  was incomparable with the NumPy backend (4, 10, 50 against 1, 5, 40). Both
  now report iterations.

### Added

- **`filterbankdual(..., time_support=(back, fwd))`: duals with a constrained
  window support in time** (both backends) — for a Gabor bank, the dual window
  is confined to time lags `[-back, +fwd]` in samples. Latency is the point:
  synthesis reaches `back` samples before a coefficient's centre, so that
  extent is what a low-latency decoder pays. On a 24 kHz bank with a 20 ms
  Hann window, a 2.5 ms hop and a 960-point FFT, the canonical dual reaches
  239 samples back and the constrained one 120 — 32.5 ms against 27.5 ms of
  total latency, either side of a 30 ms deadline.

  A closed form, because the window is painless *in time*. With `W <= M` the
  Gabor frame operator is diagonal in time and perfect reconstruction is one
  scalar equation per residue class of the hop, so the minimum-norm dual on a
  support `S` is
  `gamma = g / (M * sum_{s in S, s = r mod a} |g(s)|^2)` -- one division per
  sample, no iteration. That is exact in the filterbank path: the round trip
  is -305 dB for the full support and for `back` held at 120 and at 60, at
  every signal length tested, including lengths where the filters' frequency
  support exceeds the filterbank painless limit `N = L/a` and `gabfilters`
  warns that the canonical dual is approximate. The two painless conditions
  are not the same one: that warning concerns support in *frequency*, while
  the identity above needs only `W <= M` in *time*.
  `tests/gabor/test_dual_time_support.py` pins the reconstruction, the
  narrowing of the support, and the noise gain the constraint costs --
  +0.17 dB for `back` 239 -> 120 and +0.98 dB for 239 -> 60 on the bank
  above. A support that misses a residue class of the hop admits no dual at
  all, and raises. Note that this constrains the dual in *time*, which is a
  different thing from the frequency support on which each channel's response
  is stored.

- **`cool_frames.gabor`: the discrete Gabor transform** (NumPy backend) —
  `dgt`, `idgt`, `dgtreal`, `idgtreal`, `gabdual`, `gabtight`,
  `gabframebounds`, `gabframediag` and `dgtlength`, with LTFAT's definitions,
  normalisation and default (frequency-invariant) phase convention on a
  rectangular lattice. The engine is Søndergaard's long-window factorisation,
  ported from the research tree (`cola_additions.dgt`, formerly
  `3d_studio/sondergaard_dgt`). That code scaled both transforms by `1/sqrt(M)`
  and its dual and tight windows by `M` and `sqrt(M)` relative to LTFAT; the
  public functions rescale, and `tests/gabor/` checks each of them against the
  explicit atom matrix and frame operator on eight lattices (integer and
  rational oversampling, critical sampling). Not ported: LTFAT's FIR-window
  algorithm (every window goes through the long-window path),
  non-rectangular lattices, the time-invariant phase convention, window
  names such as `'gauss'` and complex windows in the frame-window functions;
  there is no torch backend and no MATLAB cross-language fixture yet. The frame-window
  functions refuse non-frames, and refuse to return an FIR-length dual that
  cannot be exact (even-length window with a non-zero middle sample).

- **`seed` argument** for `startphase='rand'` across `gla`, `legla`,
  `decolbfgs`, `rtisila` and `lertisila` in both backends. Random starts were
  drawn from unseeded generators and so were irreproducible; the default is
  unchanged (`seed=None` still draws fresh entropy).

- **`cool_frames.numpy.phase._leglakernel.LeglaKernel`** — the truncated
  projection kernel, documented and independently testable.

- **`cool_frames.numpy.phase._centerfreq.filter_center_frequencies`** —
  recovers normalised centre frequencies from filter transfer functions.

### Tests

- Phase-retrieval test suite: invariant properties for the whole family,
  structural unit tests, NumPy/torch parity and differentiability, plus a
  runner that executes every Python example in the README and docs.
- Coverage of `numpy/phase` + `torch/phase` rose from 38 % to 70 %; the
  phase-retrieval modules specifically went from ~8 % to 70–93 %.

### Documentation

- Fixed every non-running example: a four-element return unpacked into two
  names, an import of `rtpghifb` (never exported), `real=True` passed to torch
  `filterbank` (no such argument), `filterbankrealtight` (it is
  `filterbanktight`), four `cool_frames.torch.sigproc` helpers that do not
  exist, and several blocks referencing undefined names.

### Fixed — audit of the rest of the package

`DEFECT_REGISTER.md` has the full list with reproductions. The ones that
silently returned wrong numbers:

- **`filterbankdual`/`filterbanktight` returned an all-zero bank for any FIR
  filterbank**, so `ifilterbank` reconstructed exactly `0.0` while
  `filterbankbounds` still reported a valid frame. A diagonal dual cannot exist
  for a time-limited filter (it is full-band, so never painless), so this now
  raises with an explanation and points at `ifilterbankiter`.
- **FIR synthesis ignored the filter `offset`**, so synthesis was not the
  adjoint of analysis: the frame operator came out non-symmetric with negative
  eigenvalues and CG diverged (relres 4.6e12). Adjointness is now 8e-15. The
  same block also mis-broadcast 1-D coefficient input.
- **torch `ifilterbank` discarded every frequency-domain channel** whenever an
  FIR channel was present (125 % error), **`comp_ifilterbank_td` used zero
  instead of periodic padding** (31.5 %), **`comp_filterbank_td` truncated**
  before the offset slice (wrong coefficient count), and **FIR filters could
  not be used with a real signal at all** (`RuntimeError`). All four fixed;
  parity is now ~5e-16.
- **`torch.operators` forced float32 throughout**, so float64 parity was ~1.8e-07
  and `gradcheck` failed. Now 5.3e-16.
- **`reassigned_spectrogram` always returned zeros** — it called
  `filterbankphasegrad` with three wrong arguments and a bare `except` swallowed
  the failure. The two summaries were also mapped to the wrong names.
- **Spectrogram padding sat at 0 dB (magnitude 1.0)** and set the peak, so for a
  quiet input the dynamic-range window was anchored ~30 dB too high.
- **`gabfilters` omitted the 1/√2 edge scaling** every other designer applies
  (κ 1.667 → 1.000001) and claimed a painless condition it never satisfies (it
  now warns, like the others).
- **`framemuleigs` silently symmetrised the operator**, so a complex symbol gave
  a leading eigenvalue 10 % off and reported complex eigenvalues as real.
- **The `'pcg'` preconditioner applied a frequency-domain diagonal to a
  time-domain residual** — not a preconditioner, and it slowed convergence.
- **`ifilterbankiter` reported the residual of the complex iterate** while
  returning the real part ("converged" 3.2e-07 for a true residual of 0.226).
- **`filterbankwin`'s `'dual'`/`'tight'` were silent synonyms** for the real
  variants; the complex ones were unreachable.
- **`biquadfilter` decoded DC and Nyquist to fs/4** — the logit fallback used the
  sigmoid's midpoint rather than its limit.
- **`freqwin('butterworth')` was 14 % too wide** (half-power convention where the
  other three windows solve for `bwrelheight`).
- **`torch_additions.denoise` synthesised with the tight frame** after analysing
  with the original (residual 28.7 → 1.8e-11).
- Plus: `framemulinv(maxit=0)` raised `UnboundLocalError`; torch `framemulinv`
  always reported `'iter': 1`; `recommend_filterbank`'s "bins from f0"
  expression contained no `f0`.

- **The torch backend no longer upcasts float32 to float64** (the item left open
  in the first pass). A `float32` input now gives `complex64`/`float32` out,
  computed in single precision: memory halves exactly and accuracy lands at
  float32 epsilon rather than being a cosmetic cast. See
  `cool_frames/torch/_dtypes.py`.

### Also fixed

- **mypy** passes at the CI-pinned 1.20.2. Three errors were failing the gate on
  `main`; one was an inert `# type: ignore` that was not the first comment on its
  line and so suppressed nothing.
- **The docs build is warning-free.**

### Fixed — second pass

The fifteen items the first pass left open are now fixed too:

- **`framemul` took `np.real(...)` unconditionally**, so the operator was only
  R-linear even with `real=False` while `framemulappr`'s complex branch models a
  C-linear generator. The recovered symbol was 44.5 % off in Hilbert-Schmidt
  norm on an operator with a provably exact answer; the round trip is now
  5.1e-15.
- **torch `framemulappr` was a different, wrong algorithm** — HS error 1.033,
  worse than returning a zero symbol, with `real` never read. It now delegates
  to the validated NumPy implementation: exact parity, and `real`, `method`,
  `max_gram` and `rcond` all live.
- **torch `filterbankiter` sliced the CG iterate to `Ls`**, making the map a
  projection rather than `F*F`; it diverged (relres 399.7) whenever `Ls < L`.
- **`reconstruct`'s `'pghi'` and `'spsi'` were both random phase**, bitwise
  identical, both reporting `converged: True`. `'spsi'` is now really SPSI,
  `'legla'` is added, and `'pghi'` is wired to the repaired magnitude path (see
  below). Separately the GLA calls took the default `real=False` on a
  single-sided bank — fixing that alone moved GLA from −6.0 dB to −31.3 dB and
  fGLA to −52.8 dB.
- **`warpedfilters(freqrange='complex')` crashed** on its default sampling
  (`np.vstack` on a 1-D `a`).
- **`waveletfilters(redtar=...)` was inert** on every non-uniform mode (`N_new`
  computed, `N_old` used) and produced `a = 0` on `uniform`.
- **`analyze_*` omitted `L`** on every internal call, inflating redundancy
  (3.63 against a true 2.15) and firing a false "not painless" note.
- **`analyze_coefficients` read a stacked `(N, M)` array as `(M, N)`**,
  computing every per-channel statistic over the wrong axis.
- **The convention-mismatch detector measured the reconstructed spectrum**,
  where single- and two-sided banks overlap, so `audfilters` slipped past and
  reconstructed with 46 % error in silence. It now measures the filters, where
  the two families separate with a factor-of-five margin.
- **`filterbankdual`/`filterbanktight` never checked the painless condition**
  although `filterbankwin` had always computed `ispainless` and nothing read it.
- **`filterbankbounds_svd` could return a negative lower bound**, giving
  "condition numbers" like −3.2e+15.
- **`_winwidthatheight` assumed the peak at index 0**, so the time-frequency
  ratio's shape term was algebraically dead: a Hann, a rectangle, a triangle and
  a three-bin needle all returned the same `gamma`.
- Plus torch's misclassification of fractional-hop full-length filters,
  `waveletfilters(delay=...)` skipping the appended Nyquist channel, and
  `filterbankfreqz`'s undocumented-as-ignored `a`.

### PGHI from magnitude alone now works

`filterbankconstphase`'s *signal* path was always excellent (consistency 0.0047
on an ERB bank where the zero-phase baseline is 0.385). Its *magnitude* path —
the only one applicable when magnitudes are all you have — measured 0.385
without `sqtfr` and 0.393 with it, i.e. at or worse than doing nothing.

The cause was a single missing term. `comp_filterbankphasegradfrommag` returned
the instantaneous-frequency **deviation** from each channel's centre frequency,
while the heap integrator (and `filterbankphasegrad`) consume the **absolute**
normalised instantaneous frequency. The centre-frequency term is an order of
magnitude larger than the deviation it was carrying, so omitting it did not
degrade the estimate — it replaced it. Two smaller defects fell out of the same
investigation: `fc` was passed in the `fc/fs` convention where the integrator
wants `fc/fs·2`, and the edge channels were half-scaled and divided by `1.0`
instead of their frequency spacing.

Consistency against the zero-phase baseline, magnitude only:

| fixture | zero phase | PGHI | signal path |
|---|---|---|---|
| chirp 200–800 Hz | 0.711 | **0.044** | 0.044 |
| chirp 300–1500 Hz | 0.767 | **0.040** | 0.041 |
| two sines | 0.385 | **0.170** | 0.005 |
| white noise | 0.669 | **0.324** | 0.323 |

Every fixture improves (2.1×–19×). On frequency-modulated input a single
non-iterative pass now beats 100 iterations of GLA (−27.1 dB vs −19.6 dB) and
comes within a decibel of what the same integrator achieves from the *true*
gradients. It is weakest on stationary tones over a coarse filterbank, which is
inherent to the method and is now documented rather than hidden.

`filterbankconstphase` gains an `fs` parameter. Without it, an `fc` that looks
like Hz is still normalised by assuming the top channel sits at Nyquist — which
is exact for `audfilters`, `cqtfilters` and `gabfilters(real=True)`, and wrong
by about a factor of two for a two-sided bank — but that inference now **warns**
instead of happening silently. Passing `fs` skips it and is bitwise identical
where the assumption holds. This is not a breaking change; an earlier v0.2.0
build did raise here, which broke existing callers for no gain on the common
path.

- **`filterbankconstphase` drew its below-threshold random phase from NumPy's
  global state.** Randomising the phase of coefficients at the noise floor is
  correct — integrating through them propagates noise — but using
  `np.random.uniform` made four identical calls return four different answers,
  and silently advanced the caller's global random stream as a side effect of
  running a transform. It now uses a local `Generator` and accepts
  `rng=<seed or Generator>` for reproducible output.

### Frame admissibility is now predictable in closed form

A painless bank can be handed parameters for which it is not a frame: the lower
bound is exactly zero, a band of the spectrum is annihilated, and
`filterbankbounds` does not notice because it is evaluated on a response that
does not see the gap. `filterbankbounds_svd` does notice, but costs O(L^2) and
needs the bank built first.

`cool_frames.diagnostics.admissibility` answers the question before the bank
exists, from the design parameters alone. `A = 0` iff the filters leave a DFT
bin uncovered, and coverage is integer arithmetic: a prototype of odd length
`W_m` centred on bin `k_m = round(L*f_m/fs)` overlaps its neighbour iff
`k_{m+1} - k_m <= (W_m-1)/2 + (W_{m+1}-1)/2 - 1`.

Because every designer places its channels uniformly in a warping coordinate
*and* sizes its filters constant in that same coordinate, the warping
derivative cancels and the condition reduces to one dimensionless ratio,
`D_u < L_u - c*fs/(L*b_min)`, binding at the lowest channel. The designer
families then reach the floor by different routes: `warpedfilters` reduces to
the scale-independent `2*bwmul > 1/bins` and `audfilters` to
`spacing < bwmul/winbw`, whereas for constant-Q designs `fc` cancels and the
continuum condition `Qvar > t/(t+1)` (with `t = 2**(1/bins)`) holds for every
`Qvar >= 2/3` — so a constant-Q bank never fails from redundancy, only from
low-frequency resolution.

Verified against the measured frame response on **8,524 of 8,524
configurations**, no errors in either direction: `audfilters` 5400 (540 per
scale across all ten scales), `greenwoodfilters` 540, `cqtfilters` 1916,
`warpedfilters` 668 under two different warpings. The covering mechanism itself
was additionally confirmed against `filterbankbounds_svd` (66/66) and against
the measured response for `waveletfilters` and `gabfilters` (150/150).

Conditioning comes with it but is weaker: `ripple_curve` gives kappa as a
universal function of the overlap ratio alone (1 at the Hann-squared
partition-of-unity ratios 1/4 and 1/3, 2 at half overlap, divergent as the
ratio approaches 1), accurate to within a decade on 87 % of admissible banks.
The `floor23` hop quantisation is not modelled, so the predictor is **exact for
"is it a frame"** and **order-of-magnitude for "how well conditioned"**.

New API: `predict_admissible`, `ripple_curve`, `max_overlap_for_kappa`,
`min_channels`, `min_bins`. 16 regression tests pin the agreement so that a
change to any designer's geometry which breaks it fails the build.

**Every designer now runs the check itself.** `audfilters`, `cqtfilters`,
`greenwoodfilters`, `warpedfilters`, `waveletfilters` and `gabfilters` call
`check_admissible` before returning and publish the verdict as
`info["admissible"]`, alongside the geometry it used (`fsupp`, `fsupp_inner`,
`fsupp_dc`, `fsupp_nyq`; `scalevec` and `bwmul` for `warpedfilters`). A
geometry below the floor raises `NotAFrameWarning` naming the first uncovered
bin and its frequency. The bank is still built — analysis still works, and
studying the gap is a legitimate thing to want — but the failure is announced
where the parameters were chosen rather than later, when the missing band shows
up as an all-zero dual.

Extending the predictor to the two remaining designers needed a rule for each,
since neither is a painless frequency-domain design:

- `gabfilters` builds its prototype in the **time** domain, so its realised
  support is not a designed bandwidth but the width of the block it stores:
  every channel occupies exactly `gl = len(g)` DFT bins at
  `A_k = k*(L/M) - gl//2`, with no dead endpoints. For a named window
  (`gl == M`) this reduces to **frame iff `L/M <= M`**.
- `waveletfilters` are dilations, so each support edge is a fixed multiple of
  that channel's centre frequency — the dilation cancels — and the designer
  reads the interval straight off `freqwavelet`'s own `foff`/`fsupp`.

Validated at 100 % on 5,525 `gabfilters` and 4,259 `waveletfilters`
configurations, including randomised hold-out grids and grids deliberately
biased toward non-frames, plus an independent 720-configuration re-check.
Layouts the covering test cannot express report `info["admissible"] = None`
rather than an unvalidated verdict: `gabfilters(windowaxis='freq')`,
`gabfilters` given a window array whose length is not `M`, and
`waveletfilters` with `lowpass='none'`/`'repeat'`, `highpass='none'` or a
two-sided `freqrange`.

Note that this makes some existing configurations warn that did not before —
correctly. The package's own `waveletfilters` test fixtures build banks whose
measured lower bound is exactly zero.

### The three Colab notebooks were broken, and nothing could see it

`examples/colab/*.ipynb` imported `filterbankrealdual`,
`constphase_nonuniform`, `cool_frames.numpy.phase._admm` and
`cool_frames.numpy.phase._diff_admm` — none of which exist — unpacked the
designers' five-element return into four names, and called
`_causal_tgrad_tick` and `_fixed_order_phase_tick`, which no cell defines. They
had been that way since the June 2026 consolidation moved the Diff-RTPGHI
research code out of the package.

Nothing caught it because `[tool.ruff] include` is a whitelist and carried
`extend-exclude = ["examples/colab"]`, annotated "WIP Colab tutorial notebooks
(cross-cell refs / placeholder helpers) are not linted as library code". A
reviewer's first act is to open `02_reproduce_paper_results.ipynb` and press
Run, so this was the most visible code in the repository and the least tested.

All three are rebuilt against the shipped API and now execute end to end:

- **01** is a PGHI tutorial: filterbank geometry, the admissibility check, the
  signal path versus the magnitude path, heap integration, fGLA refinement.
- **02** benchmarks every phase-retrieval method the package ships over six
  signals on the 134-channel ERB bank. The Diff-RTPGHI, ADMM, RAAR and DM rows
  are gone — those algorithms live with the SPL paper's code, not here, and
  printing rows this package cannot compute was the wrong fix. The RTISI-LA
  family and `legla` are also absent, for a measured reason stated in the
  notebook: at 77x redundancy a two-iteration `rtisila` run takes minutes, and
  `legla` refuses to build its kernel below `relthr = 0.5`, which truncates so
  hard that what runs is no longer meaningfully LeGLA.
- **03** measures which torch paths carry a gradient (analysis, synthesis and
  `gla` do; `filterbankconstphase` and `ifilterbankiter` do not), gradchecks
  `gla` against central finite differences, optimises through it, and then
  shows why a waveform target is nevertheless the wrong objective downstream of
  Griffin-Lim from zero phase — and that freezing the phase restores a monotone
  magnitudes-to-waveform map without losing differentiability.

`tests/test_example_notebooks.py` compiles every cell and resolves every
`cool_frames` import in every notebook under `examples/`, and flags any name
that is called but never bound. It fails on all three of the old notebooks. The
ruff exclusion is gone and notebooks are linted (`extend-include = ["*.ipynb"]`).

### Two torch docstrings said the opposite of the truth

`cool_frames.torch.phase`'s module docstring claimed "every algorithm here is
differentiable with respect to the input magnitudes", and
`torch/phase/_constphase.py` twice directed readers to
`constphase_nonuniform` in `_diff_constphase.py` for a differentiable
alternative. That module does not exist anywhere in the package, and
`filterbankconstphase` is a NumPy shim that detaches. Both now state what is
actually differentiable and what is not, and point at `gla`, which is.

### `warpedfilters` was losing the lower sideband of every filter

Found by the above: the predictor was correct about the design and the
implementation was not. `comp_warpedfreqresponse` evaluates its prototype at
warped bin positions, producing an argument that runs symmetrically over
[-0.5, 0.5], and passes it to `firwin_eval` — which uses the whole-point-even
convention (`x` in [0, 1), peak at 0, even about 0.5) and returns zero for
every negative argument. Every warped channel therefore began at its own centre
bin instead of half a passband below it: on a log-warped bank at fs = 8 kHz,
`bins = 1`, `bwmul = 0.6`, channel `fc = 128 Hz` occupied bins 19..26 where its
design calls for 12..26.

Wrapping the argument into [0, 1) restores the symmetric window. Realised
supports now match the design to the bin, and the admissibility predictor's
accuracy on `warpedfilters` goes from 70.5 % to 100 %.

The same negative-argument pattern survives in the legacy `comp_zerofilt` and
`_comp_nyquistfilt` edge builders, which are dead code (the unified complement
is used instead) and should be deleted rather than repaired.

### Also fixed here

- **`comp_filterbankphasegradfrommag` below-branch time correction had the
  wrong sign.** Both branches adjust the neighbour to the centre coefficient's
  time instant; the upward branch forms `logs[neigh] - logs[w]` and subtracts
  the correction, the downward branch forms the difference the other way round
  and must therefore add it. It subtracted in both. The effect on reconstructed
  phase is small — `dist` is usually a fraction of a frame — but it biased
  every interior channel.
- **The `sqtfr` convention is now documented per designer** on
  `filterbankconstphase`: `ones(M)` for `audfilters` (and explicitly *not*
  `compute_tfr_from_filters`, which returns L/gamma), `g[m]['tfr'](L)` for
  `waveletfilters`, `Cg*gl**2` for `gabfilters`, and not established for
  `cqtfilters`. None of these has been validated side by side against MATLAB
  LTFAT; that check is what still limits magnitude-only phase retrieval.

### Also in this release

- **`reconstruct` derives `real=` from the filters** instead of hardcoding
  `real=True`, via the new public
  `cool_frames.numpy.filterbanks.filterbank_is_real(g, a, L)`. The hardcoded
  value was right for every bank the auditory and constant-Q designers produce
  and silently wrong (~30 dB, no exception) for a genuinely two-sided one. Pass
  `real=` explicitly to override the detection.
- **The lint scope is declared once**, in `[tool.ruff] include` in
  `pyproject.toml`, so a bare `ruff check .` is exactly the CI check.

### The remaining audit items are closed

All twelve items the audit had left open are fixed. The ones a caller will
notice:

- **`warpedfilters(freqrange='complex')` built its negative-frequency channels
  by evaluating the warp outside its domain.** Three defects, all silent: the
  computed `symmetry` flag was never forwarded (`warpedblfilter` took no such
  argument); MATLAB's `+1` in the mirrored offset was stripped as a 1-based
  artifact when it actually compensates for the `H[::-1]` reversal, putting
  every mirrored channel one bin low; and the deliberately wide mirroring
  window was never trimmed, leaving an aliased tail that gave one channel 4.5x
  its twin's energy. Every negative channel is now bitwise the mirror of its
  positive twin.
- **`warpedfilters(min_win=...)` was inert** — both edge builders were called
  with a literal `min_win=1`.
- **`filterbankiter` and `ifilterbankiter` defaulted to `real=False`**, which
  diverged on the package's flagship bank (100 iterations to a relative
  residual of 58) and reconstructed it with 23 % error respectively. Both now
  derive `real` from the filters, as `reconstruct` does; the torch
  `filterbankiter` is fixed in parity.
- **`firwin(norm='energy')` did not normalise** — it multiplied by `sqrt(M)`,
  so a "unit energy" Hann window of length 512 had an L2 norm of 313.5. This is
  `gabfilters`' default window norm, so Gabor coefficient *scales* change;
  reconstruction and conditioning do not (the dual scales inversely).
- **The phase modules assumed `filter['H']` was always a callable**, raising
  `TypeError` for every materialised bank — in effect the whole torch backend
  whenever `fc` was not passed explicitly.
- **`ifilterbank` silently ignored `Ls > L`**, returning fewer samples than
  asked for; it now warns.
- **`magresp` and `plotfft` drew their two-sided axes wrongly** — a `linspace`
  stretched by one bin against `fftshift`-ed data, and an unshifted axis that
  made the plotted line double back across the middle.
- **`hopfilters` is removed** from `cool_frames.torch.filters`; it raised
  unconditionally, as there is no NumPy implementation to wrap.
- **`torch.filters.firwin` takes `device` and `dtype`** like every sibling, and
  `filterbankresponse`, `filterbankfreqz` and `ifilterbankiter` take `dtype`
  (defaults unchanged).

**All 33 doctests are fixed and now run in CI.** Four were substantively wrong
— `cqtfilters` was documented as returning 14 channels against an actual 66,
and the ERB-rate of 1 kHz as 9.264 against 15.572 — and ten could never have
run at all. The two defects above (`firwin`'s norm and the callable-`H`
assumption) were found by fixing them.

- **`torch.ifilterbankiter` had the `real=False` default too.** It was the
  fourth place that defect lived — after the NumPy `filterbankiter`, the torch
  `filterbankiter` and the NumPy `ifilterbankiter` — and it outlived all three
  fixes, reconstructing the flagship bank with 23 % error while its siblings
  reached machine precision. Its output dtype was also hardcoded to float64;
  it now follows the coefficients', like the rest of the torch backend.

One item in the register turned out to be a **misdiagnosis**:
`analyze_filterbank`'s probe signal was recorded as aliasing on low-rate banks,
but its `/8000` is a digital-frequency normalisation rather than a sampling
rate, so the tones were always below Nyquist. The code is unchanged and the
comment now says so.

### Found by chasing the coverage number

Codecov read 76 %. Executing the code no test had executed turned up two more
defects, which is the useful thing to say about the metric: it was not hygiene,
it was a list of places nobody had checked.

- **`pghi_findgamma` returned a window constant 6-10x too large for a numeric
  window.** A 256-tap Hann gave `Cg = 2.195` against the tabulated 0.25645 for
  the same window — and the table *is* the precomputed answer to that search.
  Since `gamma = Cg * gl**2` scales the phase gradients PGHI integrates, this
  did not blur the phase estimate, it replaced it.

  The cause is the fifth occurrence in this audit of one defect fixed in one of
  two copies. `_winwidthatheight` finds the threshold crossing by scanning
  `g[:gl//2+1]`, which only tracks the falling flank if the window peaks at
  index 0; handed the centred ordering `scipy.signal.get_window` produces, it
  runs up the rising flank and measures roughly `gl` for any shape. The same
  helper in `cool_frames/numpy/filters/_gabfilters.py` had this fixed in the
  second pass; the copy under `numpy/phase/` kept it, because the two are
  private, near-identical and nothing compared them. Windows passed by *name*
  were never affected — they return the tabulated constant and never enter the
  search — so no existing caller could see it.

  Fixed, and `test_findgamma.py` now holds the two copies to each other across
  eight window shapes at four heights.

  Still open, and pinned in both directions: with the ordering corrected the
  search is 7-45 % above the table, because `_findbestgauss` returns the top of
  its own hardcoded search range for four of the five tabulated windows. The
  test asserts the ratio stays in `[1.0, 1.5)`, so neither a regression to the
  6-10x error nor a genuine improvement can pass silently.

- **Every regression test protecting a torch fix ran in neither CI job.** The
  torch cases in `tests/regressions/` are guarded with
  `pytest.importorskip("torch")`, so they skip in the numpy job for want of
  torch — and the torch job collected only `tests/torch_backend/`. Green
  locally, absent upstream, and their coverage reached codecov from nowhere.
  Together with `codecov-action`'s default of `fail_ci_if_error: false`, which
  turns a dropped upload into a warning inside a green job, that is why the
  project read 76 % — the numpy job alone, to within a point — while the union
  of the two jobs measures **85.04 %**. A `codecov.yml` now declares both flags
  with carryforward and an 80 % target on project and patch.

- **The iterative phase-retrieval family had no test coverage at all.**
  `rtisila`, `gsrtisila`, `lertisila`, `legla`, `decolbfgs` and `spsi` — twelve
  implementations across the two backends — sat at 7-11 %, meaning imports ran
  and algorithms did not. All twelve are correct; `test_phase_retrieval_family.py`
  now exercises them, asserting **consistency** rather than `magnitudeerr`,
  which every routine in this family satisfies by construction and on which zero
  phase scores a perfect `-inf dB`.

- Two reporting defects found there, **pinned rather than fixed**, because both
  are changes to a public return contract and the call is yours:
  `relres` from the RTISIL family is computed after the magnitude projection and
  is therefore ~1e-16 unconditionally — reported alongside an actual consistency
  of -13 dB, while GLA honestly reports 0.249 for the same quality — and
  `wpghi_findgamma` accepts a `tfr` argument it never reads. See
  `DEFECT_REGISTER.md`.

### `waveletfilters` shipped a bank that could not be inverted

`waveletfilters` defaulted to `painless=False`. The resulting bank sat 22x
over its painless limit, so its frame operator was not diagonal in frequency
and the diagonal dual that `filterbankdual` returns — the only dual this
package computes in closed form — was not a dual at all. A white-noise round
trip lost **75 %** of the signal. `filterbanktight` failed the same way, and
even `ifilterbankiter` left 12 % after 400 CG iterations.

The bank looked healthy while doing it. `filterbankbounds` reported
`A = 1.658`, `kappa = 2.276`; `filterbankbounds_svd`, the exact eigenvalue
oracle, reported `A = 0`. Both were right about their own question:
`filterbankresponse` computes the *diagonal entry* of the frame operator
correctly, and on this bank the operator carried 45 % of its mass off the
diagonal.

Changes:

- **`painless` now defaults to `True`.** The default bank round-trips at
  4.9e-16, matching `audfilters` (5.1e-16) and `cqtfilters` (5.5e-16). It
  costs redundancy — 1.39 to 8.98 at `fs = 8000`, `Ls = 4096`, 64 geometric
  scales — and `painless=False` still gives you the cheap analysis-only bank,
  now with a warning saying what it cannot do.

- **`painless` is honoured by every sampling mode.** It used to apply to
  `regsampling` only and be silently ignored by `uniform`, `fractional` and
  `fractionaluniform`, which failed to reconstruct (0.09, 0.82, 0.80). All
  four are now at 4.4e-16.

- **The DC and Nyquist complements get their hops capped too.** They are
  appended after the hops are chosen and simply inherited one. On a sparse
  scale set (24 scales at 6/octave) the Nyquist complement — wide by
  construction, because it spans everything the wavelets left uncovered —
  arrived 1113 bins wide on a hop of 6, `aW/L = 3.87`. One channel over the
  limit was enough to put the exact lower bound at 0 while the estimator
  reported `kappa = 4.4`. Lowering a hop is a safe local repair; the response
  is rescaled by `sqrt(a_new/a_old)` to keep the `scal = sqrt(a)` convention.

- **`info["painless"]` and `info["painless_ratio"]`** report the condition
  measured on the bank actually returned, after the complements are appended
  and after `redtar` has rewritten the hops — the two places where a cap
  applied mid-design stops being a guarantee. A violation warns at
  construction, where the parameters were chosen.

- **`info["admissible"]` no longer returns `None` for layouts the closed-form
  predictor cannot express** (`lowpass='none'`/`'repeat'`, complex banks).
  `lowpass='none'` leaves 79 DFT bins uncovered at the defaults and used to
  report `None`, which reads as "fine". Those layouts now fall back to
  measuring the realised response and report `source='measured'`.

Why no test caught it: `tests/layer1_filters/unit/test_waveletfilters.py`
had a `TestReconstruction` class whose docstring documented the defect as
expected behaviour and then declined to test it — "waveletfilters ... does NOT
form a painless frame. We therefore test reconstruction with cqtfilters and
audfilters." There was no reconstruction test for `waveletfilters` at all. The
`cqtfilters` case that stayed behind asserted `rel_err < 1.0`, so a 100 %
relative error passed; it measures 4.7e-16. And no test anywhere compared
`filterbankbounds` against `filterbankbounds_svd`, which is the one comparison
that makes a non-diagonal frame operator visible. All three are now fixed:
reconstruction tests for `waveletfilters` across all four sampling modes and
both entry points, a `< 1e-10` bound on the `cqtfilters` case, and an
estimator-vs-oracle test parametrised over four designers with the
non-painless bank kept as a negative control.


### LTFAT's `tfr` rule, recovered; and which phase-gradient path is right

**`info["tfr"]` on every painless designer.** LTFAT publishes `info.tfr` as an
opaque function handle and never states how it is built, so cool-frames'
designers exposed no equivalent and `filterbankconstphase`'s magnitude path had
no `sqtfr` to offer callers. Recovered from the exported references:

```
tfr[m] = 1/(2*winbw**2) * L / W[m]**2,    W[m] = fsupp[m] * L/fs
```

`W` is the channel's *designed* bandwidth in DFT bins and `winbw` the prototype
window's equivalent-bandwidth factor (3/8 for the Hann, so the constant is
32/9). The form is the strong part: `tfr * W**2 / L` is constant to **4.2e-16**
across all 29 audfilters channels — over tfr values spanning 0.0298 to 719 —
and all 78 cqtfilters channels. The formula then reproduces LTFAT's own numbers
to a *uniform* 4.5e-5 and 2.1e-5 (median equal to max, so one scale factor, not
a per-channel error; that residual is the small `fsupp` convention difference).

This is **not** `L / comp_tfrfromwin(realised |H|)`, which gives a Hann constant
of 3.5288 instead of 3.5556 and is off by ~1 % per channel, varying. LTFAT uses
the design bandwidth, not the realised response.

`audfilters`, `cqtfilters`, `greenwoodfilters` and `warpedfilters` now publish
`info["tfr"]` and `info["tfr_source"]`. `warpedfilters` is the case that
motivated this: LTFAT returns no info struct for it at all — no `fc`, no `tfr` —
so no reference value exists and no cross-language check is possible, but it
designs its bandwidths by the same warped rule and windows them with the same
Hann, so the value is derived rather than left blank.

**`edge_mode` now defaults to `'ltfat'` — for reference fidelity, not
accuracy.** The DC and Nyquist complements have one frequency neighbour rather
than two, and the two implementations scaled that case differently, so those
channels came out exactly 2x apart.

A first pass concluded `'ltfat'` was measurably better, using the
derivative-filter path as reference. That was unsound and is retracted. The
complements are symmetric real channels — a real bank's edge channels have to
be — so they carry no net phase advance, and the signal path collapses to the
channel's own centre frequency there whatever the content. "Closer to the
signal path" on those channels means "closer to `fc`", which rewards whichever
mode estimates smaller.

Against a tone of *known* frequency inside the DC channel's band the verdict is
mixed, and both modes are off by more than the difference between them:

| designer | tone | `rescaled` | `ltfat` | closer |
|---|---|---|---|---|
| audfilters | 15 Hz | 3.3 (err 11.7) | 1.7 (err 13.3) | rescaled |
| audfilters | 22 Hz | 6.5 (err 15.5) | 3.3 (err 18.7) | rescaled |
| cqtfilters | 20 Hz | −33.7 (err 53.7) | −16.9 (err 36.9) | ltfat |
| greenwoodfilters | 15 Hz | −329.3 (err 344.3) | −164.6 (err 179.6) | ltfat |

On cqtfilters and greenwoodfilters both modes return the wrong *sign*. So the
edge channels cannot adjudicate this, and the default rests on matching the
reference implementation — a coherent policy for a port — not on accuracy. The
torch backend tracks the same choice.

**Fixed: the phase gradient split the Nyquist complement in half.**
`comp_phasegradfilters` weights each filter by its signed DFT index, and it
reduced each index mod `L` then centred it about `L/2` *independently*. That
splits any support crossing `L/2`: the lower half keeps indices near `+L/2`,
the upper half is thrown to near `−L/2`, and the frequency-weighted response
nearly cancels.

Every real bank has such channels — the Nyquist complement is centred exactly
on the fold, and the topmost few ordinary channels spill their upper tails past
it. Measured against MATLAB LTFAT's own `filterbankphasegrad` on the same
cqtfilters bank, the complement's deviation read **−5106.8 Hz** where LTFAT
reports **0.0**; every other channel already agreed to about 0.6 Hz. The
partially-straddling channels were only mildly affected (most of their energy
sits below the fold) and had always agreed to ~1 Hz.

Keeping the support contiguous — shifting it by a whole multiple of `L` so its
midpoint lands in `[−L/2, L/2]` — brings the complement to 18.0 Hz and moves
nothing else. A tone at 3996 Hz inside audfilters' complement now reads 4000.1
Hz where it read −105.2 Hz. The same construction appeared in
`_phasederiv.py` in both backends, where the index is squared so the split
largely self-cancelled; fixed there too for consistency. The torch
`_phasegrad.py` imports the NumPy function, so it inherits the fix.

Note what remains true regardless: on a symmetric real channel the phase
gradient collapses to that channel's centre frequency, because there is no net
phase advance to measure. That is geometry, not a defect, and it means neither
path resolves content *within* an edge channel.

**The signal/magnitude gap is a resolution effect, not a fixed bias.** This
revises the previous "structural, not a parameter choice" framing, which was
measured on one bank. Median inner-channel |magnitude − signal|, cqtfilters:

| bins/octave | M | sweep | white noise | 3 tones |
|---|---|---|---|---|
| 3 | 21 | 139.03 | 36.06 | 391.07 |
| 6 | 40 | 16.13 | 17.75 | 136.69 |
| 12 | 78 | 1.35 | 9.33 | 3.75 |
| 24 | 154 | 0.52 | 4.93 | 0.62 |
| 48 | 305 | **0.44** | 2.05 | **0.44** |

On a well-resolved bank the two paths agree to well under 1 Hz on tonal
material. Broadband input converges more slowly and does not reach that floor,
which is what an estimator assuming one dominant component per cell should do.
Spectral crowding matters too but less, and not monotonically in spacing: at
bins=12, one tone 0.61 Hz, two an octave apart 1.77, three semitones 0.80, one
semitone 1.47, white noise 9.33.

The same resolution story explains the `sqtfr` sensitivity documented earlier.
On the coarse audfilters bank a global 2x beats LTFAT's own `sqrt(info.tfr(L))`
(24.0 vs 78.4 Hz on the sweep); on the finer cqtfilters bank the two are within
15 % (1.15 vs 1.35). Gamma matters when the bank is under-resolved and stops
mattering when it is not — so `2x` beating the derived value on
`greenwoodfilters` (20.6 vs 54.4) is the *same* effect seen where the tfr is
known-correct, not evidence that the derived value is wrong. That is the closest
thing to validation available for a designer the reference gives nothing for.

**Fixed while doing this:** `tfr` came out `nan` on exactly the DC and Nyquist
channels of `audfilters` and `greenwoodfilters`, whose complements carry their
bandwidth in `fsupp_dc`/`fsupp_nyq` and store `0` in `fsupp`. `sqrt(info["tfr"])`
would have poisoned every coefficient of the magnitude path. All four designers
now return finite `tfr` on every channel.

**What none of this licenses:** any claim that magnitude-only gradient
estimation is intrinsically limited. Exactly one algorithm was tested, and two
faithful implementations of one algorithm agreeing is evidence about the port,
not about the method class.


### Found by the comparative benchmark

A task-by-task benchmark against eleven other time-frequency libraries
(research paper W52, run at commit `4d6b2a8`) graded every result against an
independent reference, and profiling the slow rows turned up the following.
Four were silently wrong numbers; `tests/regressions/test_benchmark_findings.py`
and its `_torch` companion fail on `4d6b2a8` and pass now.

- **`filterbankreassign` moved energy to about twice its frequency** (both
  backends). `filterbankphasegrad` returns the *absolute* instantaneous
  frequency (2 = fs); LTFAT's kernel expects the deviation from the channel
  centre, and the port added the centre on top. On `audfilters(16000, 8000)`
  a 440 Hz tone was reassigned to the 926 Hz channel, 2500 Hz to 5007 Hz and
  6000 Hz to Nyquist. Each now lands in its own channel with 99.4-99.8 % of
  the energy.

- **`filterbanksynchrosqueeze` moved coefficients in time, not frequency.** It
  zeroed the instantaneous frequency and kept the group delay, the opposite
  of synchrosqueezing. It now zeroes the group delay. On a bank with every
  hop 1, the energy at each instant is preserved to 1e-16 (it was off by
  39 %). **Behavioural change:** same call, different (correct) output.

- **Channel centres for reassignment.** When computed from the filters they
  were the arithmetic mean of the DFT frequency over [0, 2), which puts the
  DC complement, whose support wraps around 0, at Nyquist; an 8 Hz tone kept
  73 % of its energy in the DC channel and now keeps 95 %. They are now the
  circular mean weighted by `|H|`, as LTFAT's `cent_freqs` computes it. And
  passing the filter cell in place of `fc` with pre-computed gradients
  silently used M evenly spaced frequencies; it now uses the filters, at the
  length the subbands and hops imply, and gives the signal path's result.

- **`cqtfilters(sampling='fractional')` was not painless.** Its Nyquist
  complement had 999 non-zero bins on a decimated length of 998, and the
  bank reconstructed to 1.4e-4 (fs = 22050, Ls = 65536, 24 bins per octave)
  or 1.6e-5 (16000, 16000, 12) instead of 1e-16. Fractional banks from
  `cqtfilters`, `audfilters` and `greenwoodfilters` now fit every channel's
  decimated length to its non-zero support, rescaling the response so the
  frame operator is unchanged (`filters/_painless.py`). Both settings
  reconstruct to 6e-16.

- **The painless check had one bin of slack**, on the *stored* filter length,
  which is exactly what let the case above through without a warning. It
  now compares the non-zero support with `L/a`, with no slack, in
  `filterbankdual`/`filterbanktight` and in `filterbankwin`'s
  `info["ispainless"]`. Stored end bins that are exact zeros still count as
  painless, so no default bank warns.

- **`audfilters` oversampled its DC and Nyquist complements** 5-24x (2592
  coefficients for 109 non-zero bins at fs = 16000, Ls = 4096). Their hops
  were derived from the whole bank's bandwidth; they now come from the
  complements' own support, plus two bins of slack for the window rounding.
  **Behavioural change:** over 40 default-sampling settings (five sampling
  rates, four signal lengths, ERB and mel) the coefficient count falls by
  17-25 % (at fs = 22050, Ls = 65536 the ERB bank goes from 174,076 to
  132,388 coefficients, redundancy 2.10 to 1.60), `a[0]` and `a[-1]`
  change, and the transform length `L`, a multiple of the hops, can change
  too (fs = 8000, Ls = 65536, ERB: 67392 to 72576). A 360-setting scan
  (adding Bark, `redmul`, `M` and fractional sampling) finds no channel over
  its painless limit, and the round trips measured are at 5e-16 to 7e-16.

- **`gabframebounds(g, a, M, L)` was 300x slower than it needed to be.** A
  window zero-padded to `L` was sent down the factorised path whatever its
  support: 152 ms for a 1024-sample Hann window at a = 256, M = 1024,
  L = 2**16, where the operator is diagonal and takes 0.5 ms. The numbers
  were always right; an even window whose middle sample `middlepad` splits
  (support M + 1) correctly stays on the general path. `gabframediag`'s
  accumulation is vectorised as well.

- **`reassigned_spectrogram`** (both backends): `instfreq_deviation` was an
  unweighted mean of the absolute frequency, too small by a factor of pi; it
  is now the energy-weighted
  mean instantaneous frequency minus the channel centre, in Hz (for a
  1000 Hz tone in the 1058 Hz channel: -57.8 Hz, was +257.6). The torch
  version also had the instantaneous frequency and the group delay swapped,
  and replaced any failure of `filterbankphasegrad` with zeros; it now
  matches NumPy to 1e-11 and lets errors through.

- **`waveletfilters` sized its lowpass and Nyquist channels by the wrong
  quantity.** The painless cap of a lowpass channel divided `L` by its
  `aprecise` -- a hop, not a width -- so it came out at 1 or close to it;
  the single DC complement's `aprecise` was itself a mis-port
  (`0.2 * s[3] * Ls`, where LTFAT has the hop `2 * s(4) / 0.2`). The Nyquist
  complement inherited the smallest wavelet hop. On the default bank at
  fs = 22050, Ls = 65536 the DC channel had 124,416 coefficients for 1343
  non-zero bins and the Nyquist channel 62,208 for 3: 16 % of all
  coefficients. The caps now use the lowpass channels' widths, and both
  complements get the largest painless hop their own support allows, with
  the response rescaled so the frame operator does not change (the frame
  bounds are identical to the last digit in every mode checked).
  **Behavioural change:** over 576 settings (four sampling modes, both
  lowpass layouts, real and two-sided, two voice counts, two `redmul`)
  no coefficient count grows; the median falls 25-27 % for real
  `regsampling` and `fractional` banks (default bank: 1,197,426 to
  1,012,341, redundancy 9.6 to 8.1),
  `lowpass='repeat'` banks by about 21 % (their lowpass channels were
  sampled 47x too finely), and `sampling='uniform'` banks by half (the
  shared hop was held at 1 by the DC cap). With `painless=False` the DC hop
  had been 384, the bank's worst violation (`aW/L = 22.8`); it is now 16.

- **Painless means no aliasing, not a bin count.** What decides whether a
  channel is painless is whether two bins `N = L/a` apart are both
  non-negligible (the frame operator's off-diagonal terms are their
  products), and `filters/_painless.aliasing` now measures exactly that;
  the painless check in `filterbankdual`/`filterbanktight`,
  `filterbankwin`'s `info["ispainless"]` and the designers' repairs all use
  it. Counting non-zero bins, as the check has since 5b5de49, cannot tell a
  Nyquist complement one live bin too wide (1.4e-4) from a two-sided
  wavelet whose stored response runs past `N` on tails of 1e-11 of its peak
  (exact). Two-sided wavelet banks had both problems: `filterbankdual`
  warned on 50 of 64 settings, most of them spuriously, and the
  `fractional` ones at fs = 22050, Ls = 1024 reconstructed to 8.5e-5 to
  7.9e-4. All 64 are now exact (5.2e-16) without a warning, with about 10 %
  fewer coefficients in the `regsampling` and `fractional` modes.

- **The reassignment kernel is vectorised.** It was a line-by-line port of
  LTFAT's MATLAB loop: for every coefficient, a Python walk along the
  channels to the one nearest its instantaneous frequency. On an ascending
  grid of centres that walk is a binary search plus one comparison, and
  `_reassign_targets` now does it for all coefficients at once, keeping
  the loop's wrap-around, tie-breaking and fall-backs; the loop remains
  for unordered centres. The result is bit-identical to the loop, `repos`
  order included, on every bank tested (auditory, constant-Q, Gabor,
  wavelet, with NaN gradients), in both backends, and torch gradients
  match. `filterbankreassign` on the benchmark's three-component mix:
  4.1 s to 0.12 s on a 513-channel Gabor bank, 0.82 s to 0.05 s on the
  ERB bank. (The corrected kernel had become 7x slower than the defective
  one there, because a correct walk often goes the long way round.)
  **Behavioural change, torch only:** centre frequencies are now wrapped
  with `mod` in float64, as in NumPy and LTFAT, instead of `fmod` in
  float32.

- **Complement responses are cached.** A DC or Nyquist complement is the
  gap left by the whole inner bank, and every evaluation summed that bank
  again; the designers evaluate each complement several times at one
  length (hop fitting, painless checks, `prepare_filters`). Each
  complement now keeps its last few responses, keyed by the length and by
  the inner filters and hops it was computed from, so a later rescaling
  still takes effect. Design plus dual at fs = 22050, Ls = 65536: wavelets
  4.8 s to 1.2 s, 24-bin constant-Q 3.6 s to 1.2 s, ERB 0.27 s to 0.13 s;
  the filters and duals are bit-identical over 84 designer settings. The
  cache also removes most of the cost of the README's quick-start path,
  which passes unprepared filters to `filterbank()` and so re-evaluates
  them on every call: 8.8–155x slower than filters prepared once by
  `filterbankwin()` at 4d6b2a8, 1.2–1.3x now (W52's constant-Q and
  auditory banks).

Two existing tests encoded properties of the old `audfilters` hops and were
adjusted, not loosened: the `filterbankconstphase` seed test now looks for a
difference in any channel (channel 0, now 16 coefficients all above
threshold, legitimately draws no random phase), and the `analyze_filterbank`
length test no longer materialises the frame operator at L = 512, which is
not a multiple of that bank's hops and only ran while channel 0's hop was 12.
The synchrosqueezing property test passed centre frequencies in Hz where the
function takes them normalised; it now normalises them.


### The benchmark's open items, and three pinned ones, closed

Five things W52 measured and left open, and three reporting defects the
coverage pass pinned rather than fixed. PGHI's pure-Python heap integration
(49x tifresi's numba) is still open.

- **`gabfilters` is exact.** Its filters are uniform but not painless at the
  default lattice (support M bins against L/a), so the closed-form dual was
  an approximation: round trip 4.9e-4 with a Hann window, 0.23 with a
  Gaussian. `filterbankdual`, `filterbanktight` and `filterbankbounds` now
  treat any uniform bank that is not painless as LTFAT's
  `filterbank(real)dual/tight/bounds` do: the frame operator splits into
  `L/a` blocks of `a x a` over the bins `w - jN`, each inverted (or its
  inverse square root taken, or its eigenvalues read) exactly, with the
  real-signal mirror folded in for `real=True`. Round trips 5.9e-16 (Hann)
  and 7.7e-16 (Gauss), tight frames 3.6e-15, bounds equal to the SVD's.
  The blocks are sparse and are accumulated from the non-zero bins alone:
  3 s for the dual of the benchmark's 513-channel bank, 6 s for the tight
  frame, 2.6 s for the bounds. The exact dual is wider than the
  approximation (4817 bins per channel against 1024, down to 1e-16 of its
  peak), so `ifilterbank` with it costs 73 ms on that bank against 30 ms:
  exactness makes each GLA iteration slower. Uniform FIR banks get their
  exact dual the same way, and a uniform bank that is not a frame (a
  single-sided bank with `real=False`) gets a pseudo-inverse, as in LTFAT,
  instead of an error, eigenvalues below 1e-10 of the frame operator's scale
  counting as zero: kept, the 1e-17 tails such a bank has at negative
  frequencies made its synthesis followed by analysis wrong by 31 % where
  it should be a projection. `gabfilters` no longer warns. **Behavioural change:** the dual,
  tight frame and bounds of every uniform non-painless bank change (the
  bounds of the default `gabfilters` bank were those of the diagonal
  approximation, kappa 1.0001 against the exact 1.0222 on the test bank).

- **The canonical dual is cached**, as are LEGLA's kernels. Both are keyed by
  the content of the evaluated filters (a bank changed in place, or rebuilt
  with equal content, is looked up correctly) and returned as copies. `gla`
  and `legla` had recomputed the dual on every call (675 ms per call for the
  benchmark's bank, before the exact dual made it 3 s); a cached one takes
  35 ms, and a repeated `legla` on the default ERB bank goes from 6.9 s to
  0.1 s.

- **`cool_frames.gabor` has LTFAT's short-window algorithm.** `dgt`, `idgt`,
  `dgtreal` and `idgtreal` use the filter-bank DGT (`comp_dgt_fb` /
  `comp_idgt_fb`) whenever the window's support is shorter than the signal,
  as LTFAT does, and the long-window factorisation only otherwise:
  analysis plus synthesis at 65536 / 1024 / 256 from 121 ms to 7-14 ms
  (ltfatpy 3.0 ms), identical to the factorisation to 1e-16 over 300 random
  lattices and to LTFAT in Octave. `gabdual` and `gabtight` of a painless
  window are now `g / d` and `g / sqrt(d)` exactly, zero where `g` is, which
  keeps a dual computed at length `L` on the fast path.

- **RTISI-LA is PHASERET's algorithm.** `rtisila` was not RTISI-LA. Every
  update of every frame re-synthesised and re-analysed the whole signal,
  future frames included with zero phase (so it was not causal): about a
  minute and an MR-SC of -8.7 dB on W52's 3 s excerpt. (W52's run at
  `7e0cb6e` recorded it as not finishing that excerpt in 300 s; that was
  the benchmark's timeout helper, which deadlocked on the returned signal,
  not `rtisila`.) Frames were grouped by the
  numerator of a fractional hop, `lertisila` used full transforms instead
  of Le Roux's kernel and `gsrtisila` had none of Gnann and Spiertz's
  windows. The family is rewritten:
  - `rtisila(s, g, a, M)`, `gsrtisila(...)` and `lertisila(...)` with a
    window run line-by-line ports of PHASERET's algorithms, with Zhu's and
    Gnann and Spiertz's windows and Le Roux's kernels, checked against
    PHASERET in Octave (`tests/phaseret_reference/`): the benchmark's
    excerpt in 0.3 s. Where PHASERET's MATLAB fallback and its C library
    differ, the C library is followed.
  - With a filter bank the same schedule runs over frames of `frame_hop`
    samples, the partial reconstruction held as its spectrum and updated
    and re-analysed exactly, and the newest frame analysed with Zhu's
    windows built from the bank's atoms; on a bank that is a Gabor frame
    this reproduces PHASERET. The benchmark's 513-channel bank takes about
    a minute, as long as the old code, at -16.0 dB on that excerpt
    (-16.5 dB with the window; 6 ms an update, most of it the exact dual's
    4800 bins per channel). `lookahead` defaults to PHASERET's
    `ceil(M/a) - 1` with the window length replaced by the longest atom's
    duration (DC and Nyquist complements left out); `frame_hop` to the
    bank's hop.
  - The torch functions run the NumPy implementation.
  **Behavioural change:** different (better) results, `startphase`
  defaulting to PHASERET's (the newest frame starts empty), and
  `lookahead`'s default derived from the bank rather than 2.

- **`relres` of the RTISI-LA family is the consistency**
  `|| |A f| - s || / ||s||` of the returned signal; it was zero by
  construction. (PHASERET's own `rtisila` and `gsrtisila` take the norm of
  the complex difference, a phase measure.) `niter` is the number of updates
  a frame receives, `maxit * (lookahead + 1)`; it counted time instants.

- **`findbestgauss` exists, and is now ported.** It is a local function in
  PHASERET's `pghi_findgamma.m`. The port built its candidate Gaussians as
  `ah**pi` at the measured half-width instead of `ah`, and skipped cutting
  the window to its width at 1e-10 of the peak, so the search pinned at the
  top of its range and came out 7-45 % above the table. It now gives
  PHASERET's constants (to 1e-15, with LTFAT's windows) and converges to the
  table (0.1-0.2 % at 1024 taps). A numeric window with a different `gl` is
  refused.

- **`wpghi_findgamma` converts a time-frequency ratio**: with `tfr` (a
  scalar, one per channel, or a callable of `L`) and `L` it returns
  `gamma = tfr * L`, PHASERET's conversion for `{'gauss', tfr}`. It used to
  accept `tfr` and ignore it.

Found along the way and recorded as open in `DEFECT_REGISTER.md`: `firwin`
keeps the sample at `+-gl/2` of an even-length window whose edge is not
zero (Hamming, Blackman2, Nuttall01), where LTFAT 2.6 sets it to zero, and
`middlepad` splits that sample when extending, where LTFAT's `fir2long` does
not.

### PGHI's heap takes the loudest path to each coefficient

W52's PGHI row lost 0.3 dB per signal to tifresi's numba PGHI on the same
magnitudes, and the gradient estimate was not why: cool-frames' and tifresi's
agree to 1e-3 relative once the conventions are lined up (cool-frames'
`tgrad` is the absolute instantaneous frequency in normalised units,
tifresi's the deviation from the bin centre in LTFAT's), and feeding either
estimate to either integrator leaves each integrator's own result unchanged.
The heap was why. Its entries were `(-magnitude, index, phase)` tuples, so
when several neighbours proposed a phase for the same coefficient -- the
normal case -- Python's tuple comparison fell through to the proposed
*phase*, and the numerically smallest one won. That is an artefact of tuple
ordering, not a criterion: LTFAT's C heap pops same-key entries in insertion
order, so there the loudest source wins.

The key is now `(-magnitude of the target, -magnitude of the source, push
counter)`: the loudest coefficient is still integrated first, among the
proposals for one coefficient the one integrated from the loudest neighbour
wins -- the argument PGHI rests on, since a trapezoidal step is only as good
as the gradient estimates at its ends -- and equal keys keep insertion order,
so the result never depends on how two floats happen to compare.

**Behavioural change:** different (better) phase from every PGHI caller,
Gabor and filterbank alike. On W52's fifteen signals the reconstruction
improves on thirteen: median MR-SC -17.6 → -18.4 dB, and against tifresi's
PGHI, signal by signal, from 0.3 dB behind to 0.25 dB ahead; clicks gain
3.7 dB, vibrato loses 1.7 dB. The fixture in the tests goes from -22.7 to
-24.8 dB.

### Filter windows: where the window goes, and which windows exist

Found while answering which window the ERB bank uses (`DEFECT_REGISTER.md`,
W1-W7). **The default banks are unchanged** -- every `audfilters` and
`cqtfilters` call with the Hann window builds bit-identical filters.

- **Behavioural change:** `blfilter` responses are now centred on `fc`, as
  LTFAT's are; they ran one-sidedly from `fc` upwards for every LTFAT window.
  `pedantic=True` now moves the window by the sub-bin remainder of `fc`
  (it applied a linear phase).
- **Behavioural change:** `audfilters` and `cqtfilters` with any window but
  the Hann now centre it on `fc` (its peak sat at the lower edge of the
  support).
- **Behavioural change:** `freqfilter` builds LTFAT's frequency responses
  for `'gauss'`, `'butterworth'`, `'roex'` and `'gammatone'` from `freqwin`,
  with the second argument their -6 dB bandwidth; other names still go
  through `blfilter`.
- **Behavioural change:** `firwin`/`firwin_eval` `'gauss'` and
  `'butterworth'` now peak at index 0 like every other window, and
  `'truncgauss'` is LTFAT's (with its percentage suffix, `'truncgauss20'`);
  `pghi_findgamma` of it now agrees with the Cg it tabulates for that name.
- **Breaking:** `firwin('gammatone')` and `firwin('roex')` raise
  `ValueError` -- they were not window shapes (a causal envelope with a
  spurious first sample, and a Gaussian) -- as does
  `audfilters(window='gammatone')`, which built filters 3750 times too wide.
  Use `freqwin` for frequency responses and `gammatonefir` for impulse
  responses.
- `freqwin` orders an even length's middle bin as LTFAT does (-L/2) and
  takes `shift`; `firwin` takes `shift`.
- The `audfilters` docstring no longer calls its filters gammatone filters.

### `gabfilters` is the DGT at every length

Found while sketching a 24 kHz filterbank for an LRAC 2.0 codec
(`DEFECT_REGISTER.md`, G1-G3): `gabfilters` on a 6 s excerpt was not a frame.

- **Behavioural change:** `gabfilters` (with `windowaxis='time'`, the default)
  stores the whole L-point transform of its window in every channel, as
  LTFAT's `gabfilters.m` does. It kept M bins -- M^2/L channel spacings -- so
  it drifted from `dgtreal` as L grew and was not a frame beyond L of about
  M^2: magnitude error 1.5e-3 at M = 480, L = 24000; 0.29 at L = 144000, with
  bounds (2.53, 3.84) for a frame whose bounds are (4, 4). It now equals
  `dgtreal` in the time-invariant convention at every L. Analysis and
  synthesis touch all L bins of every channel, as LTFAT's do; for long
  signals `cool_frames.gabor.dgtreal` is the fast path. (Superseded below:
  an unedited bank is now analysed and synthesised through the DGT.)
- **Supersedes the `gabfilters` rule** under "Frame admissibility is now
  predictable in closed form" above: "frame iff L/M <= M" described the
  truncated bank, not the Gabor frame. `info["admissible"]` is now exact
  and read in time. A window of at most M samples makes the frame operator
  diagonal, so the bank is a frame iff the a-periodisation of |g|^2 has no
  zero, and kappa is its max over its min. A window array shorter than M now
  gets a verdict too. `windowaxis='freq'` is unchanged and still reports
  none. `info["fsupp*"]` report the whole band.
- **Behavioural change:** `filterbank` and `ifilterbank`, in both backends,
  and the RTISI-LA engine now apply a full-length response stored with a
  non-zero `foff` at `foff`, where `filter_freqresp` always placed it. They
  used to apply it at DC. No designer produced such a response before, so
  the defect only showed once `gabfilters` did. Such a response now goes
  through the band-limited kernels, which cost no copy of it.
- **A `gabfilters` bank uses the Gabor closed forms.** Its canonical dual and
  tight frames are Gabor banks of `gabdual`'s and `gabtight`'s windows, and
  its bounds are `gabframebounds`'. With all L bins per channel, the generic
  construction ran out of 7 GB at the comparative benchmark's bank (Hann
  1024/256, L = 65536); the closed forms take 0.01 s and agree with it to
  1e-12. **Behavioural change:** the channels of a `gabfilters` bank, and of
  its dual and tight frames, share one read-only response (the edges
  another), so the bank costs 2L complex values instead of M2*L, and writing
  into a channel's `H` raises instead of silently changing every channel.
  Copy the array to edit it; a bank with a replaced response is no longer
  treated as a Gabor bank and takes the generic path, and so does a Gabor
  system that is not a frame, which keeps its pseudo-inverse dual.
- Results computed with `gabfilters` change wherever L is not small against
  M^2: by 3e-5 at L = M^2/48, 1.5e-3 at M^2/9.6 and 3.6e-2 at M^2/3.2.
- **A `gabfilters` bank is analysed and synthesised through the DGT.** With
  all L bins per channel, `filterbank` took 350 ms and `ifilterbank` 1.2 s
  on the comparative benchmark's bank (Hann 1024/256, L = 65536), and 32
  fast Griffin--Lim iterations 53 s (3.3 s on the truncated bank). Channel
  k of an unedited bank is row k of `dgt` in the time-invariant phase
  convention, scaled as the bank scales it, and its synthesis is the
  adjoint, so `filterbank`, `ifilterbank`, `filterbankiter` and
  `ifilterbankiter` now take `dgt`/`dgtreal` and `idgt` for it: 9 ms and
  17 ms, and 1.2 s for the 32 iterations. They agree with the generic
  kernels to 1e-12 (`tests/regressions/test_gabor_fast_path_2026_09_28.py`).
  A bank whose responses were replaced is not recognised and takes the
  generic kernels, as for the closed forms above. `ifilterbank` no longer
  measures such a bank's filters on every call for its real/two-sided
  check (300 ms): the bank records which it is.
- **RTISI-LA's filter-bank form works on a Gabor bank in time.** Its
  engine updates the partial reconstruction through each channel's stored
  bins, so with all L bins per channel an update of the comparative
  benchmark's bank (513 channels, L = 65536) cost 70 million products, and
  one 3 s excerpt several minutes (41 s on the truncated bank). For an
  unedited Gabor bank with its Gabor dual it now keeps the reconstruction in
  time and analyses and synthesises a frame as a windowed FFT and its
  adjoint: 10 s for that excerpt, equal to the spectral engine to 1e-12
  (`DEFECT_REGISTER.md` P2).
- **`filterbankphasegrad` takes a Gabor bank's derivative coefficients
  through the DGT.** Its time- and frequency-weighted banks are evaluated
  from callables, one L-point FFT pair per channel, and applied with the
  generic kernels: 3.5 s for the comparative benchmark's bank at L = 65536
  (its reassignment row took 2.4 s, 120 ms on the truncated bank). Channel
  k of an unedited Gabor bank stores one response G scaled by s_k, so the
  frequency-weighted bank is a Gabor bank of one window and the
  time-derivative bank is the channel's centre frequency times the bank plus
  a Gabor bank of one window: 0.24 s, equal to the derivative banks to 1e-11
  (`DEFECT_REGISTER.md` P3). `filterbankphasederiv`'s second derivatives
  still take the generic banks.
- **Behavioural change: the Gabor module extends a short window as LTFAT
  2.6's `fir2long` does** (`DEFECT_REGISTER.md` G11). `dgt`, `idgt`,
  `dgtreal`, `idgtreal`, `gabdual`, `gabtight`, `gabframebounds` and
  `gabframediag` extended a window with the whole-point `middlepad`, which
  splits sample gl/2 of an even-length window between times +gl/2 and
  -gl/2; LTFAT 2.6's `fir2long` (the half-point `middlepad` for even
  lengths) puts it at -gl/2, as its filter-bank DGT does and as
  `gabfilters` did. Since the Gabor closed forms above, a `gabfilters` bank
  with such a window had a dual computed for another window: round trip
  3.1e-5 for Gauss 1024/256 at L = 65536, 7e-4 for Hamming 16/4 (exact
  at the polyphase construction before), and a condition number of 1.0040
  for a frame whose kappa is 1.0000. Every window whose middle sample is zero --
  every `firwin` window but Hamming, Nuttall01 and Blackman2 at even
  length, and every odd-length window -- gives bit-identical results.
  `gabdual` and `gabtight` return the FIR dual and tight windows of an
  even-length window with a non-zero middle sample, which they refused
  (it exists: LTFAT returns it).

### Frame verdicts and bounds for banks that are not painless

Found while re-checking the admissibility verdicts after the `gabfilters` fix
(`DEFECT_REGISTER.md`, G6-G10).

- **Behavioural change:** `info["admissible"]` is `None` (no verdict) for a
  bank with an aliasing channel where the covering test found no hole. The
  covering theorem proves a frame only for a painless bank:
  `waveletfilters(16000, 512, painless=False, fmax=4000, highpass='auto')`
  covers every bin and was reported a frame; its lower bound is 0. A "not a
  frame" verdict still stands. Every designer now publishes
  `info["painless"]`; `redmul < 1` gives a non-painless bank in all of them.
- **Behavioural change:** `filterbankbounds` is exact for every bank. A
  non-uniform bank that is not painless used to get the painless formula
  silently -- `(0.98, 3.73)` on that bank instead of `(0, 21.2)`. It now
  solves the bank's frame operator in the DFT domain, which is sparse (two
  bins are coupled only through a channel that aliases them), block by
  block. It agrees with `filterbankbounds_svd` to 1e-8 in kappa and takes
  0.2 s at L = 5184; at L = 62208 to 82944, where the SVD cannot run, 5 to
  46 s. Painless and uniform banks are unchanged.
- **Behavioural change:** every designer's bank is painless as built
  (`DEFECT_REGISTER.md` G8). Measured on the 11,112 default configurations of W03's sweep,
  1197 `audfilters`, `greenwoodfilters` and `cqtfilters` banks had a channel
  over its painless limit -- mostly a DC or Nyquist complement one bin too
  wide -- and the 477 of them that `audfilters(scale='greenwood')` (below)
  does not account for reconstructed with the canonical dual to a median of
  3.8e-3, up to 0.18. The
  repair `waveletfilters` applied, now `_painless.repair_painless_hops`,
  runs on every integer-hop bank: the channel gets the largest hop dividing
  L at which it is painless, and its response is rescaled so that the frame
  response, bounds and dual do not change. Those banks now have a few more
  coefficients in the repaired channel; every other bank is bit-identical.
- **Breaking:** `audfilters(scale='greenwood')` uses `greenwoodfilters`'
  defaults (spacing 0.02 and bwmul 0.02 of the cochlea) instead of ERB's
  1 and 1, which put fmin at 20.7 kHz (G9). `audfilters` raises when fmin
  is not below fmax.
- An empty channel (a wavelet narrower than one bin, truncated away) has an
  empty dual instead of making `filterbankdual` raise a misleading FIR
  error; `waveletfilters` warns about it and lists it in
  `info["empty_channels"]`. `ifilterbank`'s real/two-sided check ignores
  empty and mirror-symmetric (DC and Nyquist complement) channels, which
  made very sparse banks warn while reconstructing exactly (G10).
- `warpedfilters` caches each channel's response per length. The painless
  repair and the verdict read every channel at design time, and each read
  called the user's warp at every bin again: a 16-bank sweep took 12.6 s,
  and takes 4.0 s with the cache (11.7 s before the repair existed). The
  other designers' banks now evaluate their DC and Nyquist complements at
  design time rather than at the first analysis; the total is unchanged.
- `filterbankresponse` works a block of 65,536 bins at a time instead of on
  the whole (L, M) matrix of `filterbankfreqz`, with the same result to the
  last bit. The DC and Nyquist complements compute it for their inner bank,
  and since they are built at design time a 32 s, 12-bin `cqtfilters` bank
  took 1.49 GB to design (0.06 GB before, when nothing was evaluated until
  the first analysis, which then took the same memory).

### `waveletfilters(redtar=...)` in the fractional modes

Found while matching the redundancy of four frame families for an
oracle-separability study (`DEFECT_REGISTER.md`, G12).

- `redtar` with `sampling='fractional'` or `'fractionaluniform'` raised
  `ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0`
  for every input. Those modes carry the hops as the (M, 2) array [Ls, N];
  the `redtar` branch scaled that array, numerator and denominator alike,
  and then read its 2M entries as M hops. It now scales the effective hops
  and keeps them rational, so the target is met as closely as N allows
  (`waveletfilters(16000, 32000, fmin=50, bins=24, sampling='fractional',
  redtar=4)`: real redundancy 4.14, the excess being the Nyquist complement
  appended afterwards). `regsampling` and `uniform` are bit-identical.
  Note that a low `redtar` on a Cauchy bank is not painless (the same call
  reports `painless_ratio` 7.7); the bank is reported as such, as before.

### With `M` given, `audfilters` and `greenwoodfilters` build M channels

- **Behavioural change:** with `M` given, the channel count came from
  floor(span / spacing) + 1 with spacing = span / (M - 1), and in floating
  point the ratio can land a hair below M - 1: about 5 % of calls built
  M - 1 inner channels and stopped one spacing short of fmax
  (`audfilters(16000, 4096, fmin=100, fmax=6000, M=50)` built 49). The ratio
  now gets a relative tolerance of 1e-9 before floor(). Banks designed
  without `M` are unchanged (`DEFECT_REGISTER.md` H1).

### `filterbankconstphase` against LTFAT's own options

Found while checking cool-frames' PGHI against LTFAT's `filterbankconstphase`
line by line (2026-09-25). Regression tests:
`tests/regressions/test_ltfat_constphase_options.py`, which fail on `53bb8d2`;
the measurement script is `tests/crosslang/constphase_options_study.py`.

**New options with LTFAT's defaults: `scaling='natural'`,
`phasemagrel='gabor'`, `gderivweight=0.5`.** The magnitude path hard-coded the
equivalent of LTFAT's `'peakscaling'` and `'wavelet'` and offered no choice.
Both now act on the magnitude-only gradient estimate, as in LTFAT. Over five
banks and ten signals (seven of LTFAT's test signals and three others,
fs = 16 kHz) LTFAT's defaults improve spectral convergence on 28 of 50 pairs
and cost at most 0.28 dB on 9; on `waveletfilters` by 2.0 dB on average and up
to 4.1 dB. LTFAT also orders its heap by the scaled magnitudes; that was worse
on 28 of the 50 pairs with exact gradients and no better on average with
estimated ones, so the heap keeps the magnitudes as given.
**Behavioural change** on the magnitude path; pass
`scaling='peak', phasemagrel='wavelet'` for the old estimate.

**Fixed: the heap ignored `tol`.** It integrated through the coefficients below
the threshold and randomised them only afterwards, so an island cut off from
the seed by the noise floor was entered at its quietest edge along a path
through noise. Below-`tol` coefficients are now closed and every island is
seeded at its own loudest coefficient (LTFAT's `comp_filterbankheapint`). A
descending sequence of thresholds runs LTFAT's multi-pass
(`comp_filterbankmaskedheapint`); its default `[1e-1, 1e-10]` is available but
not the default, since it lost to a single `1e-6` on 20 of the 50 pairs, by up
to 7.3 dB, and won on 9, by up to 2.9 dB. `heap_pghi` takes `known` and
`known_phase` for the continuation.

**Fixed: fractional hops were truncated to their numerator** on both paths and
in `comp_filterbankneighbors` (a hop of 16000/55 became 16000). Magnitude-path
PGHI on `audfilters(sampling='fractional')` scored -4.8 dB on white noise
where the same bank with integer hops scored -9.7 dB; the two now score -10.1
and -10.1 dB.

**Fixed: `waveletfilters` appended a second Nyquist channel.** With the top
wavelet already centred at Nyquist -- the default, since `fmax` defaults to
fs/2 -- the Nyquist complement was still added, a few bins wide and at the
same centre frequency. The magnitude estimator divides by the centre-frequency
gap between adjacent channels, so that pair was NaN and the heap spread it into
8-52 % of the phases in the five configurations measured. The complement is
now added only when the top wavelet lies below Nyquist (the admissibility
predictor treats a top wavelet at Nyquist as the edge channel), and both
estimators leave out a side whose gap is zero.

**Fixed: `waveletfilters` did not stamp the sampling rate on its filters**, and
the signal path of `filterbankconstphase` read `fs` from the first filter alone.
The wavelets carried none and the complements the normalised 2.0 of their
construction, so every centre frequency was taken at thousands of times its
value: PGHI with exact gradients scored -4 dB on a wavelet bank where the
magnitude path reached -30 dB (now -32 dB). Every filter carries fs in Hz; the
signal path uses an explicit `fs` first, then the filters' own, which must
agree.

**The torch magnitude estimator is vectorised.** It looped over coefficients in
Python: 1.4 s against 5 ms on a 4000-sample ERB bank, and the W22 paper
measured 14.6 s against 0.17 s per training step. The new form is
equal to the NumPy estimator to rounding in float64 (the loop differed by up to
5e-10) and differentiable; its neighbour positions are float64, exact beyond
the 2**24 samples float32 holds.

**Fixed: `waveletfilters` had no time-frequency ratio for Morlet and spline
wavelets.** Each channel's `tfr` comes from an equivalent Cauchy order, which
LTFAT finds with `wpghi_findalpha` for every wavelet but the Cauchy one; the
port left it undefined, so `info["tfr"]` was 0 on every channel of a
`'morlet'`, `'fbsp'`, `'analyticsp'` or `'cplxsp'` bank and 80-94 % of the
magnitude-path phases were NaN. The search is ported; it matches a brute-force
bandwidth match to 5e-5 (Morlet, B-spline). Magnitude-path PGHI on these
banks now reaches -19 to -29 dB on two speech signals, and scaling the `tfr`
by 1/2 or 2 costs 3-12 dB there, so the value is where it should be. `'cauchy'` and `'morse'` keep `alpha`: in LTFAT's parametrisation a Morse
wavelet's time-bandwidth product `(alpha - 1)/2` does not depend on `gamma`
(LTFAT's `'morse'` branch passes the order where `wpghi_findalpha` expects
alpha). That is also why LTFAT's unqualified `'cauchy'`, which is a Morse
wavelet with `gamma = 3` whatever its documentation says, still gets the right
`tfr`.

**CI lint was red at `53bb8d2`** (an unsorted import in
`test_benchmark_findings.py`, two files not formatted); fixed.

### `framemuleigs` with complex symbols

- With a complex symbol or unequal frames at `L > 200`, the iterative solver
  handed complex vectors to a multiplier that takes the real part of its
  result, so the operator was not linear and the eigenvalues were wrong: 1.830
  instead of 1.728 for the leading one of an ERB bank at L = 864. The torch
  version returned the eigenvalues of the symmetric part, at every length.
  Both now agree with the full matrix. A symbol that is complex by type only
  counts as real (`DEFECT_REGISTER.md` R1;
  `tests/regressions/test_framemuleigs_2026_12_28.py`).

## 0.1.0

First public release.
