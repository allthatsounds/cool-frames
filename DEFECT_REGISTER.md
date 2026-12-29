# Defect register — cool-frames audit, 2026-08-21

A systematic audit of the four subsystems outside the phase family turned up
**~40 reproduced defects**. Everything below was verified numerically before
being recorded; nothing here is a code-reading guess.

This file tracks what was fixed in v0.2.0 and what is still open, so the
remainder does not have to be rediscovered.

Every defect the audit recorded is now fixed, as are the backend API
divergences found afterwards. The comparative benchmark of 2026-09-19 added
seventeen more, all fixed, and one still open (PGHI's heap integration, a
speed item); both lists are in the section of that name below, with two
LTFAT discrepancies found while fixing them. A comparison of
`filterbankconstphase` with LTFAT's on 2026-09-25 added eight, all fixed. The three reporting defects the
coverage pass pinned rather than fixed are fixed too.

Legend: **FIXED** — corrected and covered by the test suite · **OPEN** — verified,
not yet fixed.

---

## Fixed in v0.2.0

### Silently wrong results

| # | Area | Defect | Was → is |
|---|---|---|---|
| 1 | `filterbanks/_frame.py` | `filterbankdual`/`filterbanktight` returned an **all-zero bank** for any FIR filterbank (the `else` fallback emitted the zero filter), so `ifilterbank` reconstructed exactly `0.0` while `filterbankbounds` still reported a valid frame | silent 100 % error → explicit `ValueError` naming the channel, explaining that a time-limited filter is full-band and so can never satisfy the painless condition, and pointing at `ifilterbankiter`. Since B14 a *uniform* FIR bank gets its exact dual instead (round trip < 1e-13); a non-uniform one is still refused |
| 2 | `filterbanks/_utils.py` | FIR synthesis read the filter `offset` into `skip` and **never used it**, so synthesis was not the adjoint of analysis. The "frame operator" came out non-symmetric (symmetry error 1.33) with negative eigenvalues, and CG diverged (relres 4.6e12) | adjointness error 8e-15; CG on a κ=99 FIR bank now converges to 2e-4 |
| 3 | `filterbanks/_utils.py` | Same block: `np.atleast_2d` turned a 1-D `(N,)` coefficient array into a `(1, N)` **row**, so one scalar was broadcast across every bin | 1-D and 2-D input now agree exactly (was 59.3 apart) |
| 4 | `torch/filterbanks/_core.py` | `ifilterbank` **returned early** whenever any FIR channel was present, discarding every band-limited and full-length channel and skipping the real-mode fold | 125 % error vs NumPy → 5.4e-16 |
| 5 | `torch/core/_core.py` | `comp_ifilterbank_td` used **zero padding** where NumPy uses periodic extension | 31.5 % backend disagreement → 5.7e-16 |
| 6 | `torch/core/_core.py` | `comp_filterbank_td` truncated the convolution to `L` **before** the offset slice, returning too few coefficients for any filter with a non-zero offset (59 vs 64 at a=1) | lengths now match NumPy exactly |
| 7 | `torch/filterbanks/_core.py` | FIR filters were **unusable with a real signal** — `conv1d` rejects mixed real/complex operands, raising `RuntimeError` for every real input | signal promoted to the working complex dtype |
| 8 | `numpy/diagnostics/spectrogram.py` | `reassigned_spectrogram` called `filterbankphasegrad(c, a, fc)` — coefficients as signal, hops as filters, centre frequencies as hops — and unpacked a 4-tuple into two names. A bare `except Exception` swallowed it, so both documented outputs were **identically zero for every input**. The two summaries were also mapped to the wrong names | correct signature, no bare except, real gradients; `tgrad`/`fgrad` mapped the right way round |
| 9 | `numpy/diagnostics/spectrogram.py` | Channel padding used **0.0 dB (magnitude 1.0)**, and `peak_db` was taken over the padded array. On a typical ERB bank ~88 % of the image is padding, so for a quiet input the padding *was* the peak and the dynamic-range window sat ~30 dB too high | padded at the display floor; peak taken over real coefficients only. Scaling the input now shifts the image by a constant, as it must |
| 10 | `numpy/operators/_framemul.py` | `framemuleigs` **silently symmetrised** the operator (`0.5*(mat + mat.T)`, then `eigvalsh`/`eigsh`) regardless of the symbol, so a complex symbol gave a leading eigenvalue 10 % off and reported genuinely complex eigenvalues as real numbers of the wrong sign | self-adjointness detected; general solver used otherwise. Exact (0.0 error) on a complex symbol |
| 11 | `torch/operators/_framemul.py` | Every entry point forced **float32**, so float64 calls matched NumPy only to ~1.8e-07 and `torch.autograd.gradcheck` failed | dtype follows the caller; parity now 5.3e-16, gradients finite |
| 12 | `filters/_gabfilters.py` | Omitted the **1/√2 edge scaling** every other designer applies, so the DC and Nyquist channels were double-counted by the real-mode fold: a 4×-overlap Hann DGT — an exactly tight frame — read κ = 1.667 with a 67 % response spike | κ = 1.000001 |
| 13 | `filters/_gabfilters.py` | A code comment asserted the truncation "enables the painless dual condition". It does not — painlessness needs `M² ≤ 4L`, false for every default lattice — and unlike every other designer no warning was emitted | comment corrected; warns like the others, and points at `ifilterbankiter` (which reconstructs to 7.8e-14 in 3 iterations) |
| 14 | `filters/_filters.py` | `biquadfilter` fell back to `phi = 0.0` / `rho = 0.0` at DC, Nyquist and `r ≤ 0` — the sigmoid's **midpoint**, not its limit. Rebuilding a DC resonator from its own stored ML parameters moved it to fs/4 | logit clamped into the open interval; round trip faithful at all endpoints |
| 15 | `filters/_freqwin.py` | `freqwin('butterworth')` used the half-power convention while `gauss`/`roex`/`gammatone` in the same function solve for `bwrelheight`, making it **14 % too wide** | cutoff rescaled; all four now agree |
| 16 | `torch_additions/recipes/audio_denoising.py` | `denoise` analysed with `g` and synthesised with `filterbanktight(g)` — not a round trip | residual 28.7 (relative) → 1.8e-11 |
| 17 | `filterbanks/_core.py` | The `'pcg'` preconditioner applied a **frequency-domain** diagonal to a **time-domain** residual. Not a preconditioner — it consistently *slowed* convergence (9 → 15 iterations where the correct one takes 4) | applied in the Fourier domain, where the frame operator is actually diagonal |
| 18 | `filterbanks/_core.py` | `ifilterbankiter` reported the residual of the **complex CG iterate** while returning `np.real(x)` — "converged" at 3.2e-07 for a signal whose true residual was 0.226 | measured on the value actually returned |
| 19 | `filterbanks/_utils.py` | `filterbankwin`: `'dual'` ≡ `'realdual'` and `'tight'` ≡ `'realtight'` — all four branches called the same function with the default `real=True`, so the complex variants were **unreachable** | each branch passes the right `real=` |
| 20 | `numpy/operators/_framemul.py` | `framemulinv(maxit=0)` raised `UnboundLocalError` from its own return statement | `k` bound up front |
| 21 | `torch/operators/_framemul.py` | `framemulinv` always reported `'iter': 1` (the loop bound `_k`, the return read `k`) | reports the real count |
| 22 | `numpy/diagnostics/recommend_filterbank.py` | The "CQT bins **from f0**" expression contained no `f0` and evaluated to 12 for every input, making the `f0 > 500` branch dead and a detected f0 *coarser* than the no-f0 default of 48 | resolution derived from the harmonic-spacing argument the comment describes |

### Also fixed

- **mypy**: three errors at the CI-pinned version (1.20.2) — the repo's `main`
  was failing its own gate. One was an inert `# type: ignore` that was not the
  first comment on its line, so it suppressed nothing; the `Optional` is now
  narrowed properly instead.
- **Sphinx**: the docs build is warning-free. `FilterbankRecommendation`
  documented its fields both in an `Attributes` block and as dataclass fields,
  producing a duplicate-object warning for each.
- **torch dtype propagation** (the item left open in the previous pass): a
  float32 input now gives complex64/float32 out, computed in single precision —
  memory exactly halves and accuracy lands at float32 epsilon, not a cosmetic
  cast. See `cool_frames/torch/_dtypes.py`.

---

## Fixed in the second pass

Everything the first pass recorded as open, except where noted.

| # | Area | Defect | Was → is |
|---|---|---|---|
| 23 | `numpy/operators/_framemul.py` | `framemul` applied `np.real(...)` unconditionally, so the operator was only R-linear even with `real=False`, while `framemulappr`'s `real=False` branch models a C-linear generator | symbol 44.5 % off in HS norm → HS round trip 5.1e-15 |
| 24 | `torch/operators/_framemul.py` | `framemulappr` was a different algorithm: built its synthesis matrix by *analysing* with `g_synthesis`, only ever did the diagonal approximation, and never read `real` | HS error 1.033 (worse than a zero symbol) → delegates to the validated NumPy implementation; exact parity, `real`/`method`/`max_gram`/`rcond` all live |
| 25 | `torch/filterbanks/_frame.py` | `filterbankiter` sliced the CG iterate to `Ls`, making the map a projection rather than `F*F` | diverged at relres 399.7 when `Ls < L` → matches NumPy to 5e-16 at both `Ls < L` and `Ls == L` |
| 26 | `torch_additions/recipes/magnitude_to_audio.py` | `reconstruct`'s `'pghi'` and `'spsi'` were both random phase, bitwise identical, both reporting `converged: True`; the GLA calls took the default `real=False` on a single-sided bank | `'spsi'` is now really SPSI, `'legla'` added, `'pghi'` wired to the fixed magnitude path (see J1); the `real=` fix alone moved GLA from −6.0 dB to −31.3 dB and fGLA to −52.8 dB, and `real=` is now derived from the filters rather than hardcoded (J2) |
| 27 | `filters/_warpedfilters_design.py` | `freqrange='complex'` crashed on `regsampling`/`uniform` (`np.vstack` on a 1-D `a`) | all three sampling modes run |
| 28 | `filters/_waveletfilters.py` | `redtar` was inert on every non-uniform mode (`N_new` computed, `N_old` used) and produced `a = 0` on `uniform` | redundancy now responds monotonically on both modes; hops clamped at 1 |
| 29 | `filterbanks/_analysis.py` | `analyze_*` omitted `L` on every internal call, inflating redundancy by `L_actual/L_requested` and firing a false "not painless" note | 3.63 → 2.15 (the true value), note gone |
| 30 | `filterbanks/_analysis.py` | `analyze_coefficients` read a stacked `(N, M)` array as `(M, N)`, computing every per-channel statistic over the wrong axis | M reported as 16 for a 23-channel bank → correct |
| 31 | `filterbanks/_core.py`, torch equivalent | The convention-mismatch detector measured the *reconstructed spectrum*, where single- and two-sided banks overlap (0.383 vs 0.28–1.0), so `audfilters` slipped past and reconstructed with 46 % error in silence | measured on the *filters*, where the families separate 0.007–0.122 vs 0.590–1.000 — a factor-of-five margin |
| 32 | `filterbanks/_frame.py` | `filterbankdual`/`filterbanktight` never checked the painless condition, although `filterbankwin` had always computed `ispainless` and nothing read it | warns, naming the offending channels; silent for banks that do satisfy it |
| 33 | `filterbanks/_frame.py` | `filterbankbounds_svd` returned raw eigenvalue extremes, so `A` could be negative (−9.7e-16), giving "condition numbers" like −3.2e+15 | clamped at 0 |
| 34 | `filters/_gabfilters.py` | `_winwidthatheight` assumed the peak at index 0, but the designers store peak-*centred* responses, so the shape term collapsed to a constant: a Hann, a rect, a triangle and a 3-bin needle all gave `gamma = 11597.8` | rolls the peak to 0 first; needle 4.5 < hann 2834 < rect 11598, and DFT-ordered input is unchanged |
| 35 | `torch/filterbanks/_core.py` | Full-length filters with fractional hops were misclassified (torch tested only `len(H) == L`; NumPy also requires an integer hop) | raised `RuntimeError` → matches NumPy |
| 36 | `filters/_waveletfilters.py` | The `delay` loop stopped at `lp_num`, excluding the appended complement highpass | `[5,5,5,5,5,5,5,0]` → every channel delayed |
| 37 | `filterbanks/_frame.py` | `filterbankfreqz`'s `a` was documented as a parameter and never read | now explicitly optional and documented as ignored |

## Closed after the first pass — the three judgement calls

These were recorded as open (or worked around) in the first v0.2.0 pass and
have since been closed properly. They are kept here because the *reasoning*
matters more than the diffs.

### J1. The PGHI magnitude path — root-caused and fixed

`filterbankconstphase`'s *signal* path was always excellent (consistency
0.0047 on an ERB bank where the zero-phase baseline is 0.385). Its *magnitude*
path returned 0.385 without `sqtfr` and 0.393 with it — at or worse than doing
nothing — so `reconstruct(method='pghi')` was made to raise.

Diagnosis, in the order the evidence arrived:

- Feeding the **true** gradients into the magnitude path's integrator gave
  0.0031–0.0047, matching the signal path → **the heap integrator was never
  broken**.
- A least-squares fit of a single scalar α against the true gradients gave
  residuals of 0.906/0.759 *at every* `tfr` scale → the estimate was
  **shape**-wrong, not scale-wrong.
- Per-channel comparison against a pure tone settled it: the true `tgrad` for a
  440 Hz tone at fs = 4000 is 0.2201 ≈ 440/4000·2, i.e. the **absolute**
  normalised instantaneous frequency, while the estimator was returning values
  around ∓0.002–0.17 — the *deviation* from each channel's centre frequency.

**Root cause:** `comp_filterbankphasegradfrommag` returned the deviation; the
integrator (and `filterbankphasegrad`) use the absolute value. The
centre-frequency term is an order of magnitude larger than the deviation it
was carrying, so omitting it did not degrade the estimate — it replaced it.

Two smaller defects fell out of the same investigation:

- `fc` was being passed in the `fc/fs` convention where the integrator wants
  `fc/fs·2`, a silent factor of two on the estimated gradient.
- Edge channels summed their one available side against a denominator that
  defaulted to `1.0` instead of the frequency spacing, leaving channel 0 and
  channel M−1 both half-scaled and divided by the wrong quantity.

**A correction to an earlier entry in this file.** The first pass recorded that
the magnitude path's fallback — inferring the sampling rate as `max(fc) * 2`
when given Hz without `fs` — was "true of no filterbank in the package", and
replaced it with a hard `ValueError`. That was **backwards**, and measuring it
afterwards showed why: the inference amounts to assuming the top channel sits
at Nyquist, and that is *exact* for every single-sided designer here —
`audfilters`, `cqtfilters` (which appends a Nyquist channel whatever `fmax` is
set to) and `gabfilters(real=True)` all put their last channel at fs/2. It is
wrong by about a factor of two only for a two-sided bank, whose channels run
past Nyquist, and `fc` alone cannot distinguish the two cases.

So the hard error was the wrong trade: it broke every existing caller to buy
nothing on the path they were actually on. The inference is restored, and what
was actually wrong with it — the silence — is fixed instead: it now warns,
naming the assumption and the case it fails in. Passing `fs` skips it entirely
and is bitwise identical on a bank where the assumption holds.

**A hypothesis that was wrong, recorded so it is not re-tried:** the two
one-sided difference quotients are *summed*, which looks like a bug — they each
estimate the same derivative, so averaging seems right. It is not. Averaging
was tested directly and, on the three chirp fixtures (the only ones with a
large, smooth, well-resolved frequency deviation, i.e. the case this
correction exists for), the consistency optimum sits sharply at the summed
scale. The stationary-tone fixtures do prefer a halved correction, but that is
noise-shrinkage on signals whose true deviation is ≈ 0 and carries no
information about the correct scale. The estimator is left unbiased.

Result — consistency, magnitude-only, against the zero-phase baseline:

| fixture | zero phase | PGHI from magnitude | signal path (true gradients) |
|---|---|---|---|
| chirp 200–800 Hz | 0.711 | **0.044** (16.1×) | 0.044 |
| chirp 300–1500 Hz | 0.767 | **0.040** (19.3×) | 0.041 |
| 8 kHz chirp | 0.795 | **0.063** (12.6×) | 0.036 |
| two sines | 0.385 | **0.170** (2.3×) | 0.005 |
| impulse + tone | 0.447 | **0.163** (2.7×) | 0.148 |
| white noise | 0.669 | **0.324** (2.1×) | 0.323 |

Every fixture improves. On frequency-modulated input the magnitude-only
estimate is within a decibel of what the same integrator achieves from the
*true* gradients, and a single non-iterative pass beats 100 iterations of GLA
(−27.1 dB vs −19.6 dB). Magnitude-only PGHI remains weakest on stationary
tones over a coarse (23-channel ERB) bank, which is expected and is now
documented rather than hidden. `reconstruct(method='pghi')` is wired up.

### J2. `real=` is derived from the filters, not assumed

`reconstruct` hardcoded `real=True` at five call sites. Correct for every bank
the auditory and constant-Q designers produce, silently wrong (~30 dB, no
exception) for a genuinely two-sided one. It now calls the new public
`filterbanks.filterbank_is_real(g, a, L)` — a promotion of the detector that
already backed `ifilterbank`'s mismatch warning, whose two families separate by
a factor of five — with an explicit `real=` parameter to override it.

### J3. The lint scope is pinned

`ruff --fix` was run from the repo root rather than over the CI-linted set,
touching ~14 files nobody had agreed to change and mixing cosmetic import
shuffles into a behavioural patch. All of them are reverted and verified clean
(this pass also caught and restored `.github/workflows/docs.yml`, deleted in
the working tree, and four stray import reshuffles missed the first time).

The scope now lives in `[tool.ruff] include` in `pyproject.toml` and nowhere
else; CI runs bare `ruff check .` / `ruff format --check .` and inherits it. A
bare local invocation is now exactly the CI check, so the overreach is not
reachable by accident. A regression test asserts both halves.

## Closed in the third pass — the carried-over items

All twelve carried-over items are now closed. Three of them were not what the
register said they were, and those corrections are recorded here rather than
quietly dropped.

| # | Item | Outcome |
|---|---|---|
| 1 | `warpedfilters(min_win=)` inert | **Fixed** — both edge builders were called with a literal `min_win=1`. |
| 2 | `warpedfilters(freqrange='complex')` negative channels | **Fixed** — three separate defects; see below. |
| 3 | `analyze_filterbank` hardcodes fs = 8000 | **Misdiagnosis** — see below. Comment corrected, code unchanged. |
| 4 | `ifilterbank` ignores `Ls > L` | **Fixed** — now warns instead of silently returning `L` samples. |
| 5 | `filterbankiter(real=False)` diverges | **Fixed** — `real` is derived from the filters; same fix applied to the torch twin, and to `ifilterbankiter`, which had the identical defect and was not filed. |
| 6 | `torch.filters.hopfilters` always raises | **Fixed** — removed; there is no NumPy `hopfilters` to wrap. |
| 7 | `torch.filters.firwin` has no `device` | **Fixed** — takes `device` and `dtype` like every sibling. |
| 8 | Fixed output dtypes | **Fixed** — `dtype=` added to `filterbankresponse`, `filterbankfreqz`, `ifilterbankiter`; defaults unchanged. |
| 9 | `magresp`/`plotfft` two-sided axes | **Fixed** — both. |
| 10 | Stale doctests | **Fixed** — all 33, and they now run in CI. Two real defects fell out. |
| 11 | Dead code | **Fixed** — six pieces removed. |
| 12 | `realonly` inconsistency | **Fixed at the root** — `magresp` no longer keys off it. |

### Item 2 was three defects, not one

Each is silent, and each leaves the peak amplitudes intact, which is why
"does it look like a filter" checks never caught any of them:

1. `warpedfilters` computed a `symmetry` flag and dropped it. `warpedblfilter`
   took no such argument, so it could not be forwarded to
   `comp_warpedfreqresponse`/`comp_warpedfoff` — which have always accepted it.
   Every negative-fc channel was built by evaluating the warp below zero,
   outside its domain.
2. The mirrored branch of `comp_warpedfoff` had MATLAB's `+1` stripped from it
   as a 1-based indexing artifact. It is not one — it compensates for the `n-1`
   in the `H[::-1]` reversal — so every mirrored channel landed exactly one bin
   low. A shift search found a uniform −1 offset across all 32 mirror pairs.
3. The mirrored branch takes a deliberately wide window (~2B rather than the
   filter's own B−A) because the roll-and-reverse arithmetic needs it, and never
   trimmed back. The surplus is the aliased `win_hi` term the positive twin
   discards: channel −2321.6 Hz came out with 3334 nonzero bins and 4.5× the
   energy of its +2321.6 Hz twin.

With all three fixed, every negative channel is now **bitwise** the mirror of
its positive twin (relative L2 difference 0.0 across all 32 pairs, against a
median of 0.18 before).

*A blind alley worth recording:* narrowing the mirrored truncation window to
B−A looks obviously right and is wrong — it truncates the energy away entirely
and takes the mirror error from 0.10 to 1.00. The wide window is load-bearing.

### Item 3 was a misdiagnosis

The register recorded that `analyze_filterbank` "hard-codes fs = 8000 for its
probe signal … so on a 4 kHz bank its 2500 Hz tone is above Nyquist". That is
wrong. `t` is a *sample index*, so `440 * t / 8000` is a digital frequency of
0.055 cycles/sample: the three tones sit at 0.110, 0.250 and 0.625 of Nyquist
whatever the bank's real sampling rate is, and the highest is at 0.3125
cycles/sample, comfortably below the 0.5 that would alias. The probe is
deliberately scale-invariant.

Rewriting it in Hz against the filters' own `fs` was tried and is numerically
identical to 5e-14, so the code is unchanged and only the comment is — plus a
regression test pinning the property, because the expression *reads* like a bug
and the next person to reach for the obvious fix should be told why not.

### Two defects found while fixing item 10

- **`firwin`'s `norm='energy'` did not normalise.** `_apply_norm` multiplied by
  `sqrt(M)` for `'energy'`/`'2'` and by `M` for `'1'`/`'area'`, so a "unit
  energy" Hann window of length 512 had an L2 norm of 313.5. This contradicted
  `core._norm.normalize_window`, the public `setnorm` and
  `_warpedfilters._setnorm` — all of which divide — and LTFAT. `firwin`'s
  default is `'inf'`, which was always right, so the damage was confined to
  explicit callers; `gabfilters` is the one in-tree caller that asks for energy.
  Reconstruction and conditioning are unaffected (the dual scales inversely).

- **`gm["H"](L)` assumed a callable.** A descriptor's `'H'` may be a
  `callable(L)` or an already-materialised array; the designers produce the
  former, `prepare_filters` and the torch wrappers the latter. Eight call sites
  across the phase modules called it unconditionally, raising `TypeError:
  'numpy.ndarray' object is not callable` for every materialised bank — in
  effect for the whole torch backend whenever `fc` was not passed explicitly.
  The check now lives in one helper, `filters._hval`.

### And one on the analysis side

**`ifilterbankiter` had `filterbankiter`'s defect too**, on the synthesis side,
and was not filed: the documented `real=False` default reconstructed the
flagship `audfilters` bank with **23 % error** where the correct mode reaches
4.5e-16. Found by reading the two signatures next to each other.

## Closed in the fourth pass — backend API divergences

Found by diffing the two backends' signatures against each other rather than by
anything failing. That comparison was worth doing on its own account: it turned
up a **fourth** copy of the `real=False` default defect, in
`torch.ifilterbankiter`, which had survived three separate rounds of fixing its
siblings and was still reconstructing the flagship bank with 23 % error.

| Function | Was | Now |
|---|---|---|
| `filterbankconstphase` | NumPy returned `list[array]`; torch returned `(list[Tensor], Tensor)` | Both return `(coeffs, usedmask)`, with `usedmask` a per-channel boolean list in both backends |
| `filterbankconstphase` | `sqtfr`, `fs`, `rng` NumPy-only | forwarded by the torch wrapper, so magnitude-path PGHI and reproducible phase work from either backend |
| `filterbankbounds` | `return_kappa` NumPy-only | added to torch |
| `torch.ifilterbankiter` | `real=False`, output hardcoded to float64 | `real` derived from the filters; output follows the coefficients' dtype |

The return-type change is **breaking** and is the fifth such change recorded in
this release. It was chosen over the alternatives because it is the only option
that makes the NumPy backend agree with three things it already disagreed with:
the torch backend, LTFAT (which returns `usedmask` too), and its own
`-> tuple` annotation, which was a lie silenced by a `# type: ignore`. It also
restores the `usedmask` that was being computed and thrown away — the record of
which coefficients received integrated phase rather than random fill, i.e. of
which part of the answer means anything.

**Deliberately *not* aligned**, so nobody "fixes" them:

- `device`/`dtype` on `filterbankdual`, `filterbanktight`, `filterbankscale`,
  and the `L` that `filterbankscale` needs to materialise filters, are
  torch-only because only torch has devices to place things on and lengths to
  materialise at.
- `dtype` on `filterbankresponse`, `filterbankfreqz` and `ifilterbankiter` is
  NumPy-only because the NumPy backend is a float64 reference implementation
  and needs an explicit opt-out, whereas the torch backend already follows its
  input's dtype. A redundant `dtype=` on torch would be noise.

## Found by CI, after the local gates were green

**`test_documented_import_paths_exist` failed CI's NumPy-only job** on three
`cool_frames.torch.*` paths that were perfectly correct. The test treated
`ImportError` as proof the module did not exist, but in a job where torch is not
installed the two are indistinguishable — importing `cool_frames.torch.filters`
raises `ImportError` whether the module is missing or its dependency is.

It now checks the module path on disk (which needs no import and is therefore
answerable in any environment) and verifies the imported *names* only where the
module actually loads, reporting what it could not check rather than skipping
silently. Both halves still fail loudly on a genuinely wrong path.

This one only ever fails in an environment the local gates do not reproduce —
every developer machine has torch — so it is worth noting how it was confirmed:
by installing a `sys.meta_path` hook that raises `ModuleNotFoundError` for
`torch` and running CI's exact command under it. That reproduced the failure,
and then its absence: 1601 passed, 0 failed, against 1840 with torch present.

A detail worth keeping: the hook must raise `ModuleNotFoundError`, not bare
`ImportError`. `pytest.importorskip` keys on that distinction, so a blocker
raising the wrong one produces collection errors CI would never show.

### And a second one, self-inflicted

The doctest step added to CI in the third pass was written as
`pytest --doctest-modules cool_frames/` and placed in the **test-numpy** job,
which installs `.[dev]` without torch. `--doctest-modules` *imports* every
module it walks, so all 30 `cool_frames/torch` modules failed to collect —
30 collection errors, exit code 2, before a single doctest ran.

It is split now: test-numpy runs everything with `--ignore=cool_frames/torch`
(52 doctests) and test-torch runs `cool_frames/torch` (29). The two halves sum
to the 81 the combined command collects, so nothing is lost to the split.

Worth being blunt about why this shipped: the previous CI failure was verified
by simulating the torch-less job, but that simulation ran the *test* command
and not the *doctest* command, so the step that was actually broken was never
exercised. Reproducing an environment is only as good as the commands you run
inside it.

### And a third: `tomllib` on Python 3.10

`test_lint_scope_is_pinned_in_pyproject_not_inline_in_ci` imported `tomllib`
unconditionally. That is 3.11+, and this package declares
`requires-python = ">=3.10"` — so the test failed CI's 3.10 job and passed
everywhere else.

It now parses with `tomllib` where the parser exists and falls back to scanning
the `[tool.ruff]` section text where it does not, so the check still *runs* on
3.10 rather than being skipped there. Both paths were verified, including that
the fallback still fails when an entry is removed from the include list.

**All three CI failures so far have been in test or CI scaffolding I added, not
in the library changes.** The common cause is that the local gates run one
interpreter with one dependency set, while CI runs a matrix of four Pythons and
two dependency sets. Reproducing the *environment* is not enough; you have to
run the *command* under it, and on the oldest version you support.

The changeset is now checked with `vermin --target=3.10` rather than by
guesswork: the shipped package comes out 3.9-compatible, and the only flag in
the tests is the guarded `tomllib` import, which vermin cannot see through.

## Closed in the fifth pass — found by chasing coverage

Codecov read 76 %. Raising it meant executing code no test had executed, and
two of the three things found were defects rather than gaps. That is the point
worth keeping: the coverage number was not a hygiene metric, it was a list of
places where nobody had checked.

### The window-width helper, in its second copy

`pghi_findgamma(window_vector)` returned `Cg = 2.195` for a 256-tap Hann,
against the precomputed `Cg = 0.25645` for the same window. The table *is* the
precomputed answer to that search, so the two must agree. Measured factors:

| window   | table `Cg` | numeric `Cg` | factor |
|----------|-----------:|-------------:|-------:|
| hann     |    0.25645 |      2.19460 |   8.6x |
| hamming  |    0.29794 |      2.26669 |   7.6x |
| blackman |    0.17954 |      1.85417 |  10.3x |
| bartlett |    0.27561 |      2.02420 |   7.3x |
| cosine   |    0.41532 |      2.54799 |   6.1x |

`gamma = Cg * gl**2` scales the phase gradients PGHI integrates, so an error of
this size does not blur the phase estimate, it replaces it — the same failure
mode as the missing centre-frequency term in `comp_filterbankphasegradfrommag`.

The cause: `_winwidthatheight` scans `g[:gl//2+1]` for the threshold crossing,
which tracks the *falling* flank only if the window peaks at index 0. Handed
the centred ordering that `scipy.signal.get_window` — and every other Python
window source — produces, it runs up the rising flank instead, the crossing
indices pin near the peak, and the measured width comes out at roughly `gl` for
any shape.

**This is a defect the audit had already found and fixed.** The same helper
exists in `cool_frames/numpy/filters/_gabfilters.py`; the second pass fixed it
there with a `np.roll(g, -argmax)` and wrote
`test_window_width_measurement_depends_on_window_shape` to hold it. The copy in
`_findgamma.py` kept the bug, because the two are private, near-identical, and
nothing compared them. Anything reached through the window *name* was
unaffected — named windows return the tabulated constant and never enter the
search — so the failure was invisible to every existing caller.

Fixed by applying the same roll in `_winwidthatheight` and `_findbestgauss`.
`test_findgamma.py` now asserts the two copies agree on eight window shapes at
four heights, so the next fix cannot land in one of them.

That makes **five** occurrences of "fixed where it broke, and nowhere else" in
this audit — four across the two backends, and this one across two modules of
the same backend.

### What the fix does not fix

With the ordering corrected the numeric search is still 7-45 % above the table
(hann 0.309 vs 0.256; cosine 0.600 vs 0.415). `_findbestgauss` returns
`atheight = 0.8` for four of the five tabulated windows — the top of its
hardcoded `np.arange(0.01, 0.801, 0.001)` — so the minimum sits on the boundary
and the search has not converged to anything. Bartlett does find an interior
minimum at 0.285 and is no more accurate for it, so the pinning is not the whole
story. The module already calls itself a "simplified port".

Left as-is and **pinned in both directions**:
`test_numeric_search_still_disagrees_with_the_table` asserted the ratio was in
`[1.0, 1.5)`, so the 6-10x error could not return *and* a genuine improvement
would fail the test rather than pass silently.

**FIXED (2026-09-20).** `findbestgauss` is not a file of its own but a local
function in PHASERET's `pghi_findgamma.m`. The port had built its candidate
Gaussians as `exp(-pi l^2 / ((w/2)^2 / -ln ah))`, which is `ah**pi` at half
the measured width instead of `ah` (PHASERET uses
`pgauss(L, 'inf', 'width', w, 'atheight', ah)`), and had skipped the first
step, cutting the window to its width at 1e-10 of its peak (the `gl` the
constant is scaled by). Ported line by line it gives PHASERET's `gamma` to
1.7e-15 for 40 windows in Octave (given LTFAT's windows; see the `firwin`
discrepancy below), finds interior heights (0.27-0.52), and converges to the
table: 0.1-0.2 % above it at 1024 taps, 0.5-1.4 % at 256. The pinned tests are
replaced by `test_numeric_search_is_phaserets` and
`test_numeric_search_converges_to_the_table`.

### `relres` from the RTISIL family is not a convergence measure

`rtisila`, `gsrtisila` and `lertisila` end with
`c[m][n] = s[m][n] * exp(1j*phase)` and *then* compute
`relres = ||abs(c) - s|| / ||s||`. That difference is zero by construction, so
the number reports whether the last assignment executed, not whether the
algorithm converged. Measured on a redundancy-2.1 Gabor bank: all three report
`relres ~ 1e-16` while their actual consistency is -13 dB, and GLA — within one
decibel of them on the metric that matters — honestly reports 0.249. Selecting a
method by `relres` reads the RTISIL family as fifteen orders of magnitude
better. `niter` is likewise `maxit * n_frames`, so four iterations report as 256.

Not fixed then: redefining `relres` changes a public return contract, and the
choice of what it should measure was yours. It was pinned by
`test_relres_is_not_a_convergence_measure`.

**FIXED (2026-09-20)**, with the rewrite of the family (B16): `relres` is
`|| |A f| - s || / ||s||` for the signal the returned coefficients synthesise,
and `niter` is `maxit * (lookahead + 1)`, the updates a frame receives.
PHASERET's own `rtisila` and `gsrtisila` compute `norm(dgtreal(f) - s)`, the
complex difference (1.41 for noise), so they measure the phase rather than
the consistency; its `lertisila` gets it right. Held by
`test_relres_is_the_consistency` (both backends, all three routines).

### `wpghi_findgamma` ignores its `tfr` argument

The signature promises a filterbank-domain variant taking a per-channel
time-frequency ratio; the body is `return pghi_findgamma(g, **kwargs)` and
`tfr` is never read. A caller who computes one and passes it in gets the plain
Gabor answer with no indication. Pinned rather than fixed — making `tfr` mean
something is a design decision about per-channel gamma, not a typo.

**FIXED (2026-09-20).** `wpghi_findgamma(tfr=tfr, L=L)` returns
`gamma = tfr * L` (a scalar, one per channel, or from a callable of `L`) and
`Cg = NaN`: the Gaussian `pgauss(L, tfr)` is `exp(-pi l^2 / (tfr L))`, and
PHASERET converts `{'gauss', tfr}` the same way. A window and a `tfr` together
are refused.

### Why codecov read 76 % when the library measures 85 %

Not a defect in the library, but it was hiding them. Coverage comes from two
jobs that see different halves:

| report | coverage |
|--------|---------:|
| `test-numpy` alone (no torch installed; all of `cool_frames/torch` reads 0 %) | 77.79 % |
| `test-torch` alone | 71.85 % |
| **union — the library's actual coverage** | **85.04 %** |

76 % is the numpy job on its own, to within a point: the second report was not
reaching the merge. Two causes, both fixed:

1. The torch job collected only `tests/torch_backend/`. Every torch case in
   `tests/regressions/` is guarded with `pytest.importorskip("torch")` — those
   skip in test-numpy for want of torch and were never *collected* in
   test-torch, so **every regression protecting a torch fix ran in neither
   job.** Green locally, absent upstream. Now collected in test-torch.
2. `codecov-action` defaults to `fail_ci_if_error: false`, so a rejected upload
   is a warning inside a green job. Both uploads now set it true.

A `codecov.yml` now declares both flags with `carryforward: true` (so a run
where one job is skipped does not report a 13-point drop), sets the project
target at 80 % and the patch target at 80 % — the latter being the check that
would have caught the phase-retrieval family shipping at 7-11 %.

Adding coverage to the doctest steps was measured and *not* done: doctests lift
the numpy job by 0.76 points and the union by nothing at all, since the torch
job already reaches those lines.

### The gap that was only a gap

`rtisila`, `gsrtisila`, `lertisila`, `legla`, `decolbfgs` and `spsi` — six
routines, twelve implementations across the two backends — sat at 7-11 %
coverage, meaning the module docstring and the imports ran and the algorithms
did not. All twelve shipped in v0.1.0 without a single call from the
suite. `filterbankconstphase` was in exactly that position when the audit found
its gradient estimator returning frequency deviations to an integrator that
consumes absolute frequencies, so this was not a hypothetical risk.

Tested, and they are correct. `test_phase_retrieval_family.py` asserts what
matters — **consistency**, not `magnitudeerr`, which every routine in this
family satisfies by construction and on which zero phase scores a perfect
`-inf dB`. Against a +8.4 dB zero-phase baseline on a redundancy-2.1 bank:

| routine   | 1 iter  | 10 iters |
|-----------|--------:|---------:|
| gla       | +0.6 dB | -12.0 dB |
| legla     | +0.5 dB | -12.0 dB |
| rtisila   | -7.9 dB | -13.0 dB |
| gsrtisila | -7.9 dB | -13.0 dB |
| lertisila | -8.6 dB | -12.1 dB |
| decolbfgs | -5.1 dB | -10.3 dB |

The two backends agree to 1e-8 relative on all of them except `decolbfgs`,
whose L-BFGS line search legitimately differs (-10.25 dB vs -10.16 dB).

One observation, not a defect: `gsrtisila` at its default `startphase='zero'`
is bit-identical to `rtisila`, because `startphase` is the only thing that
distinguishes them and the default takes no initialisation branch. The
Gnann-Spiertz variant is only a variant if you ask for one.

## Found by the comparative benchmark, 2026-09-19

The benchmark against eleven other time-frequency libraries (research paper
W52, first run at `4d6b2a8`; the published run is at `7e0cb6e`) and the
profiling of its slow rows. Regression tests:
`tests/regressions/test_benchmark_findings.py` and `..._torch.py`, which fail
on `4d6b2a8` (B9 and B10 also on `5b5de49`, the commit that fixed B1-B8;
B11 to B13 are speed: the tests of B11 and B12 pin the results to the old
code's, and B13 needs no test of its own, B12's cache test covering it).
B14-B18 were fixed after the published run (at `7e0cb6e`); their tests are
at the end of `test_benchmark_findings.py` (B14,
B15: the dual is the pseudo-inverse of the analysis for arbitrary
coefficients, the tight frame and bounds match the dense operator, the cache
recomputes only on new content; B18: the heap's path and the consistency it
buys), in `test_rtisila_family.py` (B16, against PHASERET) and at the end of
`tests/gabor/test_gabor.py` (B17).

| # | Area | Defect | Was → is |
|---|---|---|---|
| B1 | `phase/_reassign.py`, torch equivalent | `filterbankreassign` added the channel centre to `tgrad`, which `filterbankphasegrad` already returns as the *absolute* instantaneous frequency, so every coefficient moved to about twice its frequency | 440 Hz tone reassigned to the 926 Hz channel (2500 → 5007 Hz, 6000 Hz → Nyquist) → each tone in its own channel with 99.4–99.8 % of the energy |
| B2 | `phase/_reassign.py`, torch equivalent | `filterbanksynchrosqueeze` zeroed the instantaneous frequency and kept the group delay: time-only reassignment | per-instant energy off by 39 % on an a = 1 bank → preserved to 1e-16 |
| B3 | `phase/_reassign.py`, torch equivalent | Centre frequencies from the filters were an arithmetic mean over [0, 2), placing the DC complement at Nyquist; a filter cell passed with pre-computed gradients fell back to M evenly spaced frequencies | circular mean weighted by `abs(H)` (LTFAT's `cent_freqs`); 8 Hz tone 73 % → 95 % in the DC channel; filter-cell path equals the signal path |
| B4 | `filters/_cqtfilters.py` | `sampling='fractional'` built a Nyquist complement with 999 non-zero bins on N = 998 | round trip 1.4e-4 (22050 Hz, 65536, 24/oct) and 1.6e-5 (16000, 16000, 12/oct) → 6e-16; every fractional bank (also `audfilters`, `greenwoodfilters`) fitted by `filters/_painless.py` |
| B5 | `filterbanks/_frame.py`, `_utils.py` | The painless check (#32) allowed one bin of slack on the *stored* filter length, which is how B4 passed without a warning | non-zero support against `L/a`, no slack; default banks, whose stored end bins are exact zeros, still pass silently |
| B6 | `filters/_design.py` | `audfilters` sized the DC and Nyquist complements' hops from the whole bank's bandwidth, not their own | 5–24x oversampled (2592 coefficients for 109 non-zero bins) → within 3 bins of the support on fractional banks; 17–25 % fewer coefficients overall; 0 of 360 settings over the painless limit |
| B7 | `gabor/_factorised.py` | `gabframebounds(g, a, M, L)` took the factorised path for every zero-padded window, painless or not | 152 ms → 0.5 ms (Hann 1024, a = 256, M = 1024, L = 2**16), values unchanged; a split middle sample still takes the general path |
| B8 | `diagnostics/spectrogram.py`, torch equivalent | `instfreq_deviation` was an unweighted absolute frequency too small by pi; torch also swapped it with the group delay and turned any error into zero gradients (the pattern of #8) | 1000 Hz tone in the 1058 Hz channel: +257.6 Hz (torch +100.2) → −57.8 Hz on both, backends agree to 1e-11 |
| B9 | `filters/_waveletfilters.py` | Lowpass painless caps divided `L` by `aprecise` (a hop, not a width), the single DC complement's `aprecise` was a mis-port (`0.2 * s[3] * Ls`), and the Nyquist complement inherited the smallest wavelet hop | default bank (22050 Hz, 65536): DC 124,416 coefficients for 1343 bins, Nyquist 62,208 for 3 → hops from their own support; 25-27 % fewer coefficients (median, real banks, 576 settings), frame bounds unchanged |
| B10 | `filters/_painless.py`, `filterbanks/_frame.py`, `_utils.py`, `_waveletfilters.py` | Painless was decided by counting bins (non-zero since B5, above 1e-10 before), which cannot separate a live bin too many from negligible tails | two-sided wavelet banks: `filterbankdual` warned on 50 of 64 settings, and fractional ones at 22050 Hz / 1024 reconstructed to 8.5e-5-7.9e-4 → decided by `aliasing` (products of bins N apart, tolerance 1e-15): all 64 exact at 5.2e-16, no warning |
| B11 | `phase/_reassign.py`, torch equivalent | The kernel was a per-coefficient Python loop (LTFAT's MATLAB, line by line), O(M) per coefficient; after B1 it often walked the long way round | vectorised, bit-identical to the loop: 4.1 s → 0.12 s on the benchmark's 513-channel Gabor bank |
| B12 | `filters/_edge_filters.py` | Every evaluation of a DC or Nyquist complement re-summed the whole inner bank, several times per design | cached per length and inner-bank state: wavelet design plus dual 4.8 s → 1.2 s, constant-Q 3.6 s → 1.2 s; filters bit-identical |
| B13 | `filterbanks/_core.py`, via `filters/_edge_filters.py` | The README quick-start path, `filterbank()` with filters that are not prepared by `filterbankwin()`, re-evaluates every filter on every call, and each evaluation of a DC or Nyquist complement re-summed the whole bank | 8.8–155x slower than prepared filters at `4d6b2a8` (W52's T2 constant-Q and T3 auditory banks, paired timing) → 1.2–1.3x at `7e0cb6e`, the cost of evaluating the filters at all; identical output. No code change of its own: B12's cache removed it |
| B14 | `filterbanks/_frame.py` | A uniform bank that is not painless -- `gabfilters` at its default lattice, any uniform FIR bank -- got the painless formula's diagonal approximation for its dual, tight frame and bounds | `gabfilters` round trip 4.9e-4 (Hann), 0.23 (Gauss) → 5.9e-16, 7.7e-16 by LTFAT's polyphase construction (per coset of bins `w - jN`, an `a x a` block inverted, square-rooted or diagonalised exactly); tight frames 3.6e-15; bounds equal to the SVD's. A singular block (not a frame, e.g. a single-sided bank with `real=False`) gets a pseudo-inverse, eigenvalues below 1e-10 of the operator's scale counting as zero. `gabfilters`' warning removed. Cost: the exact dual has 4817 bins per channel against 1024, so `ifilterbank` takes 73 ms against 30 ms on that bank |
| B15 | `filterbanks/_frame.py`, `phase/_leglakernel.py` | `gla`/`legla` recomputed the canonical dual on every call; `legla` rebuilt its kernel too | cached by the content of the evaluated filters, returned as copies: a repeated call on the benchmark's bank 35 ms for the dual (3 s to compute exactly); `legla` on the ERB bank 6.9 s → 0.1 s |
| B16 | `phase/_rtisila.py`, `_gsrtisila.py`, `_lertisila.py`, torch equivalents | `rtisila` was not RTISI-LA: every update re-synthesised and re-analysed the whole signal, *future frames included* (not causal), about a minute and MR-SC -8.7 dB on W52's 3 s excerpt (W52's run at `7e0cb6e` recorded it as not finishing in 300 s: its timeout helper deadlocked on the returned signal, since corrected in W52); frames were grouped by the numerator of a fractional hop; `lertisila` had no kernel and `gsrtisila` no windows; the references cited other papers | rewritten as PHASERET's algorithm. With a window (`rtisila(s, g, a, M)`): line-by-line ports of all three, checked against PHASERET in Octave (1e-9), 0.4 s and -16.5 dB for the excerpt. With a filter bank: frames of `frame_hop` samples, the partial reconstruction held as its spectrum and updated exactly, Zhu's windows from the bank's atoms (reproduces PHASERET on a bank that is a Gabor frame); about a minute on the benchmark's 513-channel bank, as before, at -16.0 dB. Torch runs the NumPy code |
| B17 | `gabor/_dgt.py`, `gabor/_fb.py` | `gabor.dgtreal`/`idgtreal` used the long-window factorisation for every window, where LTFAT uses the filter-bank algorithm for any window shorter than the signal | analysis + synthesis at 65536/1024/256: 121 ms → 7-14 ms (ltfatpy 3.0 ms); equal to the factorisation to 1e-16 on 300 random lattices, and to LTFAT. `gabdual`/`gabtight` of a painless window are `g/d`, `g/sqrt(d)` exactly |
| B18 | `phase/_constphase.py` | PGHI's heap held `(-magnitude, index, phase)` tuples, so when several neighbours proposed a phase for the same coefficient -- the normal case -- Python's tuple comparison fell through to the proposed *phase* and the numerically smallest one won: an artefact, not a criterion. Found by asking why W52's PGHI row lost 0.3 dB per signal to tifresi's on the same magnitudes; the two gradient estimates agree to 1e-3 relative once the conventions are matched, and each integrator keeps its own result when fed the other's gradients, so only the heap was left | the source's magnitude is the second key and a push counter the third: the proposal integrated from the loudest neighbour wins, equal keys keep insertion order. W52's fifteen signals improve on thirteen (median MR-SC -17.6 → -18.4 dB; against tifresi's PGHI, signal by signal, from 0.3 dB behind to 0.25 dB ahead; clicks 3.7 dB better, vibrato 1.7 dB worse), the test fixture -22.7 → -24.8 dB. Affects every PGHI caller, Gabor and filterbank |

### Still open, from the same benchmark

Verified, not fixed here. Numbers from W52's `results/t12_findings.json`
(the published run, at `7e0cb6e`) unless noted.

- **PGHI's heap integration is pure Python**: 2075 ms per excerpt against
  42 ms for tifresi's numba version (49x).

Fixed since (B14-B18 above): `gabfilters` exactness, the dual recomputed on
every call, `rtisila` not being RTISI-LA, the short-window DGT, and the heap
path of PGHI itself (found while explaining the row below).

### LTFAT discrepancies found while fixing them

Verified against LTFAT 2.6.0 in Octave, not fixed here.

- **`firwin` keeps the sample at `+-gl/2` of an even-length window**, where
  LTFAT sets it to zero (its `long2fir` convention, which makes the window
  whole-point symmetric). The windows whose edge is not zero differ there:
  Hamming by 0.08, Nuttall01 by 0.0767, Blackman2 by 0.0069 (of a peak of
  1), at every even length. Everything computed from such a window differs
  accordingly -- `pghi_findgamma` of a 256-tap Hamming by 0.07 %, and
  `gabdual` refused to return its FIR dual until G11 (it has one). Hann,
  Blackman, the triangular, cosine, Nuttall and itersine windows agree.
- **LTFAT's `freqfilter` does not normalise.** It takes `setnorm`'s flags
  but passes none to `freqwin`, so its `'energy'` response is `freqwin`'s
  raw shape times `sqrt(L)`, not of unit energy. cool-frames' `freqfilter`
  (since W6 above) normalises as `blfilter` does, which is what the flag
  says and what the tests ported from the MATLAB suite expect.
- **`middlepad` splits the middle sample of an even-length window when
  extending it** (LTFAT's behaviour before 2.x); LTFAT 2.6's `fir2long` uses
  `middlepad(..., 'hp')`, which does not. 5 % on a random 96-tap window;
  none on `firwin` windows whose middle sample is zero. **Fixed 2026-09-28 (G11):** the Gabor module now extends and cuts
  windows as LTFAT 2.6's `fir2long` and `long2fir` do; `middlepad` itself
  keeps both centerings, as LTFAT's does.

## Found while describing the ERB bank, 2026-09-26

Asked which window the W22 paper's ERB bank uses, the answer was not the
`audfilters` docstring's, and following the window through the designers
turned up the rest. The Hann banks every default call builds are
bit-identical before and after (all channels of `audfilters` at 1 and 0.5
ERB and `cqtfilters` at 12 and 24 bins per octave, compared as full-length
responses); everything below concerns the other windows and the lower-level
constructors. Regression tests: `tests/regressions/test_window_conventions_2026_09_26.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| W1 | `filters/_design.py` | The `audfilters` docstring called its filters gammatone filters | describes what it builds: frequency-domain windows (Hann by default) on the auditory scale, of `bwmul` auditory bandwidths equivalent rectangular bandwidth (1 ERB by default), plus DC and Nyquist channels; points at `gammatonefir` for gammatone filters. The module's design note, which had the fftshift convention backwards, rewritten |
| W2 | `filters/_firwin.py` | `firwin` promises whole-point even windows with their peak at index 0, but `'gauss'`, `'truncgauss'` and `'butterworth'` peaked at the middle sample (`firwin_eval`'s were one-sided); `'truncgauss'` was not LTFAT's, so `pghi_findgamma` of it was 2.2 times the Cg tabulated under that name (0.370 against 0.1705) | whole-point even, peak at 0; `'truncgauss'` is LTFAT's `exp(4 log(p/100) x^2)`, with LTFAT's percentage suffix (`'truncgauss20'`): numeric Cg 0.1709 against the table's 0.1705. `firwin` also takes LTFAT's `shift` |
| W3 | `filters/_firwin.py` | `'gammatone'` was a causal envelope with a spurious unit first sample, so its bandwidth factor came out 1e-4 and `audfilters(window='gammatone')` built filters 3750 times too wide (supports of 275 kHz at 16 kHz, hops of 1); `'roex'` was a Gaussian | neither is a window shape (nor in LTFAT's `firwin`): both raise `ValueError` naming `freqwin` and `gammatonefir`, and so does `audfilters(window='gammatone')` |
| W4 | `filters/_filters.py` | `blfilter` stored the window unshifted and subtracted the index of its maximum from `foff`. For a window whose peak is at index 0 -- every LTFAT window -- the response ran one-sidedly from `fc` upwards with its lower half wrapped to the top (`blfilter('hann', 0.1, 0.3)` at L = 256: support bins 38-50, peak at 38 = `fc`). `pedantic` multiplied the response by a linear phase, which delays the impulse response instead of moving the window | LTFAT's construction, `fftshift(firwin(...))` with `foff = round(L/2 fc) - floor(n/2)`: symmetric about `fc`; `pedantic` evaluates the window shifted by the sub-bin remainder (centroid within 0.02 bins of `L/2 fc`) |
| W5 | `filters/_cqtfilters.py` (`_make_direct_filter`, used by `audfilters` and `cqtfilters`) | Windows other than the Hann were not fftshifted either: peak at the lower edge of the support (`audfilters(window='blackman')`, channel 17: peak at bin 1232 for `fc` at 1561, support 1232-1890) | centred on `fc`; the Hann path, which builds its own centred window, unchanged |
| W6 | `filters/_filters.py` | `freqfilter` delegated to `blfilter`, so `'gauss'`, `'butterworth'`, `'roex'` and `'gammatone'` came from `firwin`, which has no bandwidth parameter (W2, W3) | LTFAT's construction: `freqwin(name, Lw, bw)` with `bw` the -6 dB bandwidth, kept on `Lw = round(4 bw L / fs)` bins; other names still go to `blfilter` (documented extension) |
| W7 | `filters/_freqwin.py` | Index L/2 of an even length was +L/2 where LTFAT's is -L/2; the asymmetric shapes (`'roex'`, `'gammatone'`) then put their upper-edge value at the lower edge once `freqfilter` fftshifts them | LTFAT's order; `shift` added (LTFAT's, for `freqfilter`'s pedantic mode) |

## Found while sketching an LRAC 2.0 codec bank, 2026-09-28

A 24 kHz `gabfilters` bank on a 6 s speech excerpt was not a frame. Regression
tests: `tests/regressions/test_gabfilters_full_band_2026_09_28.py` (G1-G5) and
`tests/regressions/test_nonpainless_bounds_2026_09_28.py` (G6-G7, found while
re-checking the admissibility verdicts after G1) and
`tests/regressions/test_default_banks_painless_2026_09_28.py` (G8-G10, found by
re-running the W03 sweep with G6's verdicts).

| # | Area | Defect | Was → is |
|---|---|---|---|
| G1 | `filters/_gabfilters.py` | Kept only M of the L bins of each channel's transformed window, reasoning that an M-sample window's spectrum lies within ~M bins. It spans ~4L/M bins (the Hann main lobe alone) and its sidelobes reach every bin. The kept band was M^2/L channel spacings, so the bank drifted from `dgtreal` as L grew and stopped being a frame near L = M^2. LTFAT's `gabfilters.m` stores all L bins. The admissibility rule built on the truncation ("frame iff L/M <= M") described the defect, not the Gabor frame | At M = 480, a = 120 the magnitude error against `dgtreal` was 3.0e-5 at L = 4800, 1.5e-3 at 24000, 3.6e-2 at 72000 and 0.29 at 144000 (bounds (2.53, 3.84) instead of (4, 4)); M = 16, a = 4 at L = 1024, a tight Hann frame, was reported "not a frame" → equals `dgtreal` (time-invariant convention) to within 2.5e-12 at every L tested, with bounds equal to `gabframebounds`. `info["admissible"]` is exact, read in time (frame iff the a-periodisation of \|g\|^2 has no zero, kappa its max/min). The channels share one response (G4) |
| G2 | `filterbanks/_utils.py` (`prepare_filters`) | A length-L `H` went to the full-length kernels, which take a dense response starting at bin 0 and never read `foff`, while `filter_freqresp` (bounds, duals) placed it at `foff`. No designer produced such a filter before G1's fix, so the two paths had never met; with G1 fixed, analysis applied every channel at DC | only a length-L `H` at offset zero takes the full-length kernels; any other goes to the band-limited ones, which place a response of any length at `foff` modulo L (no copy); round trips of the fixed `gabfilters` −299 to −308 dB |
| G3 | `torch/filterbanks/_core.py` (`_prepare_filters`) | The same in the torch backend: analysis differed from NumPy by O(1), round trip +2 dB | the same routing as G2; agrees with NumPy to 2.4e-15, round trip −297 dB |
| G4 | `filterbanks/_frame.py`, `filters/_gabfilters.py`, `torch/filters/_wrappers.py`, `torch/filterbanks/_frame.py` | G1's fix made every channel of a `gabfilters` bank a length-L array, and the generic uniform construction built its dual from all M2*L non-zero bins. At the comparative benchmark's bank (Hann 1024/256, L = 65536, 513 channels) `filterbankdual` ran out of 7 GB, and the bank alone held 538 MB | the channels share their response (read-only: the interior channels one array, the edges another), and a `gabfilters` bank carries its window, so `filterbankdual`, `filterbanktight` and `filterbankbounds` use `gabdual`, `gabtight` and `gabframebounds`: dual and bounds in 0.01 s, round trip 1e-15, equal to the generic construction to 1e-12 on every bank tested. A bank whose responses were replaced is not recognised and takes the generic path, and so does a Gabor system that is not a frame, which `gabdual` refuses: it keeps the generic construction's pseudo-inverse. torch keeps the sharing (one tensor per distinct array) |
| G5 | `phase/_rtisila_fb.py` (`_channel_spectrum`) | The RTISI-LA engine treated any length-L response as dense from bin 0, as the kernels did before G2 | the same rule as G2 |
| G6 | `diagnostics/admissibility.py`; `audfilters`, `cqtfilters`, `greenwoodfilters`, `warpedfilters`, `waveletfilters` | `info["admissible"]` applied the covering theorem to every bank, but it proves a frame only for a painless one; with an aliasing channel, covering is necessary and not sufficient. `waveletfilters(16000, 512, painless=False, fmax=4000, highpass='auto')` covers every bin, was reported a frame, and has lower bound 0. `redmul < 1` makes non-painless banks in every designer, silently | a "frame" verdict on a bank with an aliasing channel is withdrawn (`None`, as for the layouts the predictor cannot express); a "not a frame" verdict stands, since an uncovered bin annihilates its exponential whatever the hops. Every designer publishes `info["painless"]` |
| G7 | `filterbanks/_frame.py` (`filterbankbounds`) | A non-uniform bank that is not painless got the diagonal response's extremes, which are the bounds only of a painless bank, with no warning (the dual and tight constructions do warn): `(0.98, 3.73)` on G6's bank, whose bounds are `(0, 21.2)` | exact bounds from the frame operator in the DFT domain, which couples two bins only through a channel that aliases them and is therefore sparse; its connected blocks are solved densely up to 800 bins and by Lanczos (largest), preconditioned LOBPCG (a zero test: Ritz values bound the eigenvalues from above) and shift-invert Lanczos (smallest) beyond. κ equals `filterbankbounds_svd`'s to 1e-8 on the five designers' non-painless banks; 0.2 s at L = 5184, 5 to 46 s at L = 62208 to 82944, where the SVD route cannot run |
| G8 | `filters/_design.py`, `_greenwoodfilters.py`, `_cqtfilters.py`, `_warpedfilters_design.py`, `_edge_filters.py`, `_painless.py` | With G6 in place the W03 admissibility sweep found 1197 of its 11,112 default `audfilters`, `greenwoodfilters` and `cqtfilters` configurations with a channel over its painless limit. The hops were chosen from the bandwidth each channel was meant to have, and the filter built was wider: a DC or Nyquist complement one bin too wide (`cqtfilters(8000, 512, fmin=20, bins=1, Qvar=0.5)`: 5 bins on N = 4), a `greenwoodfilters` DC complement wider than L itself (4105 bins at L = 4104, stored with one bin twice), and, with M given, a `greenwoodfilters` inner channel at 7999.999999999 Hz that passed "< fs/2" and sat on the Nyquist complement (909 bins at L = 528). The canonical dual reconstructed the 477 `greenwoodfilters` and `cqtfilters` banks among them (G9 accounts for the other 720) to a median of 3.8e-3 and up to 0.18 (84 % above 1e-3), with no warning; the diagonal oracle scored them as agreeing | the repair `waveletfilters` already applied, `_painless.repair_painless_hops`, runs on every designer's integer-hop bank as built: a channel over its limit gets the largest hop dividing L at which it is painless, and its response is rescaled by sqrt(a_new/a_old), so the frame response, bounds and dual are what the designer meant (a uniform bank lowers its one hop, unless `hop_ms` asked for it); complements store each bin at most once; the Nyquist trim has a 1e-9 relative margin. Every configuration of the sweep's grid is painless, and the seven cases reconstruct to below 1e-15 |
| G9 | `filters/_design.py` (`audfilters(scale='greenwood')`) | The Greenwood scale is the cochlear position x in [0, 1] and its `audfiltbw` is df/dx, the bandwidth of the whole cochlea, but `audfilters` gave it the ERB defaults spacing = bwmul = 1. fmin = audtofreq(1) = 20.7 kHz, above Nyquist at every rate of the sweep: without M the call raised "no valid channels"; with M it built one "inner" channel at 20.7 kHz, 38 times wider than L, and reconstructed to 1.6e3. The 720 such rows of the sweep were scored as agreeing | defaults 0.02 and 0.02, `greenwoodfilters`' own (identical centre frequencies); `audfilters` raises when fmin is not below fmax |
| G10 | `filterbanks/_frame.py` (`painlessfilterbank`), `filterbanks/_core.py` (both backends), `filters/_waveletfilters.py` | A wavelet narrower than one DFT bin falls between bins and is truncated to an empty response (`waveletfilters(8000, 512, fmin=20, bins=1)`, 20 Hz at 13.9 Hz spacing). `filterbankdual` then raised "channel 1 is a time-domain (FIR) filter", and `ifilterbank`'s convention check counted the empty channel as two-sided and warned. The check also read a DC complement, mirror-symmetric in either convention, as evidence of a two-sided bank: very sparse `greenwoodfilters` banks warned at ratio 0.31-0.47 while reconstructing to 5e-16 | an empty channel's dual is the empty filter, and the convention check skips empty and mirror-symmetric channels; `waveletfilters` warns about empty channels and lists them in `info["empty_channels"]` |
| G11 | `gabor/_dgt.py`, `gabor/_factorised.py`, `phase/_rtisila_gabor.py` | The Gabor module extended a short window with the whole-point `middlepad`, which splits sample gl/2 of an even-length window between +gl/2 and -gl/2 (LTFAT's behaviour before 2.x, recorded below as a discrepancy); LTFAT 2.6's `fir2long` and `comp_dgt_fb`, and `gabfilters`, put it at -gl/2. G4 made a `gabfilters` bank's dual and bounds the Gabor module's, so a bank with such a window got the dual of another window: round trip 3.1e-5 (Gauss 1024/256, L = 65536) and 7e-4 (Hamming 16/4), kappa 1.0040 for a frame of kappa 1.0000; `gabdual` refused the FIR dual of such a window | LTFAT 2.6's `fir2long` and `long2fir` (no split, no average) throughout the module; the bank's round trips 5e-16, bounds equal to the dense operator's; windows whose middle sample is zero, and odd lengths, are bit-identical |
| P1 | `filterbanks/_utils.py`, `filterbanks/_core.py` | With all L bins per channel (G1), `filterbank`/`ifilterbank` on a `gabfilters` bank cost O(M2 L): 350 ms and 1.2 s at Hann 1024/256, L = 65536 (300 ms of the latter the real/two-sided check), 32 fast Griffin--Lim iterations 53 s | an unedited bank (as G4 recognises it) is analysed with `dgt`/`dgtreal` in the time-invariant convention and synthesised with `idgt` (its adjoint): 9 ms and 17 ms, 1.2 s for the 32 iterations, equal to the generic kernels to 1e-12 |
| P2 | `phase/_rtisila_fb.py` | The RTISI-LA filter-bank engine costs the stored bins of the frame's channels, of the bank and of its dual, per update; with all L bins per channel (G1, G4) an update of the 513-channel Gabor bank at L = 65536 took 70 million products, and one 3 s excerpt several minutes | an unedited Gabor bank with its Gabor dual is handled in time (`_GaborClass`): a frame is a column, analysed as the windowed FFT and synthesised as its adjoint with the dual window; 10 s for that excerpt, equal to the spectral engine to 1e-12 |
| P3 | `phase/_phasegrad.py` | `filterbankphasegrad` builds its time- and frequency-weighted banks from callables (one L-point FFT pair per channel for the latter) and applies them with the generic kernels; with all L bins per channel (G1) that took 3.5 s at Hann 1024/256, L = 65536, and the comparative benchmark's reassignment row 2.4 s (120 ms on the truncated bank) | for an unedited Gabor bank the frequency-weighted bank is a Gabor bank of one window, and the time-derivative bank the channel's centre frequency times the bank plus another: both through the DGT, 0.24 s, equal to the derivative banks to 1e-11. `filterbankphasederiv`'s second derivatives still take the generic banks (correct, slow) |

Tests that pinned the defect were corrected, not loosened around it:
- The four `gabfilters` admissibility tests encoded the truncated geometry. They are rewritten to check the verdict against the exact bounds (`filterbankbounds`), for real and two-sided banks, window arrays shorter than M, and L from below M^2 to 4*M^2.
- Two xfails caused by the truncation now pass and are unmarked: `test_all_filters_have_same_h_length` and `test_no_dead_bins_complex`.
- `test_the_dual_is_computed_once_per_content` tests the generic uniform construction's cache; it now strips the Gabor tag from its `gabfilters` bank, which would otherwise take G4's closed forms and never reach that cache.
- `test_non_painless_bank_is_where_the_estimator_lies` asserted G7 (the estimator reporting A > 0 where the oracle reports 0). It now asserts that the two agree, and is renamed `..._is_no_longer_where_the_estimator_lies`.
- Twelve non-strict `xfail` markers (thirteen tests, one of them parametrised twice) in `test_prop_ml_advanced.py` and `test_prop_ml_matrix_spectral.py` ("filterbankbounds underestimates upper frame bound for auditory filterbanks") stood for the folded-response defect fixed on 2026-06-12, and had passed unnoticed since. The markers are removed, so a regression fails again.
- The single-sided pseudo-inverse projection test asked for 1e-8. With the full sidelobes, the frame operator's eigenvalues now run continuously down to `_PINV_REL`, so the achievable accuracy is ~eps/`_PINV_REL`: measured 3.5e-6, bound 1.1e-4.

Consequences outside the package. Every reproduce bundle pins an earlier revision and still reproduces its old numbers.
- **W03** states the truncated rule and validates it: "collapses to L/M <= M", the 1160 `gabfilters` rows of tab:admval, the M = 64, a = 48 "non-frame" example, and c07's one-iteration rows. Its oracle for non-painless non-uniform banks was `filterbankbounds` (G7), and its tab:admval counts G8's and G9's 1197 banks as agreeing.
- **W52**'s kappa values 1.0020 and 1.0003 are truncation artefacts, as are its cost numbers for the exact dual.
- **W22**'s uniform-Gabor cells at M = 256, a = 64 have kept band M^2/L = 4.06.
- `ltfat_filterbank/cola` carries the same truncation.

## Found while matching frame redundancies, 2026-10-05

An oracle-separability study (`ltfat_filterbank/research/papers/frame_separability/`)
needed STFT, constant-Q, ERB and Cauchy-wavelet banks at the same real
redundancy, and `waveletfilters`' `redtar` was the only redundancy control
that moved the wavelet bank. Regression test:
`tests/regressions/test_wavelet_redtar_fractional_2026_10_05.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| G12 | `filters/_waveletfilters.py` (`redtar` branch) | The fractional modes carry the hops as the (M, 2) array [Ls, N]. The branch scaled that whole array (numerator and denominator alike, so the hops did not change) and then took `ceil(L / a_new.ravel())`, a vector of 2M entries, as the new hops. The Nyquist complement's `filterbankresponse` then failed on the shape mismatch | `ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 355 is different from 177)` for every call with `redtar` and `sampling='fractional'` or `'fractionaluniform'` → the effective hops are scaled and kept rational; at fs = 16 kHz, Ls = 32000, 24 bins from 50 Hz, `redtar` 4 and 8 give real redundancy 4.14 and 8.27 (fractional), 4.03 and 8.06 (fractionaluniform), monotone in the target. `regsampling` and `uniform`, which carry 1-D hops, are bit-identical (hops, L and every channel's response compared before and after) |
## Found while archiving an old clone, 2026-11-14

An older clone of the repository (last commit 2026-08-26, now
`codeProjects/cool/archive/cool-frames_clone_2026-08-26`) carried an uncommitted fix
that never reached this repository. Regression test:
`tests/regressions/test_m_channel_count_2026_11_14.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| H1 | `filters/_design.py` (`audfilters`), `filters/_greenwoodfilters.py` (`greenwoodfilters`) | With `M` given, the spacing is span / (M - 1) and the number of inner channels was floor(span / spacing) + 1. In floating point span / spacing can land a hair below M - 1, and floor() then dropped a channel, so the bank stopped one spacing short of fmax: `audfilters(16000, 4096, fmin=100, fmax=6000, M=50)` built 49 inner channels. On a sweep of 2380 calls per designer (fs 8, 16, 22.05, 44.1 and 48 kHz; four fmin/fmax pairs below Nyquist; M = 2..120), 127 `audfilters` and 137 `greenwoodfilters` banks were one channel short | a relative tolerance of 1e-9 on the ratio before floor(); every bank of the sweep has M inner channels ending at fmax, and the 24 default banks (no `M`) checked are unchanged |

The same clone had also removed the last two non-strict xfail markers of the kind listed under G1-G11 ("FISTA step size depends on frame bound B which is underestimated", in `test_prop_sparse_solvers.py`), which stood for the frame-bound defect fixed on 2026-06-12. They are removed here too. The two FISTA tests skip until the sparse solvers exist; when they do, a failure will show.

## Found while building an equaliser from a tight bank, 2026-12-29

Regression test: `tests/regressions/test_taper_window_2026_12_29.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| T1 | `filters/_firwin.py` (`firwin_taper`), through it `filters/_filters.py` (`blfilter`) | The window is stored peak first, but its shape was evaluated on `n / M` in [0, 1) as if that were the distance from the peak: one flank faded, the other was cut off. The roll-off was spread over twice its width, and the window's name was not read. `firwin_taper('hann', 'taper', 0.5, 16)` was `1 1 1 1 1 .96 .85 .69 .5 .31 .15 .04 0 .04 .15 .31` | LTFAT's construction (`firwin(..., 'taper', t)`): the named window at length `round(t M)`, split at its peak, with ones in between; the same call gives `1 1 1 1 1 .85 .5 .15 0 .15 .5 .85 1 1 1 1`. A ratio outside [0, 1] raises |

Open: `_make_direct_filter` (`filters/_cqtfilters.py`) builds its own Hann taper for the designers' DC and Nyquist complements. It is symmetric, but it too divides by the ratio where half the ratio is the flank's width, so it ends at half height and the complement has a step there. `_waveletfilters.py`'s admissibility rule counts on the bins this keeps. Reconstruction is not affected; the edge channels decay slowly in time. Not changed, since it would change every designer's edge channels.

## Found comparing `filterbankconstphase` with LTFAT, 2026-09-25

Checked against LTFAT 2.6.0's `filterbankconstphase.m`,
`comp_filterbankconstphase.m` and `libltfat/src/fbheapint.c`. Regression
tests: `tests/regressions/test_ltfat_constphase_options.py` (fail on
`53bb8d2`); measurement: `tests/crosslang/constphase_options_study.py`.
Spectral convergence (SC) is over five banks and ten signals at 16 kHz.

| # | Area | Defect | Was → is |
|---|---|---|---|
| L1 | `phase/_constphase.py` | The magnitude path hard-coded LTFAT's `'peakscaling'` and `'wavelet'` against LTFAT's defaults `'naturalscaling'` and `'gabor'`, with no option | options `scaling`, `phasemagrel`, `gderivweight` with LTFAT's defaults, on the gradient estimate; SC better on 28 of 50 pairs, at most 0.28 dB worse on 9, `waveletfilters` 2.0 dB better on average. The heap keeps the unscaled order (LTFAT's scaled order: worse on 28 pairs with exact gradients) |
| L2 | `phase/_constphase.py` | `heap_pghi` accepted `tol` and ignored it: it integrated through the noise floor from a single seed | below-`tol` coefficients closed, islands seeded at their peak (LTFAT's rule); `tol` may be a descending sequence (LTFAT's multi-pass, `known`/`known_phase`); single `1e-6` kept as the default, LTFAT's `[1e-1, 1e-10]` lost on 20 of 50 pairs |
| L3 | `phase/_constphase.py`, `phase/_fbphasegradfrommag.py`, torch equivalent | Fractional hops truncated to their numerator (16000/55 → 16000) in the neighbours, the estimator and the heap, on both paths | rational hops throughout; `audfilters(sampling='fractional')` magnitude path on white noise -4.8 → -10.1 dB (integer hops: -9.7 → -10.1 dB) |
| L4 | `filters/_waveletfilters.py`, `phase/_fbphasegradfrommag.py`, torch equivalent | A Nyquist complement was appended when the top wavelet already sat at Nyquist (the default), duplicating the centre frequency; the estimator divided by the zero gap | no complement there (admissibility predictor treats the top wavelet as the edge; 162 geometries agree with the measured response); a zero-gap side is left out. NaN in 8-52 % of magnitude-path phases → none |
| L5 | `filters/_waveletfilters.py`, `phase/_constphase.py` | Wavelet filters carried no `fs` (complements the normalised 2.0); the signal path read `fs` from `g[0]` | `fs` in Hz on every filter; explicit `fs`, else the filters' agreed one. Signal-path PGHI on a wavelet bank -4 → -32 dB |
| L6 | `torch/phase/_fbphasegradfrommag.py` | Per-coefficient Python loop; float32 neighbour positions | vectorised, bit-identical to NumPy in float64, about 300x faster (1.4 s → 5 ms); positions float64 |
| L7 | CI | `ruff check` and `ruff format --check` failed at `53bb8d2` | clean |
| L8 | `filters/_wavelet.py` | The equivalent Cauchy order behind `info["tfr"]` (LTFAT's `wpghi_findalpha`) was not ported: `tfr` = 0 on every channel of Morlet and spline banks | ported; within 5e-5 of a brute-force bandwidth match; magnitude-path NaN phases 80-94 % → none, SC -19 to -29 dB on two speech signals, with `tfr` scaled by 1/2 or 2 costing 3-12 dB |

## Found while testing the 0.2.0 release, 2026-12-28

A test failed with the oldest supported SciPy (1.10) and passed with the
newest; the defect was there with both. Regression test:
`tests/regressions/test_framemuleigs_2026_12_28.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| R1 | `operators/_framemul.py`, torch equivalent | `framemuleigs`, complex symbol or unequal frames: above L = 200 ARPACK gave complex vectors to `framemul`, which in real mode drops the imaginary part of its result, so the operator was not linear. Torch symmetrised every multiplier | leading eigenvalue 1.830 (ERB bank, L = 864) → 1.728, the full matrix's; real and complex symbols and unequal frames agree with it to 1e-7 in both backends |

## Found by running the frame identities over all designers, 2027-01-01

The identity battery of research paper W42: every designer over its discrete
options, each bank checked against the frame identities and a few design
identities. Regression test: `tests/regressions/test_two_sided_banks_2027_01_01.py`.

| # | Area | Defect | Was → is |
|---|---|---|---|
| N1 | `filters/_waveletfilters.py` | With `freqrange='complex'` the filters were ordered positive, negative and their `info` negative, positive, so `fc`, and every per-channel quantity in `info`, belonged to another channel. Reconstruction does not use `fc` and stayed exact | default bank at 16 kHz: 1 of 179 centre frequencies right, a +1000 Hz tone in a channel labelled -399 Hz → all right |
| N2 | `filters/_warpedfilters.py`, `_warpedfilters_design.py` | With `freqrange='complex'` and a warp that is defined at zero (ERB, linear), the window of a negative channel was placed at +abs(fc). The audit's item 2 had covered warps that diverge at zero | ERB warp, 66 channels: all 32 negative channels differed from the mirror image of their twin (relative error about 1) → built as the mirror image, bitwise |
| N3 | `phase/_phasegrad.py` | A channel narrower than one DFT bin is empty (G10), and the phase gradient indexed into it | `waveletfilters(16000, 384)`: `IndexError` from the phase gradient and reassignment → runs |
| N4 | `filterbanks/_core.py` | The convention check summed energy bin by bin, so the skirts of very low channels counted as negative frequencies | `greenwoodfilters(16000, 512, sampling='uniform')` taken for two-sided, `ifilterbankiter` 19 % wrong → recognised, exact |
| N5 | `filterbanks/_core.py`, torch equivalents | `ifilterbankiter` and `filterbankiter` returned the real part of a complex solution without a warning | complex signal through a two-sided bank: error 0.75 → 1e-15; real signals still give real arrays |
| N6 | `torch/filterbanks/_frame.py` | `filterbankiter(alg='pcg')` kept defect 17 (a frequency-domain diagonal applied to a time-domain residual) after the NumPy twin was fixed | applied in the Fourier domain |
| N7 | `filterbanks/_core.py` | The convention check took every FIR filter for two-sided; a modulated one is complex and single-sided | `ifilterbankiter` on a bank of 9 modulated Hann filters 7 % wrong → exact |
| N8 | `torch/filterbanks/_core.py`, `torch/core/_core.py` | FIR synthesis was not folded with `real=True`, the default, and raised when filter and coefficients had different types. Defect 4's test used `real=False` | `RuntimeError` or the unfolded signal → equals NumPy |
| N9 | `filters/_freqwavelet.py`, `_waveletfilters.py` | The support of a negative wavelet was clamped to end at DC, so every negative channel stored its tail down to bin 0 and needed a smaller hop than its positive twin | `waveletfilters(16000, 384, fmin=300, bins=6, freqrange='complex')`: hop 18 against 27 at 767 Hz, and with it another gain → built as the mirror image |
| N10 | `filters/_warpedfilters.py` | The support of every channel was stored one bin too low: it held the bin below the support and lost its top bin. The window was evaluated periodically, so in very narrow channels the bin outside got the weight of the peak | ERB warp, L = 256, channel at 164 Hz (bin 2.6) peaked at bin 1 → at its centre |

## Minor, recorded for completeness

- `filterbankconstphase`'s `usedmask` — computed and discarded since v0.1.0 —
  is now returned, as part of the return-type alignment above.

## Verified clean

Worth recording, so the same ground is not re-covered:

- Perfect reconstruction on the painless path — `audfilters` 5.2e-16,
  `cqtfilters` 4.5e-16, `greenwoodfilters` 4.8e-16 — and tight-frame round trips
  at the same level.
- Analysis linearity (5.9e-14), shift covariance (3.7e-15), Parseval/energy
  relations, `pack`/`unpack` round trip (exact), `filterbankscale`.
- Adjointness of the frequency-domain path (ratio 1.0 + 1e-15j).
- `partial_tighten` reaches κ = 1.000000 exactly for `audfilters` and `cqtfilters`.
- `sigproc.thresh`: all three modes exact against their definitions, real and
  complex, including the `largest` fraction and count modes.
- `framemul`/`framemuladj` adjointness (1.3e-15); `framemulinv` residual honest;
  `framemulappr(real=True)` provably HS-optimal against a brute-force `lstsq`.
- No inert parameters in `audfilters`, `cqtfilters`, `greenwoodfilters` —
  every documented keyword measurably changes the output.
- torch/NumPy parity ≤ 1.7e-14 for the frequency-domain paths across five
  designers × four sampling modes, mono and multichannel, `stack=True`;
  `gradcheck` passes.
- `torch.filters._biquad` matches NumPy to ≤ 1.4e-14 for every norm, and
  gradients reach the `rho`/`phi` pole parameters.
