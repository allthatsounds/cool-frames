# benchmarks/comparative — cool-frames against the Python time–frequency ecosystem

Clara Hollomey
allthatsounds.com

This is the harness of the W52
manuscript (*When does frame theory pay? A task-based benchmark of cool-frames
against the Python time–frequency ecosystem*). One script per task; each writes
a JSON record carrying the environment it ran in (cool-frames commit, every
comparand's version, CPU, thread settings) and, where the task is a table, a
bare `tabular` that the manuscript `\input`s. In-text numbers come from
`results/tex/numbers.tex`, generated from the same JSON, so no number in the
paper is typed by hand.

The paper's own bundle (`W52_reproduce/` next to the manuscript in
`research/papers/`, and zipped into its Overleaf package) is this harness
plus the processed corpus, the pinned cool-frames source, the results and
the logs of the run the paper reports. Here in the repository only the code
and the data specification are kept; `results/`, `logs/` and
`data/corpus.npz` are produced by a run and are ignored by git. After a run,
read `results/STATUS.md` (what ran, when, against which commit) and
`results/VERDICT.md` (the outcome of every comparison).

## The question, and how it is answered

*When, and for which tasks, is cool-frames better than its competitors?* Each
task is phrased as a user's question, run against every library that offers
an answer, and scored by a mechanical rule (`src/t11_verdict.py`): accuracy
ties when both round-trip errors are below 1e-12 (otherwise a factor of ten
decides), costs tie when their ratio is within a factor of 1.2,
reconstruction quality ties within ±1 dB,
energy fractions (t08) within ±2 percentage points, and condition numbers
when both relative errors are below 1e-6 (single precision). Where
cool-frames is cheaper per call but dearer to set up, the cost of a single
use is scored too. A library with several settings is compared once per
criterion, at its best setting. Sensitivity rows (nsgt with pyFFTW) and
frame-bound levels are reported, not scored. The rules are the same for
every library, cool-frames included.

| script | question | comparands |
|---|---|---|
| `t00_data.py` | the data | 9 librosa example recordings, 6 synthetics |
| `t01_uniform_stft.py` | invertible STFT: cost, and what can be expressed | SciPy, librosa, PyTorch, torchaudio, nnAudio, ssqueezepy, ltfatpy |
| `t02_constant_q.py` | invertible constant-Q at 12/24/48 bins per octave | nsgt, librosa, nnAudio |
| `t03_auditory.py` | invertible ERB and mel filterbanks | nsgt, hybra, librosa, torchaudio, nnAudio |
| `t04_wavelet.py` | wavelet analysis with an inverse | ssqueezepy, PyWavelets |
| `t05_frame_diagnostics.py` | are the reported frame bounds true? (dense oracle) | hybra, ltfatpy |
| `t06_phase_uniform.py` | audio from an STFT magnitude | librosa, torchaudio, nnAudio, tifresi |
| `t06b_pghi_ties.py` | how far T6's PGHI median depends on rounding in its input (nothing timed) | none (cool-frames against itself) |
| `t07_phase_auditory.py` | audio from an auditory / constant-Q magnitude | librosa, torchaudio |
| `t08_reassignment.py` | instantaneous-frequency accuracy, clean and noisy | librosa, ssqueezepy |
| `t09_differentiable.py` | differentiable front ends: cost, gradcheck, inverse | PyTorch, torchaudio, nnAudio, hybra |
| `t10_scaling.py` | does the ranking change for long signals? | as t01–t03 |
| `t11_verdict.py` | the verdict matrix | reads t01–t10 |
| `t12_findings.py` | defects found in every library, cool-frames included | reads t01–t10, plus its own probes: twelve cool-frames defects, each measured at the commit it was found at (1f581bc, f5edebe or 5d4c2b3) and at the installed commit |
| `t13_numbers.py` | every number the manuscript's prose quotes, as LaTeX macros | reads t00–t12 and t06b |
| `figures/make_figures.py` | Figs. 1–3 | reads the JSON |

Fairness rules, stated once (details in each script's docstring and in
`env/SHIMS.md`): documented public API with defaults unless a parameter has to
be matched; setup (filters, duals, plans) timed separately from per-call work;
float64 wherever a library supports it; one thread for everyone; every
reconstruction graded with the same cool-frames Gabor transforms, never in the
method's own coordinates (t08's energy concentration is the one measure taken
in each method's own coordinates, and says so); failures recorded, never
dropped. No library is patched on disk. nsgt needs two in-memory
interventions, both in `env/SHIMS.md`: a one-expression fix without which it
does not construct under current NumPy, and undoing the process-wide
`numpy.fft` swap it performs on import (nsgt with pyFFTW is timed separately,
in its own process).

## Setup

The numbers in the manuscript were measured on the machine recorded in
`results/STATUS.md` (a 2-core x86-64 Xeon, Linux, Python 3.11, NumPy 2.4,
PyTorch 2.14 CPU, no GPU). Exact versions are pinned in `requirements.txt`;
the full environment is `env/pip_freeze_full.txt`. The paper's bundle
was set up with the same steps (installing cool-frames from a source archive
instead of from this repository), verified on Linux only; on macOS they are
untested.

1. A Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

2. cool-frames from this repository (run from `benchmarks/comparative/`).
   The paper's numbers were measured at commit `bdbdc65` on the
   `fix/benchmark-findings` branch (`env/COOL_FRAMES_COMMIT`); every result
   file records the commit it actually ran against. t12 also measures the
   defects found by the first three runs, and one found after the third, at
   the commits they were found at, 1f581bc, f5edebe and 5d4c2b3, in child
   processes: the paper's bundle carries those sources as
   `env/cool-frames_<commit>.tar.gz`, and here t12 takes them from this
   repository's history with `git archive`. The commit messages of those
   days were rewritten on 2026-09-25 (same trees; see
   `HISTORY_REWRITE_2026-09-25.md`), so a clone made since has them as
   4d6b2a8, 7e0cb6e and 8b574f6, which t12 then uses. Three numbers of t13,
   comparisons with the f5edebe run, need that run's results, which only
   the paper's bundle keeps; here they are printed as `---`:

```bash
pip install -e ../..
```

3. PyTorch as CPU wheels first (the default Linux wheel pulls CUDA), then
   the other pinned comparands:

```bash
pip install torch==2.14.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

4. The FFTW development headers, needed to build ltfatpy. On Debian or
   Ubuntu:

```bash
sudo apt-get install -y libfftw3-dev liblapack-dev libblas-dev
```

   On macOS with Homebrew:

```bash
brew install fftw
```

5. nsgt and ltfatpy import NumPy in their build scripts, so they are built
   against the installed NumPy rather than in an isolated build environment;
   tifresi pins old dependency versions it does not need and is installed
   without them:

```bash
pip install "cython<3.1" setuptools wheel
pip install --no-build-isolation nsgt==0.19 ltfatpy==1.1.2
pip install --no-deps tifresi==0.1.4
```

## Running

```bash
bash reproduce.sh all
```

runs every task in sequence (about two hours on the benchmark machine;
the timestamps are in `results/STATUS.md`; tasks are never run in parallel because
they time things), then the verdict, the
findings, the in-text numbers, the figures and `results/STATUS.md`. `bash reproduce.sh quick` skips
the three slow tasks (t06, t07, t10); `bash reproduce.sh t03_auditory` runs one
task; `bash reproduce.sh figures` rebuilds verdict, findings and figures from
existing results. Logs go to `logs/`. t10 measures hybra in a child process
under a 5 GiB memory limit: its float64 decoder outgrows that at 2^20
samples, and the point is recorded as a failure rather than taking the task
down.

`data/corpus.npz` is not in the repository. The first run of `t00_data`
downloads the nine recordings from librosa.org, cuts the excerpts and
rewrites `data/corpus_manifest.json` with their hashes; `git diff
data/corpus_manifest.json` then shows whether any excerpt differs from the
ones the paper used. See `data/DATA_SPEC.md` for provenance and licences.

## Known sensitivities

* **Timings.** Cost verdicts tie within a factor of 1.2, and several sit
  near that band: between the runs at 5d4c2b3 and bdbdc65, cool-frames'
  ERB bank per call against nsgt moved from a loss to a tie, and nsgt's own
  time for the 47.6 s constant-Q point moved by 30 % (T10). On another
  machine, expect some of the cost verdicts near 1.2 to flip; the accuracy
  and quality verdicts do not depend on the machine.
* **PGHI and rounding (`t06b_pghi_ties.py`).** PGHI's heap continues from
  the largest magnitude it has reached, as LTFAT's does, so where
  magnitudes are equal their last bits decide the order. In the click
  train every magnitude above PGHI's threshold equals another to 1e-10
  (under 0.1 % in any other signal). Computing T6's magnitudes with the
  generic filter-bank kernels instead of the DGT changes them by 1.3e-15 of
  the largest, and moves the click train, the median signal of T6's PGHI
  row, by 0.6 dB (−17.1 → −17.7 dB); the other 14 signals move by less
  than 1e-6 dB. A different FFT library or CPU can do the same, so T6's
  PGHI median may reproduce to within about 0.6 dB rather than exactly.
  The verdicts do not score PGHI alone. After 32 fast Griffin–Lim
  iterations (T6's best-quality row, which they do score) the click train
  moves by less than 0.01 dB and the median by less than 1e-8 dB.

## Layout

```
src/            one script per task, plus _common (env, timing, metrics),
                _signals (data), _adapters (one class per library x transform),
                _roundtrip (the t01-t04 protocol), _phase (reconstruction runners)
data/           DATA_SPEC.md, corpus_manifest.json (corpus.npz after a run)
results/        tNN_*.json, tex/*.tex (tables, numbers.tex), fig/*.pdf|png,
                STATUS.md, VERDICT.md
logs/           the console output of the run that produced results/
figures/        make_figures.py
env/            COOL_FRAMES_COMMIT, SHIMS.md, pip_freeze_full.txt
```
