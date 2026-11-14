"""One adapter per (library, transform family): the common interface every
reconstruction and throughput task drives.

    ad = make("cqt", "nsgt", bpo=24)
    ad.setup(L, fs)          # build filters / windows / duals / plans
    c = ad.analysis(x)       # the library's own coefficient object
    y = ad.synthesis(c)      # back to a length-L real signal (None if none)

Rules this file follows, stated once so each adapter does not repeat them:

1.  Every library is configured through its **documented public API**, with
    its defaults unless the task fixes a parameter for matching (window,
    hop, bins per octave, frequency range, channel count).  Every deviation
    from a default is written in ``notes``.
2.  Anything a library pre-computes in its constructor (windows, duals, FFT
    plans, kernels) is ``setup``; it is timed separately and never inside
    ``analysis`` / ``synthesis``.  For cool-frames that means evaluating the
    filters once with the public ``filterbankwin`` (see ``prepared``).
3.  ``float64`` wherever the library supports it; the adapter records the
    dtype it actually ran in.
4.  A library bug is never patched in place.  The one runtime shim in this
    bundle (nsgt, see ``_nsgt``) is a single-expression compatibility fix
    applied in memory, documented in ``env/SHIMS.md``.
"""

from __future__ import annotations

import inspect
import os
import warnings

import numpy as np

os.environ.setdefault("SSQ_PARALLEL", "0")      # ssqueezepy: single thread

FMIN_CQT = 32.70319566257483                   # C1, librosa's default fmin


class Adapter:
    lib = "?"
    family = "?"
    label = "?"
    dtype = "float64"
    inverse = "exact"            # "exact" | "approximate" | "none"
    notes = ""

    def setup(self, L: int, fs: float) -> None:
        self.L, self.fs = int(L), float(fs)

    def analysis(self, x):
        raise NotImplementedError

    def synthesis(self, c):
        return None

    # --- bookkeeping -----------------------------------------------------
    def n_real(self, c) -> int:
        """Number of real numbers stored (a complex coefficient counts 2)."""
        tot = 0
        for a in (c if isinstance(c, (list, tuple)) else [c]):
            a = np.asarray(_np(a))
            tot += a.size * (2 if np.iscomplexobj(a) else 1)
        return int(tot)

    def channels(self) -> int | None:
        return getattr(self, "_M", None)

    def describe(self) -> dict:
        return {"lib": self.lib, "family": self.family, "label": self.label,
                "dtype": self.dtype, "inverse": self.inverse,
                "notes": self.notes, "channels": self.channels()}


def _np(a):
    try:
        import torch
        if isinstance(a, torch.Tensor):
            a = a.detach()
            if a.is_complex():
                return a.numpy()
            return a.numpy()
    except Exception:
        pass
    return a


# ==========================================================================
# cool-frames
# ==========================================================================


class _CFFilterbank(Adapter):
    """Any cool-frames designer -> filterbank / ifilterbank with the canonical
    dual.  ``prepared=True`` evaluates the filter callables once with the
    public ``filterbankwin`` (what LTFAT users do with ``filterbankwin``
    too); ``prepared=False`` is the README quick-start path, which
    re-evaluates every filter on every call."""

    lib = "cool-frames"

    def __init__(self, prepared: bool = True):
        self.prepared = prepared

    def design(self, L, fs):
        raise NotImplementedError

    def setup(self, L, fs):
        from cool_frames.filterbanks import filterbankdual, filterbankwin
        super().setup(L, fs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g, a, fc, Lf, info = self.design(L, fs)
            gd = filterbankdual(g, a, Lf, real=True)
        self.g_raw, self.a, self.fc, self.Lf, self.info = g, a, fc, Lf, info
        if self.prepared:
            self.g = filterbankwin(g, a, Lf)[0]
            self.gd = filterbankwin(gd, a, Lf)[0]
        else:
            self.g, self.gd = g, gd
        self._M = len(g)

    def analysis(self, x):
        from cool_frames.filterbanks import filterbank
        return filterbank(x, self.g, self.a, self.Lf)

    def synthesis(self, c):
        from cool_frames.filterbanks import ifilterbank
        return ifilterbank(c, self.gd, self.a, self.L, real=True)

    def kappa(self):
        from cool_frames.filterbanks import filterbankbounds
        A, B = filterbankbounds(self.g_raw, self.a, self.Lf, real=True)
        return float(B / A) if A > 0 else float("inf")


class CFGabor(Adapter):
    """``cool_frames.gabor``: dgtreal / idgtreal with the canonical dual."""

    lib, family = "cool-frames", "stft"
    label = "cool-frames (gabor.dgtreal)"

    def __init__(self, win=1024, hop=256, M=None, window="hann"):
        self.win, self.hop, self.M, self.window = win, hop, M or win, window

    def setup(self, L, fs):
        from cool_frames.filters import firwin
        from cool_frames.gabor import gabdual
        super().setup(L, fs)
        self.g = firwin(self.window, self.win)
        # painless (window no longer than M): the canonical dual is FIR and is
        # computed at the window length, as LTFAT does; otherwise at length L
        self.gd = (gabdual(self.g, self.hop, self.M) if self.win <= self.M
                   else gabdual(self.g, self.hop, self.M, L))
        self._M = self.M // 2 + 1

    def analysis(self, x):
        from cool_frames.gabor import dgtreal
        return dgtreal(x, self.g, self.hop, self.M)

    def synthesis(self, c):
        from cool_frames.gabor import idgtreal
        return idgtreal(c, self.gd, self.hop, self.M, self.L)


class CFGabFilters(_CFFilterbank):
    family = "stft"
    label = "cool-frames (gabfilters)"

    def __init__(self, win=1024, hop=256, prepared=True):
        super().__init__(prepared)
        self.win, self.hop = win, hop

    def design(self, L, fs):
        from cool_frames.filters import gabfilters
        return gabfilters(fs, L, M=self.win, a=self.hop)


class CFCQT(_CFFilterbank):
    family = "cqt"

    def __init__(self, bpo=12, fmin=FMIN_CQT, prepared=True):
        super().__init__(prepared)
        self.bpo, self.fmin = bpo, fmin
        self.label = "cool-frames (cqtfilters)"
        self.notes = "fmax = Nyquist; low/high edge filters complete the frame"

    def design(self, L, fs):
        from cool_frames.filters import cqtfilters
        return cqtfilters(fs, L, fmin=self.fmin, bins=self.bpo)


class CFAud(_CFFilterbank):
    family = "aud"

    def __init__(self, scale="erb", M=None, prepared=True):
        super().__init__(prepared)
        self.scale, self.Mreq = scale, M
        self.label = f"cool-frames (audfilters, {scale})"

    def design(self, L, fs):
        from cool_frames.filters import audfilters
        kw = {} if self.Mreq is None else {"M": self.Mreq}
        return audfilters(fs, L, scale=self.scale, **kw)


class CFWavelet(_CFFilterbank):
    family = "wavelet"

    def __init__(self, bins=12, prepared=True):
        super().__init__(prepared)
        self.bins = bins
        self.label = "cool-frames (waveletfilters)"
        self.notes = "Cauchy wavelet (default), painless=True (default)"

    def design(self, L, fs):
        from cool_frames.filters import waveletfilters
        return waveletfilters(fs, L, bins=self.bins)


# ==========================================================================
# uniform STFT comparands
# ==========================================================================


class ScipySTFT(Adapter):
    lib, family, label = "scipy", "stft", "SciPy (ShortTimeFFT)"
    notes = "periodic Hann; canonical dual window computed by ShortTimeFFT"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        from scipy.signal import ShortTimeFFT, get_window
        super().setup(L, fs)
        w = get_window("hann", self.win, fftbins=True)
        self.S = ShortTimeFFT(w, hop=self.hop, fs=fs, mfft=self.win,
                              fft_mode="onesided")
        self._M = self.win // 2 + 1

    def analysis(self, x):
        return self.S.stft(x)

    def synthesis(self, c):
        return self.S.istft(c, k1=self.L)


class LibrosaSTFT(Adapter):
    lib, family, label = "librosa", "stft", "librosa (stft/istft)"
    notes = "defaults: center=True, pad_mode='constant'"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        super().setup(L, fs)
        self._M = self.win // 2 + 1

    def analysis(self, x):
        import librosa
        return librosa.stft(x, n_fft=self.win, hop_length=self.hop,
                            window="hann")

    def synthesis(self, c):
        import librosa
        return librosa.istft(c, hop_length=self.hop, n_fft=self.win,
                             window="hann", length=self.L)


class TorchSTFT(Adapter):
    lib, family, label = "torch", "stft", "PyTorch (torch.stft/istft)"
    notes = "float64 tensors, periodic Hann, center=True"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        import torch
        super().setup(L, fs)
        self.w = torch.hann_window(self.win, periodic=True, dtype=torch.float64)
        self._M = self.win // 2 + 1

    def analysis(self, x):
        import torch
        xt = torch.as_tensor(x, dtype=torch.float64)
        return torch.stft(xt, self.win, self.hop, window=self.w,
                          return_complex=True, center=True)

    def synthesis(self, c):
        import torch
        return torch.istft(c, self.win, self.hop, window=self.w,
                           length=self.L).numpy()


class TorchaudioSTFT(Adapter):
    lib, family, label = "torchaudio", "stft", "torchaudio (Spectrogram)"
    notes = "Spectrogram(power=None) / InverseSpectrogram, float64 window"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        import torch
        import torchaudio.transforms as T
        super().setup(L, fs)
        wf = lambda n, **kw: torch.hann_window(n, dtype=torch.float64, **kw)  # noqa: E731
        self.fwd = T.Spectrogram(n_fft=self.win, hop_length=self.hop,
                                 power=None, window_fn=wf)
        self.inv = T.InverseSpectrogram(n_fft=self.win, hop_length=self.hop,
                                        window_fn=wf)
        self._M = self.win // 2 + 1

    def analysis(self, x):
        import torch
        return self.fwd(torch.as_tensor(x, dtype=torch.float64))

    def synthesis(self, c):
        return self.inv(c, length=self.L).numpy()


class NnAudioSTFT(Adapter):
    lib, family = "nnAudio", "stft"
    notes = "conv1d kernels; float32 is the library default"

    def __init__(self, win=1024, hop=256, double=False):
        self.win, self.hop, self.double = win, hop, double
        self.dtype = "float64" if double else "float32"
        self.label = f"nnAudio (STFT, {self.dtype})"

    def setup(self, L, fs):
        import nnAudio.features as nf
        super().setup(L, fs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = nf.STFT(n_fft=self.win, hop_length=self.hop, window="hann",
                             iSTFT=True, output_format="Complex", sr=int(fs),
                             verbose=False)
        if self.double:
            self.m = self.m.double()
        self._M = self.win // 2 + 1

    def analysis(self, x):
        import torch
        dt = torch.float64 if self.double else torch.float32
        return self.m(torch.as_tensor(x, dtype=dt)[None])

    def synthesis(self, c):
        return self.m.inverse(c, onesided=True, length=self.L).squeeze(0).numpy()

    def n_real(self, c):
        return int(np.asarray(_np(c)).size)          # (..., 2) real/imag


class SsqSTFT(Adapter):
    lib, family, label = "ssqueezepy", "stft", "ssqueezepy (stft/istft)"
    notes = "dtype='float64' requested explicitly (library default float32)"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        super().setup(L, fs)
        self._M = self.win // 2 + 1

    def analysis(self, x):
        import ssqueezepy as sq
        return sq.stft(x, window="hann", n_fft=self.win, win_len=self.win,
                       hop_len=self.hop, dtype="float64")

    def synthesis(self, c):
        import ssqueezepy as sq
        return sq.istft(c, window="hann", n_fft=self.win, win_len=self.win,
                        hop_len=self.hop, N=self.L)


class LtfatpySTFT(Adapter):
    lib, family, label = "ltfatpy", "stft", "ltfatpy (dgtreal)"
    notes = "LTFAT C backend; periodic Hann in DFT ordering; gabdual"

    def __init__(self, win=1024, hop=256):
        self.win, self.hop = win, hop

    def setup(self, L, fs):
        from ltfatpy.gabor.gabdual import gabdual
        from scipy.signal import get_window
        super().setup(L, fs)
        self.g = np.fft.fftshift(get_window("hann", self.win, fftbins=True))
        self.gd = gabdual(self.g, self.hop, self.win, L)
        self._M = self.win // 2 + 1

    def analysis(self, x):
        from ltfatpy import dgtreal
        return dgtreal(x, self.g, self.hop, self.win)[0]

    def synthesis(self, c):
        from ltfatpy import idgtreal
        return idgtreal(c, self.gd, self.hop, self.win, self.L)[0]


# ==========================================================================
# constant-Q comparands
# ==========================================================================


_NSGT_SHIMMED = False


def _nsgt():
    """Import nsgt with the one documented runtime shim.

    nsgt 0.19 clips an *integer* window-length array in place with a float
    upper bound (``np.clip(M, min_win, np.inf, out=M)``), which every NumPy
    release since the same-kind casting rule became an error rejects.  The
    shim swaps that expression for ``np.maximum(M, min_win, out=M)`` -- the
    same lower clip, no upper bound -- in memory.  Nothing on disk changes.
    """
    global _NSGT_SHIMMED
    import sys
    import numpy
    numpy_fft = sys.modules.get("numpy.fft") or __import__("numpy.fft").fft
    import nsgt
    # nsgt.fft monkey-patches numpy.fft to pyFFTW's interface *for the whole
    # process* when pyFFTW is installed.  Undo that, so that every library in
    # a task (cool-frames included) runs on NumPy's FFT; nsgt then uses
    # NumPy's FFT too.  nsgt with pyFFTW is measured separately, in its own
    # process (nsgt_pyfftw_probe), where it cannot affect anyone else.
    numpy.fft = numpy_fft
    if not _NSGT_SHIMMED:
        import nsgt.cq as cq
        import nsgt.nsgfwin_sl as m
        import nsgt.slicq as sq
        src = inspect.getsource(m)
        old = "np.clip(M, min_win, np.inf, out=M)"
        assert src.count(old) == 2, "nsgt source changed; re-check the shim"
        src = src.replace(old, "np.maximum(M, min_win, out=M)")
        exec(compile(src, m.__file__, "exec"), m.__dict__)
        cq.nsgfwin = m.nsgfwin
        sq.nsgfwin = m.nsgfwin
        _NSGT_SHIMMED = True
    return nsgt


class _NSGTBase(Adapter):
    lib = "nsgt"
    notes = ("NSGT(real=True, reducedform=0); NumPy FFT (nsgt's process-wide pyFFTW patch "
             "reverted, see _nsgt); runtime shim (SHIMS.md)")

    def scale(self, fs):
        raise NotImplementedError

    def setup(self, L, fs):
        super().setup(L, fs)
        nsgt = _nsgt()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.tr = nsgt.NSGT(self.scale(fs), int(fs), int(L), real=True,
                                matrixform=False, reducedform=0)
        self._M = None

    def analysis(self, x):
        c = list(self.tr.forward(x))
        self._M = len(c)
        return c

    def synthesis(self, c):
        return np.asarray(self.tr.backward(c)).real


_PYFFTW_PROBE = r"""
import os, sys, json, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYFFTW_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, {src!r})
warnings.simplefilter("ignore")
import numpy as np
import nsgt
import inspect, nsgt.nsgfwin_sl as m, nsgt.cq as cq, nsgt.slicq as sq
src = inspect.getsource(m).replace("np.clip(M, min_win, np.inf, out=M)", "np.maximum(M, min_win, out=M)")
exec(compile(src, m.__file__, "exec"), m.__dict__); cq.nsgfwin = m.nsgfwin; sq.nsgfwin = m.nsgfwin
from nsgt.fft import ENGINE
assert ENGINE == "PYFFTW", ENGINE
from nsgt.fscale import Scale
class ErbScale(Scale):
    def __init__(self, fmin, fmax, bnds):
        Scale.__init__(self, bnds)
        self.emin = 21.4 * np.log10(1 + 0.00437 * fmin)
        self.emax = 21.4 * np.log10(1 + 0.00437 * fmax)
        self.de = (self.emax - self.emin) / (bnds - 1)
    def F(self, bnd=None):
        if bnd is None:
            bnd = np.arange(self.bnds)
        e = self.emin + np.asarray(bnd) * self.de
        return (10 ** (e / 21.4) - 1) / 0.00437
scale = {scale}
L, fs = {L}, {fs}
x = np.random.default_rng(20260919).standard_normal(L)
def mk():
    return nsgt.NSGT(scale, int(fs), int(L), real=True, matrixform=False, reducedform=0)
mk(); t0 = time.perf_counter(); tr = mk(); setup = time.perf_counter() - t0
def med(fn, n=7):
    fn(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
c = list(tr.forward(x))
ana = med(lambda: list(tr.forward(x)))
syn = med(lambda: tr.backward(c))
err = float(np.linalg.norm(np.asarray(tr.backward(c)).real - x) / np.linalg.norm(x))
print(json.dumps({{"engine": ENGINE, "setup_s": setup, "analysis_s": ana, "synthesis_s": syn, "err": err}}))
"""


def nsgt_pyfftw_probe(scale_expr: str, L: int, fs: float) -> dict:
    """nsgt with its pyFFTW backend, timed in a separate process so that its
    process-wide numpy.fft patch cannot touch any other library's timing."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    code = _PYFFTW_PROBE.format(src=str(Path(__file__).resolve().parent), scale=scale_expr,
                                L=int(L), fs=float(fs))
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=600)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")][-1]
        return json.loads(line)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


class NSGTCQ(_NSGTBase):
    family = "cqt"

    def __init__(self, bpo=12, fmin=FMIN_CQT, fmax=None):
        self.bpo, self.fmin, self.fmax = bpo, fmin, fmax
        self.label = "nsgt (OctScale)"

    def scale(self, fs):
        nsgt = _nsgt()
        # one bin below Nyquist: gives exactly cool-frames' channel count
        fmax = self.fmax or fs / 2 / 2 ** (1 / self.bpo)
        return nsgt.OctScale(self.fmin, fmax, self.bpo)


def _erb_scale_cls():
    nsgt = _nsgt()
    from nsgt.fscale import Scale

    class ErbScale(Scale):
        """ERB-rate spaced centre frequencies (Glasberg & Moore 1990),
        written against nsgt's documented ``Scale`` extension point."""

        def __init__(self, fmin, fmax, bnds):
            Scale.__init__(self, bnds)
            self.emin = 21.4 * np.log10(1 + 0.00437 * fmin)
            self.emax = 21.4 * np.log10(1 + 0.00437 * fmax)
            self.de = (self.emax - self.emin) / (bnds - 1)

        def F(self, bnd=None):
            if bnd is None:
                bnd = np.arange(self.bnds)
            e = self.emin + np.asarray(bnd) * self.de
            return (10 ** (e / 21.4) - 1) / 0.00437

    return ErbScale


class NSGTAud(_NSGTBase):
    family = "aud"

    def __init__(self, scale="erb", fmin=None, fmax=None, bnds=None):
        self.kind, self.fmin, self.fmax, self.bnds = scale, fmin, fmax, bnds
        self.label = f"nsgt ({'ErbScale' if scale == 'erb' else 'MelScale'})"
        if scale == "erb":
            self.notes = (_NSGTBase.notes + "; ErbScale is a 10-line subclass "
                          "of nsgt.fscale.Scale (nsgt ships no ERB scale)")

    def scale(self, fs):
        nsgt = _nsgt()
        if self.kind == "erb":
            return _erb_scale_cls()(self.fmin, self.fmax, self.bnds)
        return nsgt.MelScale(self.fmin, self.fmax, self.bnds)


class LibrosaCQT(Adapter):
    lib, family = "librosa", "cqt"
    inverse = "approximate"

    def __init__(self, bpo=12, fmin=FMIN_CQT, hop=512, n_octaves=8.0):
        self.bpo, self.fmin, self.hop, self.n_octaves = bpo, fmin, hop, n_octaves
        self.label = "librosa (cqt/icqt)"
        self.notes = (f"n_bins = {n_octaves} octaves x bpo (C1 to ~8.2 kHz; the "
                      "widest range over which icqt stays stable -- see the "
                      "n_bins probe in t02); hop_length=512 (default); icqt is "
                      "documented as approximate")

    def setup(self, L, fs):
        super().setup(L, fs)
        if self.n_octaves == "max":
            self.n_bins = _librosa_max_nbins(self.bpo, self.fmin, self.hop, fs)
        else:
            self.n_bins = int(round(self.n_octaves * self.bpo))
        self._M = self.n_bins
        self.fmax = self.fmin * 2 ** ((self.n_bins - 1) / self.bpo)

    def analysis(self, x):
        import librosa
        return librosa.cqt(x, sr=self.fs, fmin=self.fmin, n_bins=self.n_bins,
                           bins_per_octave=self.bpo, hop_length=self.hop)

    def synthesis(self, c):
        import librosa
        return librosa.icqt(c, sr=self.fs, fmin=self.fmin,
                            bins_per_octave=self.bpo, hop_length=self.hop,
                            length=self.L)


def _librosa_max_nbins(bpo, fmin, hop, fs) -> int:
    """The largest n_bins librosa.cqt accepts below Nyquist."""
    import librosa
    nb = int(np.floor(bpo * np.log2(fs / 2 / fmin)))
    probe = np.zeros(8192)
    for n in range(nb, nb - 3 * bpo, -1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                librosa.cqt(probe, sr=fs, fmin=fmin, n_bins=n,
                            bins_per_octave=bpo, hop_length=hop)
            return n
        except Exception:
            continue
    raise RuntimeError("no n_bins accepted")


class NnAudioCQT(Adapter):
    lib, family = "nnAudio", "cqt"
    inverse = "none"

    def __init__(self, bpo=12, fmin=FMIN_CQT, hop=512, n_bins=None, variant="1992v2",
                 double=True):
        self.bpo, self.fmin, self.hop, self.n_bins = bpo, fmin, hop, n_bins
        self.variant, self.double = variant, double
        self.dtype = "float64" if double else "float32"
        self.label = f"nnAudio (CQT{variant})"
        self.notes = "complex output, no inverse; module cast to float64"

    def setup(self, L, fs):
        import nnAudio.features as nf
        import torch
        super().setup(L, fs)
        nb = self.n_bins or int(round(8 * self.bpo))
        cls = nf.CQT1992v2 if self.variant == "1992v2" else nf.CQT2010v2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = cls(sr=int(fs), hop_length=self.hop, fmin=self.fmin, n_bins=nb,
                         bins_per_octave=self.bpo, output_format="Complex", verbose=False)
        if self.double:
            self.m = self.m.to(torch.float64)
        self._M = nb

    def analysis(self, x):
        import torch
        dt = torch.float64 if self.double else torch.float32
        return self.m(torch.as_tensor(x, dtype=dt)[None])

    def n_real(self, c):
        return int(np.asarray(_np(c)).size)


# ==========================================================================
# auditory comparands
# ==========================================================================


class HybraISAC(Adapter):
    """hybra ISAC.  Its decoder returns a complex tensor; the reconstruction
    of a real signal is taken as its real part (``gain='re'``).  Because the
    decoder's built-in normalisation turns out not to match the encoder
    (measured in t03), the task also reports the best possible *scalar* gain
    on that real part (``gain='oracle'``, least squares against the true
    signal) -- an upper bound on what any normalisation fix could give."""

    lib, family = "hybra", "aud"
    dtype = "float32"
    inverse = "approximate"

    def __init__(self, scale="erb", M=40, kernel_size=None, tighten=False,
                 fit_decoder=False, double=True):
        self.scale, self.Mreq, self.ks = scale, M, kernel_size
        self.tighten, self.fit, self.double = tighten, fit_decoder, double
        self.dtype = "float64" if double else "float32"
        opt = "+".join(k for k, v in (("tighten", tighten),
                                       ("fit_decoder", fit_decoder)) if v)
        self.label = f"hybra (ISAC, {scale}{', ' + opt if opt else ''})"
        self.notes = ("kernels built as complex64, cast to complex128 (float64 run); "
                      f"kernel_size={'default 128' if kernel_size is None else kernel_size}; "
                      "the decoder recomputes frame_bounds (a Python loop over "
                      "polyphase components) on every call")

    def setup(self, L, fs):
        import contextlib
        import io

        import hybra
        super().setup(L, fs)
        kw = dict(fs=int(fs), L=int(L), num_channels=self.Mreq, scale=self.scale,
                  tighten=self.tighten, fit_decoder=self.fit)
        if self.ks is not None:
            kw["kernel_size"] = self.ks
        import torch
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = hybra.ISAC(**kw)
            if self.double:
                # not .to(torch.float64): that drops the imaginary part of
                # hybra's complex kernels (see _common.torch_module_to)
                from _common import torch_module_to
                self.m = torch_module_to(self.m, torch.float64)
                assert self.m.kernels.dtype == torch.complex128
        self.Lh = int(self.m.Ls)
        self._M = self.Mreq

    def _pad(self, x):
        import torch
        x = np.asarray(x, dtype=float)
        if x.size < self.Lh:
            x = np.concatenate([x, np.zeros(self.Lh - x.size)])
        return torch.as_tensor(x, dtype=torch.float64 if self.double else torch.float32)[None]

    def analysis(self, x):
        return self.m(self._pad(x))

    def synthesis(self, c):
        return self.m.decoder(c).squeeze(0).real.numpy()[: self.L]

    def kappa(self):
        v = self.m.condition_number
        v = v() if callable(v) else v
        return float(v)


class AnalysisOnly(Adapter):
    """Magnitude front ends with no inverse: timed for analysis, nothing else."""

    inverse = "none"

    def __init__(self, lib, family, label, build, call, dtype="float32",
                 notes=""):
        self.lib, self.family, self.label = lib, family, label
        self._build, self._call = build, call
        self.dtype, self.notes = dtype, notes

    def setup(self, L, fs):
        super().setup(L, fs)
        self.obj = self._build(L, fs)

    def analysis(self, x):
        return self._call(self.obj, x)


def librosa_mel(n_mels=128, win=1024, hop=256):
    def build(L, fs):
        return dict(sr=fs, n_fft=win, hop_length=hop, n_mels=n_mels)

    def call(kw, x):
        import librosa
        return librosa.feature.melspectrogram(y=x, **kw)

    return AnalysisOnly("librosa", "aud", "librosa (melspectrogram)", build,
                        call, dtype="float64",
                        notes=f"n_mels={n_mels}, n_fft={win}, hop={hop}; power spectrogram")


def torchaudio_mel(n_mels=128, win=1024, hop=256):
    def build(L, fs):
        import torch
        import torchaudio.transforms as T
        return T.MelSpectrogram(sample_rate=int(fs), n_fft=win, hop_length=hop,
                                n_mels=n_mels).to(torch.float64)

    def call(m, x):
        import torch
        return m(torch.as_tensor(x, dtype=torch.float64))

    return AnalysisOnly("torchaudio", "aud", "torchaudio (MelSpectrogram)",
                        build, call, dtype="float64",
                        notes=f"n_mels={n_mels}, n_fft={win}, hop={hop}")


def nnaudio_gammatone(n_bins=64, win=1024, hop=256):
    def build(L, fs):
        import nnAudio.features as nf
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return nf.Gammatonegram(sr=int(fs), n_fft=win, hop_length=hop,
                                    n_bins=n_bins, verbose=False).to(torch.float64)

    def call(m, x):
        import torch
        return m(torch.as_tensor(x, dtype=torch.float64)[None])

    return AnalysisOnly("nnAudio", "aud", "nnAudio (Gammatonegram)", build,
                        call, dtype="float64", notes=f"n_bins={n_bins}, n_fft={win}, hop={hop}")


def nnaudio_mel(n_mels=128, win=1024, hop=256):
    def build(L, fs):
        import nnAudio.features as nf
        import torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return nf.MelSpectrogram(sr=int(fs), n_fft=win, hop_length=hop,
                                     n_mels=n_mels, verbose=False).to(torch.float64)

    def call(m, x):
        import torch
        return m(torch.as_tensor(x, dtype=torch.float64)[None])

    return AnalysisOnly("nnAudio", "aud", "nnAudio (MelSpectrogram)", build,
                        call, dtype="float64", notes=f"n_mels={n_mels}, n_fft={win}, hop={hop}")


# ==========================================================================
# wavelet comparands
# ==========================================================================


class SsqCWT(Adapter):
    lib, family = "ssqueezepy", "wavelet"
    inverse = "approximate"

    def __init__(self, nv=12, wavelet="gmw"):
        self.nv, self.wavelet = nv, wavelet
        self.label = f"ssqueezepy (cwt/icwt, nv={nv})"
        self.notes = ("generalized Morse wavelet (default), float64 wavelet; "
                      "icwt = one-integral inverse (default)")

    def setup(self, L, fs):
        import ssqueezepy as sq
        super().setup(L, fs)
        self.w = sq.Wavelet(self.wavelet, dtype="float64")
        self.scales = None

    def analysis(self, x):
        import ssqueezepy as sq
        Wx, scales = sq.cwt(x, self.w, nv=self.nv, fs=self.fs)
        self.scales = scales
        self.x_mean = float(np.mean(x))   # icwt's documented way to restore DC
        self._M = Wx.shape[0]
        return Wx

    def synthesis(self, c):
        import ssqueezepy as sq
        return sq.icwt(c, self.w, scales=self.scales, nv=self.nv,
                       x_mean=self.x_mean)


class PywtCWT(Adapter):
    lib, family, inverse = "pywt", "wavelet", "none"
    label = "PyWavelets (cwt)"
    notes = "complex Morlet 'cmor1.5-1.0', method='fft', scales matched to 12/oct"

    def __init__(self, n_scales=None, bins=12, fmin=20.0):
        self.n_scales, self.bins, self.fmin = n_scales, bins, fmin

    def setup(self, L, fs):
        import pywt
        super().setup(L, fs)
        n = self.n_scales or int(np.ceil(self.bins * np.log2(fs / 2 / self.fmin)))
        freqs = self.fmin * 2 ** (np.arange(n) / self.bins)
        fc = pywt.central_frequency("cmor1.5-1.0")
        self.scales = fc * fs / freqs
        self._M = n

    def analysis(self, x):
        import pywt
        return pywt.cwt(x, self.scales, "cmor1.5-1.0", sampling_period=1 / self.fs,
                        method="fft")[0]


# ==========================================================================
# registry
# ==========================================================================


def stft_family(win=1024, hop=256) -> list[Adapter]:
    return [CFGabor(win, hop), CFGabFilters(win, hop), LtfatpySTFT(win, hop),
            ScipySTFT(win, hop), LibrosaSTFT(win, hop), TorchSTFT(win, hop),
            TorchaudioSTFT(win, hop), NnAudioSTFT(win, hop),
            NnAudioSTFT(win, hop, double=True), SsqSTFT(win, hop)]


def probe_row(base: dict, probe: dict, label: str) -> dict:
    """A table row for an nsgt-with-pyFFTW measurement, derived from the
    in-process nsgt row (same transform, same coefficients) plus the timings
    of the separate process.  Marked ``sensitivity`` so the verdict ignores it."""
    row = {k: base.get(k) for k in ("lib", "family", "dtype", "inverse", "channels",
                                    "n_real_per_sample")}
    row.update({"label": label, "sensitivity": True,
                "notes": "separate process, nsgt's own pyFFTW backend (1 thread)"})
    if "error" in probe:
        row["status"] = f"probe failed: {probe['error']}"
        return row
    row.update({"status": "ok", "setup_s": probe["setup_s"],
                "analysis": {"median_s": probe["analysis_s"]},
                "synthesis": {"median_s": probe["synthesis_s"]},
                "err_median": probe["err"], "err_max": probe["err"],
                "err_inband_median": None})
    return row
