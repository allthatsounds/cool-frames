"""Magnitude-only reconstruction: one runner per (library, method).

Every runner takes the *signal*, computes the magnitude representation the
way that library's own pipeline does, discards the phase, reconstructs, and
returns ``(y, seconds, info)``.  Only the reconstruction is timed -- the
forward magnitude computation is not -- so each row measures what a user
pays to get audio back from a magnitude they already hold.  Setup that a
method does internally on every call is inside the timed call, because that
is what the API charges.  cool-frames ``gla`` takes the canonical dual from a
cache keyed by the bank's content; ``CFBank`` computes that dual once, when
the bank is built, so the timed calls find it there as a user's repeated
calls do (t12 measures the first call, which computes it).

Grading is done by the task scripts, always with cool-frames transforms
(``_common.MultiResolutionSC``), never in the method's own coordinates.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings

import numpy as np

from _common import FS, LS, SEED


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------
# cool-frames: any designer, any of its phase-retrieval methods
# --------------------------------------------------------------------------


class CFBank:
    """A cool-frames bank prepared once (filterbankwin) and reused."""

    def __init__(self, design, name):
        from cool_frames.filterbanks import filterbankdual, filterbankwin
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g, a, fc, L, info = design()
            self.g = filterbankwin(g, a, L)[0]
            self.gd = filterbankwin(filterbankdual(g, a, L), a, L)[0]
        self.a, self.fc, self.L, self.name = a, np.asarray(fc, float), L, name
        tfr = np.asarray(info.get("tfr"), float)
        self.sqtfr = np.sqrt(np.broadcast_to(tfr, (len(g),)).copy())
        self.M = len(g)

    def mags(self, x):
        from cool_frames.filterbanks import filterbank
        return [np.abs(np.asarray(c)) for c in filterbank(x, self.g, self.a, self.L)]

    def n_mags(self, s) -> int:
        return int(sum(si.size for si in s))

    def synth(self, c):
        from cool_frames.filterbanks import ifilterbank
        return np.real(ifilterbank(c, self.gd, self.a, LS, real=True))

    # --- methods ---------------------------------------------------------
    def pghi(self, s):
        from cool_frames.phase import filterbankconstphase

        def run():
            c = filterbankconstphase(s, self.a, self.fc, sqtfr=self.sqtfr, fs=FS)[0]
            return self.synth(c), c
        (y, c), t = _timed(run)
        return y, t, {"c": c}

    def fgla(self, s, n_iter, init=None):
        """Fast GLA.  Without an initial phase it starts from a random phase
        (``startphase='rand'``, seeded), as librosa and torchaudio do by
        default, so that 'same algorithm' rows really are the same."""
        from cool_frames.phase import gla

        def run():
            if init is None:
                _, f, rr, it = gla(s, self.g, self.a, L=self.L, Ls=LS, real=True,
                                   maxit=n_iter, tol=0.0, method="fgla", alpha=0.99,
                                   startphase="rand", seed=SEED)
            else:
                _, f, rr, it = gla(init, self.g, self.a, L=self.L, Ls=LS, real=True,
                                   maxit=n_iter, tol=0.0, method="fgla", alpha=0.99,
                                   startphase="input")
            return np.real(f)[:LS]
        return (*_timed(run), {})

    def pghi_fgla(self, s, n_iter):
        y0, t0, info = self.pghi(s)
        y, t1, _ = self.fgla(s, n_iter, init=info["c"])
        return y, t0 + t1, {}

    def spsi(self, s):
        from cool_frames.phase import spsi

        def run():
            _, ph = spsi(s, self.a, self.fc, FS)
            return self.synth([si * np.exp(1j * p) for si, p in zip(s, ph)])
        return (*_timed(run), {})

    def rtisila(self, s):
        """RTISI-LA on the bank at its defaults (``maxit=5``; ``lookahead``
        and ``frame_hop`` derived from the bank)."""
        from cool_frames.phase import rtisila

        def run():
            _, f, _, _ = rtisila(s, self.g, self.a, L=self.L, Ls=LS, real=True)
            return np.real(f)[:LS]
        return (*_timed(run), {})


def cf_rtisila_window(x, win=1024, hop=256):
    """cool-frames RTISI-LA with a window: ``rtisila(s, g, a, M)``, the port of
    PHASERET's algorithm, at its defaults (``maxit=5``, ``lookahead`` =
    ceil(M/a) - 1 = 3), on the magnitude of ``gabor.dgtreal`` with the same
    Hann 1024/256 as every other row.  Zhu's windows are computed inside the
    timed call, as the function does on every call."""
    from cool_frames.filters import firwin
    from cool_frames.gabor import dgtreal
    from cool_frames.phase import rtisila
    g = firwin("hann", win)
    s = np.abs(dgtreal(np.asarray(x, float), g, hop, win))

    def run():
        _, f, _, _ = rtisila(s, g, hop, win, Ls=LS)
        return np.real(f)[:LS]
    return (*_timed(run), {"n_mags": int(s.size)})


# --------------------------------------------------------------------------
# uniform-STFT comparands
# --------------------------------------------------------------------------


def librosa_gla(x, n_iter, win=1024, hop=256):
    import librosa
    S = np.abs(librosa.stft(x, n_fft=win, hop_length=hop))
    return (*_timed(lambda: librosa.griffinlim(S, n_iter=n_iter, hop_length=hop, n_fft=win,
                                               length=LS, random_state=SEED)),
            {"n_mags": S.size})


def torchaudio_gla(x, n_iter, win=1024, hop=256):
    import torch
    import torchaudio.transforms as T
    xt = torch.as_tensor(x, dtype=torch.float64)
    wf = lambda n, **kw: torch.hann_window(n, dtype=torch.float64, **kw)  # noqa: E731
    S = T.Spectrogram(n_fft=win, hop_length=hop, power=1.0, window_fn=wf)(xt)
    gl = T.GriffinLim(n_fft=win, hop_length=hop, n_iter=n_iter, power=1.0, window_fn=wf,
                      length=LS, momentum=0.99, rand_init=True)
    torch.manual_seed(SEED)
    return (*_timed(lambda: gl(S).numpy()), {"n_mags": int(S.numel())})


def nnaudio_gla(x, n_iter, win=1024, hop=256):
    import nnAudio.features as nf
    import torch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = nf.STFT(n_fft=win, hop_length=hop, output_format="Magnitude", verbose=False)
        gl = nf.Griffin_Lim(n_fft=win, n_iter=n_iter, hop_length=hop, momentum=0.99)
    S = st(torch.as_tensor(x, dtype=torch.float32)[None])
    torch.manual_seed(SEED)
    y, t = _timed(lambda: gl(S).squeeze(0).numpy())
    y = np.concatenate([y, np.zeros(max(0, LS - y.size))])[:LS]
    return y, t, {"n_mags": int(S.numel()), "dtype": "float32"}


def tifresi_pghi(x, win=1024, hop=256):
    from tifresi.stft import GaussTF
    tf = GaussTF(hop_size=hop, stft_channels=win)
    S = tf.spectrogram(x, normalize=False)
    tf.invert_spectrogram(S)                          # warm the numba JIT
    return (*_timed(lambda: tf.invert_spectrogram(S)), {"n_mags": S.size,
                                                        "window": "Gauss (full length)"})


# --------------------------------------------------------------------------
# auditory-magnitude comparands
# --------------------------------------------------------------------------


def librosa_mel_to_audio(x, n_iter, n_mels=128, win=1024, hop=256):
    """librosa.feature.inverse.mel_to_audio, spelled out as its two documented
    steps (mel_to_stft, then griffinlim) so that the random Griffin-Lim start
    can be seeded -- mel_to_audio forwards extra keywords to filters.mel and
    exposes no random_state."""
    import librosa
    M = librosa.feature.melspectrogram(y=x, sr=FS, n_fft=win, hop_length=hop, n_mels=n_mels)

    def run():
        S = librosa.feature.inverse.mel_to_stft(M, sr=FS, n_fft=win, power=2.0)
        return librosa.griffinlim(S, n_iter=n_iter, hop_length=hop, n_fft=win, length=LS,
                                  random_state=SEED)
    return (*_timed(run), {"n_mags": M.size})


def torchaudio_mel_to_audio(x, n_iter, n_mels=128, win=1024, hop=256):
    import torch
    import torchaudio.transforms as T
    xt = torch.as_tensor(x, dtype=torch.float64)
    wf = lambda n, **kw: torch.hann_window(n, dtype=torch.float64, **kw)  # noqa: E731
    mel = T.MelSpectrogram(sample_rate=FS, n_fft=win, hop_length=hop, n_mels=n_mels,
                           power=2.0, window_fn=wf).to(torch.float64)
    # driver='gelsd': the documented choice for a rank-deficient mel matrix; the
    # default 'gels' refuses this one (empty low mel bands at n_fft=1024).
    inv = T.InverseMelScale(n_stft=win // 2 + 1, n_mels=n_mels, sample_rate=FS,
                            driver="gelsd").to(torch.float64)
    gl = T.GriffinLim(n_fft=win, hop_length=hop, n_iter=n_iter, power=2.0, length=LS,
                      momentum=0.99, rand_init=True, window_fn=wf)
    Mm = mel(xt)
    torch.manual_seed(SEED)

    def run():
        with contextlib.redirect_stderr(io.StringIO()):
            return gl(inv(Mm).clamp_min(0)).numpy().astype(float)
    return (*_timed(run), {"n_mags": int(Mm.numel()), "dtype": "float64"})


def librosa_gla_cqt(x, n_iter, bpo=24, hop=512, octaves=8):
    import librosa
    from _adapters import FMIN_CQT
    nb = int(round(octaves * bpo))
    C = np.abs(librosa.cqt(x, sr=FS, fmin=FMIN_CQT, n_bins=nb, bins_per_octave=bpo,
                           hop_length=hop))
    return (*_timed(lambda: librosa.griffinlim_cqt(
        C, n_iter=n_iter, sr=FS, hop_length=hop, fmin=FMIN_CQT, bins_per_octave=bpo,
        length=LS, random_state=SEED)), {"n_mags": C.size})


def cf_pghi_on_gauss(x, win=1024, hop=256):
    """cool-frames PGHI fed exactly tifresi's input: the full-length Gauss DGT
    magnitude (ltfatpy), tfr = hop * M / L as tifresi uses.  The integrated
    phase is in the filterbank (time-invariant) convention and is converted
    to the DGT's frequency-invariant one before tifresi's own ``idgt`` --
    so the two rows differ only in the phase integrator."""
    from cool_frames.phase import filterbankconstphase
    from tifresi.stft import GaussTF
    tf = GaussTF(hop_size=hop, stft_channels=win)
    mag = np.abs(tf.dgt(x))
    s = [mag[m] for m in range(mag.shape[0])]
    fc = np.arange(mag.shape[0]) * FS / win
    tfr = hop * win / x.size

    def run():
        cp = filterbankconstphase(s, np.full(len(s), hop), fc,
                                  sqtfr=np.full(len(s), np.sqrt(tfr)), fs=FS)[0]
        P = np.stack([np.angle(c) for c in cp])
        n = np.arange(P.shape[1])
        m = np.arange(P.shape[0])[:, None]
        return tf.idgt(mag * np.exp(1j * (P - 2 * np.pi * m * n * hop / win)))
    return (*_timed(run), {"n_mags": mag.size, "window": "Gauss (full length)"})
