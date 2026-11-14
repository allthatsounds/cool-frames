"""Task 1: the invertible uniform STFT (Gabor frame).

Question answered: *for a plain STFT that must be inverted, which library
should I use?*  Hann window of 1024 samples (46 ms), hop 256, 1024 frequency
bins, 22.05 kHz -- the most common analysis setting in audio code.

Every library reconstructs this frame exactly (it is painless); the table
therefore ranks on cost, and records the cost of each library's setup.

A second configuration asks what can be *expressed*: a window longer than
the FFT size (1024-sample Hann, 512 channels, hop 128), i.e. a Gabor frame
that is not painless.  Libraries whose STFT requires ``n_fft >= win_length``
cannot build it at all; that is recorded as a capability result, with the
exception each library raises.
"""

from __future__ import annotations

from _common import FS, LS, emit, emit_tex, quiet, relerr, set_torch_threads
from _adapters import (CFGabor, LtfatpySTFT, stft_family)
from _roundtrip import run_adapter, tex_table
from _signals import all_signals


def long_window_probe(signals) -> list[dict]:
    """win=1024 > M=512, hop=128: who can build and invert it?"""
    import numpy as np
    x = signals["white"]
    out = []

    def attempt(label, fn):
        try:
            err = fn()
            out.append({"label": label, "expressible": True, "err": err})
            print(f"  long window: {label:28s} err {err:.2e}")
        except Exception as exc:
            out.append({"label": label, "expressible": False,
                        "exception": f"{type(exc).__name__}: {str(exc)[:160]}"})
            print(f"  long window: {label:28s} NOT EXPRESSIBLE: {type(exc).__name__}: {str(exc)[:90]}")

    def cf():
        ad = CFGabor(win=1024, hop=128, M=512)
        ad.setup(LS, FS)
        return relerr(x, ad.synthesis(ad.analysis(x)))

    def lt():
        from ltfatpy import dgtreal, idgtreal
        from ltfatpy.gabor.gabdual import gabdual
        from scipy.signal import get_window
        g = np.fft.fftshift(get_window("hann", 1024, fftbins=True))
        gd = gabdual(g, 128, 512, LS)
        return relerr(x, idgtreal(dgtreal(x, g, 128, 512)[0], gd, 128, 512, LS)[0])

    def sp():
        from scipy.signal import ShortTimeFFT, get_window
        S = ShortTimeFFT(get_window("hann", 1024), hop=128, fs=FS, mfft=512)
        return relerr(x, S.istft(S.stft(x), k1=LS))

    def lr():
        import librosa
        D = librosa.stft(x, n_fft=512, win_length=1024, hop_length=128)
        return relerr(x, librosa.istft(D, n_fft=512, win_length=1024,
                                       hop_length=128, length=LS))

    def tc():
        import torch
        w = torch.hann_window(1024, dtype=torch.float64)
        xt = torch.as_tensor(x)
        C = torch.stft(xt, 512, 128, win_length=1024, window=w, return_complex=True)
        return relerr(x, torch.istft(C, 512, 128, win_length=1024, window=w,
                                     length=LS).numpy())

    def nn():
        import nnAudio.features as nf
        import torch
        m = nf.STFT(n_fft=512, win_length=1024, hop_length=128, iSTFT=True,
                    output_format="Complex", verbose=False)
        c = m(torch.as_tensor(x, dtype=torch.float32)[None])
        return relerr(x, m.inverse(c, length=LS).squeeze().numpy())

    def sq():
        import ssqueezepy as s
        Sx = s.stft(x, window="hann", n_fft=512, win_len=1024, hop_len=128,
                    dtype="float64")
        return relerr(x, s.istft(Sx, window="hann", n_fft=512, win_len=1024,
                                 hop_len=128, N=LS))

    for label, fn in (("cool-frames (gabor)", cf), ("ltfatpy", lt), ("SciPy", sp),
                      ("librosa", lr), ("PyTorch", tc), ("nnAudio", nn),
                      ("ssqueezepy", sq)):
        attempt(label, fn)
    return out


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    print(f"Task 1 -- uniform STFT, Hann 1024 / hop 256, fs={FS}, L={LS}")
    rows = [run_adapter(ad, signals) for ad in stft_family(1024, 256)]
    probe = long_window_probe(signals)
    emit_tex("tab_t01_stft", tex_table(rows))
    emit("t01_uniform_stft",
         {"fs": FS, "L": LS, "window": "hann", "win": 1024, "hop": 256,
          "n_signals": len(signals), "rows": rows, "long_window": probe},
         fills="tab:t01 (uniform STFT); the long-window capability sentence")


if __name__ == "__main__":
    main()
