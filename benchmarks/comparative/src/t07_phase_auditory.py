"""Task 7: audio from an auditory-scale or constant-Q magnitude.

Question answered: *I hold an auditory (ERB / mel) or constant-Q magnitude --
e.g. the output of a model, or an edited representation -- and need a
waveform back.  Which library, and how good is the result?*

What each library offers for this task, each run as documented:

* cool-frames -- phase retrieval *directly on the non-uniform bank*: PGHI
  (magnitude path, designer-supplied time-frequency ratio), PGHI followed by
  32 fast-GLA iterations, and fast GLA alone (100 it.); on its default ERB
  (38 channels) and mel (33) banks, on 128-channel ERB and mel banks, and on
  a 24-bin/octave constant-Q bank;
* librosa -- ``feature.inverse.mel_to_audio`` (NNLS back to an STFT
  magnitude, then Griffin-Lim) on a 128-band mel spectrogram, and
  ``griffinlim_cqt`` on a 24/oct CQT; 32 (default) and 100 iterations;
* torchaudio -- ``InverseMelScale`` (``driver='gelsd'``: the default solver
  refuses this rank-deficient mel matrix) + ``GriffinLim``; 32 and 100 it.;
  in float64, like everything else here.

The representations do not carry the same information.  A 128-band mel
spectrogram at the usual hop of 256 keeps 0.5 magnitudes per sample;
cool-frames' default banks 2.0--2.7; its 128-channel banks 6.5--10.8.  The
mel and CQT comparands are therefore also run at smaller hops (mel: 64 and
16, i.e. 2 and 8 magnitudes per sample; CQT: 128, the smallest librosa
accepts for 8 octaves) and, for mel, with longer FFTs (2048, 4096), whose
finer low-frequency resolution leaves fewer mel bands empty -- so that
representation and algorithm can be told apart.  Every row prints its
magnitudes per sample.

Grading as in t06: MR-SC against the original signal, computed with
cool-frames Gabor transforms.
"""

from __future__ import annotations

from _common import (FS, LS, GaborReference, MultiResolutionSC, emit, emit_tex, quiet,
                     set_torch_threads)
from _phase import CFBank, librosa_gla_cqt, librosa_mel_to_audio, torchaudio_mel_to_audio
from _signals import all_signals
from t06_phase_uniform import run_all, tex


def methods():
    from cool_frames.filters import audfilters, cqtfilters
    from _adapters import FMIN_CQT
    banks = [
        ("ERB, 38 ch. (default)", CFBank(lambda: audfilters(FS, LS, scale="erb"), "erb")),
        ("mel, 33 ch. (default)", CFBank(lambda: audfilters(FS, LS, scale="mel"), "mel")),
        ("ERB, 128 ch.", CFBank(lambda: audfilters(FS, LS, scale="erb", M=128), "erb128")),
        ("mel, 128 ch.", CFBank(lambda: audfilters(FS, LS, scale="mel", M=128), "mel128")),
        ("CQT, 24/oct", CFBank(lambda: cqtfilters(FS, LS, fmin=FMIN_CQT, bins=24), "cqt24")),
    ]
    out = []
    for lab, cf in banks:
        def wrap(fn, cf=cf):
            def run(x):
                s = cf.mags(x)
                y, t, _ = fn(cf, s)
                return y, t, {"n_mags": cf.n_mags(s)}
            return run
        out += [
            ("cool-frames", f"{lab}: PGHI", wrap(lambda cf, s: cf.pghi(s))),
            ("cool-frames", f"{lab}: PGHI + FGLA, 32 it.", wrap(lambda cf, s: cf.pghi_fgla(s, 32))),
            ("cool-frames", f"{lab}: FGLA, 100 it.", wrap(lambda cf, s: cf.fgla(s, 100))),
        ]
    # (n_fft, hop): the usual 1024/256, then more frames (hop 64, 16), then
    # finer low-frequency resolution (n_fft 2048, 4096).  librosa's NNLS step
    # needs ~16 GiB at n_fft 4096 and is not run there.
    for win, hop in ((1024, 256), (1024, 64), (1024, 16), (2048, 256), (4096, 256)):
        tag = f"mel 128, n_fft {win}, hop {hop}" + (" (default)" if (win, hop) == (1024, 256) else "")
        if win <= 2048:
            for it in (32, 100):
                out.append(("librosa", f"{tag}: mel_to_audio, {it} it.",
                            lambda x, win=win, hop=hop, it=it: librosa_mel_to_audio(x, it, win=win, hop=hop)))
        for it in (32, 100):
            out.append(("torchaudio", f"{tag}: InverseMelScale+GL, {it} it.",
                        lambda x, win=win, hop=hop, it=it: torchaudio_mel_to_audio(x, it, win=win, hop=hop)))
    for hop in (512, 128):
        tag = f"CQT 24/oct, hop {hop}" + (" (default)" if hop == 512 else "")
        for it in (32, 100):
            out.append(("librosa", f"{tag}: griffinlim_cqt, {it} it.",
                        lambda x, hop=hop, it=it: librosa_gla_cqt(x, it, hop=hop)))
    return out


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    ref, mr = GaborReference(LS), MultiResolutionSC(LS)
    print(f"Task 7 -- audio from auditory / constant-Q magnitudes, fs={FS}, L={LS}")
    rows = run_all(methods(), signals, ref, mr)
    emit_tex("tab_t07_phase_auditory", tex(rows, own_label="SC (Hann 1024/256)"))
    emit("t07_phase_auditory", {"fs": FS, "L": LS,
                                "metric": "MR-SC over Hann 256/1024/4096 Gabor (cool-frames)",
                                "n_signals": len(signals), "rows": rows},
         fills="tab:t07 (audio from auditory magnitudes)")


if __name__ == "__main__":
    main()
