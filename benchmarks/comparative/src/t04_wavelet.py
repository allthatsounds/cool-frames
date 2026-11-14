"""Task 4: continuous-wavelet-type analysis with an inverse.

Question answered: *I want a wavelet (constant-Q, highly redundant) analysis
and I need to get back to the waveform.*

* cool-frames ``waveletfilters`` -- Cauchy wavelets, 12 bins per octave
  (default), painless construction (default), canonical dual.
* ssqueezepy ``cwt`` / ``icwt`` -- generalized Morse wavelet (default),
  one-integral inverse (default), with the wavelet built in float64; at
  12 voices per octave (matched) and at 32 (its default).
* PyWavelets ``cwt`` -- complex Morlet, 12 scales per octave from 20 Hz;
  no inverse.

The designs are different wavelets, so this is a comparison of what each
library offers for the task, not of one transform implemented three times.
"""

from __future__ import annotations

from _common import FS, LS, emit, emit_tex, quiet, set_torch_threads
from _adapters import CFWavelet, PywtCWT, SsqCWT
from _roundtrip import run_adapter, tex_table
from _signals import all_signals


def main() -> None:
    quiet()
    set_torch_threads()
    signals = all_signals()
    print(f"Task 4 -- wavelets, fs={FS}, L={LS}")
    rows = [run_adapter(ad, signals) for ad in
            (CFWavelet(12), SsqCWT(12), SsqCWT(32), PywtCWT(bins=12))]
    emit_tex("tab_t04_wavelet", tex_table(rows))
    emit("t04_wavelet", {"fs": FS, "L": LS, "n_signals": len(signals), "rows": rows},
         fills="tab:t04 (wavelets)")


if __name__ == "__main__":
    main()
