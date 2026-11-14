"""The test signals: a fixed real-audio corpus and deterministic synthetics.

Real audio
----------
Nine recordings distributed with librosa (``librosa.ex``), chosen to span
speech, solo instrument, orchestra, drums, piano and two bioacoustic sources.
Each is decoded at 22,050 Hz mono, and the excerpt used is the 2**16-sample
window (2.97 s), starting on a 0.25 s grid, with the highest variance -- a
rule, not a hand-picked offset, so it regenerates identically.  ``robin`` is shorter
than one excerpt and is zero-padded at the end.  The excerpt's mean (DC
offset) is subtracted and the result scaled to unit RMS.  ``t00_data.py`` writes the decoded excerpts, their offsets and the
SHA-256 of every source file to ``data/``; ``DATA_SPEC.md`` documents
provenance and licences.

Synthetic
---------
Deterministic (seeded) signals with known structure, used where a ground
truth is needed (instantaneous frequency) or where a stress case is wanted
(white noise is the worst case for magnitude-only reconstruction).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from _common import DATA, FS, LS, SEED

CORPUS = (
    # key          category       librosa description (index.json)
    ("libri1",    "speech",      "LibriSpeech 5703-47212-0000"),
    ("libri2",    "speech",      "LibriSpeech 3436-172162-0000"),
    ("libri3",    "speech",      "LibriSpeech 198-209-0000"),
    ("trumpet",   "solo instrument", "Mihai Sorohan - Trumpet loop"),
    ("brahms",    "orchestra",   "Brahms - Hungarian Dance #5"),
    ("choice",    "drums+bass",  "Admiral Bob - Choice (drum+bass)"),
    ("pistachio", "piano",       "The Piano Lady - Pistachio Ice Cream Ragtime"),
    ("humpback",  "bioacoustic", "Glacier Bay humpback whale song (NPS)"),
    ("robin",     "bioacoustic", "InspectorJ - Bird Whistling, Robin"),
)

CORPUS_FILE = DATA / "corpus.npz"
MANIFEST_FILE = DATA / "corpus_manifest.json"


# --------------------------------------------------------------------------
# real audio
# --------------------------------------------------------------------------


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _best_excerpt(y: np.ndarray, n: int, step: int) -> int:
    """Start of the length-n window (on a ``step`` grid) with the largest
    *variance*, i.e. energy after removing that window's mean -- so a DC
    offset in the file cannot decide which excerpt is taken."""
    if y.size <= n:
        return 0
    y = y.astype(float)
    starts = np.arange(0, y.size - n + 1, step)
    c1 = np.concatenate([[0.0], np.cumsum(y)])
    c2 = np.concatenate([[0.0], np.cumsum(y ** 2)])
    s1 = c1[starts + n] - c1[starts]
    s2 = c2[starts + n] - c2[starts]
    return int(starts[int(np.argmax(s2 - s1 ** 2 / n))])


def build_corpus() -> dict:
    """Decode, excerpt and store the corpus.  Needs network once (librosa.ex)."""
    import librosa
    import soundfile as sf

    arrays, manifest = {}, []
    for key, cat, desc in CORPUS:
        path = librosa.ex(key)
        y, sr = librosa.load(path, sr=FS, mono=True)
        start = _best_excerpt(y, LS, int(0.25 * FS))
        seg = y[start: start + LS].astype(np.float64)
        if seg.size < LS:
            seg = np.concatenate([seg, np.zeros(LS - seg.size)])
        # Remove the recording's DC offset: the humpback file carries one
        # worth 99.4 % of the excerpt's energy, which would otherwise swamp
        # every error measure with a component no audio transform is for.
        dc = float(np.mean(seg))
        seg = seg - dc
        rms = float(np.sqrt(np.mean(seg ** 2)))
        arrays[key] = seg / rms
        info = sf.info(path)
        manifest.append({
            "key": key, "category": cat, "description": desc,
            "source_file": path.split("/")[-1],
            "source_url": "https://librosa.org/data/audio/" + path.split("/")[-1],
            "source_sha256": _sha256(path),
            "source_samplerate": info.samplerate,
            "source_duration_s": info.duration,
            "excerpt_start_sample": start,
            "excerpt_start_s": start / FS,
            "excerpt_length": LS,
            "zero_padded": bool(y.size - start < LS),
            "dc_removed": dc,
            "rms_before_normalisation": rms,
            "excerpt_sha256_float64": hashlib.sha256(arrays[key].tobytes()).hexdigest(),
        })
    np.savez_compressed(CORPUS_FILE, **arrays)
    MANIFEST_FILE.write_text(json.dumps({"fs": FS, "length": LS,
                                         "librosa": librosa.__version__,
                                         "excerpts": manifest}, indent=1) + "\n")
    return arrays


def corpus() -> dict[str, np.ndarray]:
    if not CORPUS_FILE.exists():
        return build_corpus()
    with np.load(CORPUS_FILE) as z:
        return {k: z[k].astype(np.float64) for k, _, _ in CORPUS if k in z}


# --------------------------------------------------------------------------
# synthetic signals
# --------------------------------------------------------------------------


def _t(n=LS, fs=FS):
    return np.arange(n) / fs


def white_noise(n=LS, seed=SEED):
    return np.random.default_rng(seed).standard_normal(n)


def pink_noise(n=LS, seed=SEED + 1, fs=FS, f_low=20.0):
    """1/f noise, band-limited to the audio band (nothing below 20 Hz: an
    unfiltered 1/f spectrum puts ~40 % of its energy below 20 Hz, where no
    audio transform is meant to work)."""
    X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    w = np.zeros_like(f)
    band = f >= f_low
    w[band] = 1.0 / np.sqrt(f[band])
    x = np.fft.irfft(X * w, n)
    return x / np.std(x)


def linear_chirp(n=LS, fs=FS, f0=100.0, f1=8000.0):
    t = _t(n, fs)
    T = n / fs
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / T * t ** 2)
    return np.sin(phase), f0 + (f1 - f0) / T * t


def fm_mix(n=LS, fs=FS):
    """Three components with known instantaneous frequency (IF).

    A sinusoidal FM tone (1200 +- 300 Hz at 2 Hz), an exponential chirp
    (150 -> 600 Hz) and a stationary 4 kHz tone.  Returns the signal and the
    list of per-sample IF tracks.
    """
    t = _t(n, fs)
    T = n / fs
    fm_if = 1200.0 + 300.0 * np.sin(2 * np.pi * 2.0 * t)
    fm_ph = 2 * np.pi * np.cumsum(fm_if) / fs
    k = np.log(600.0 / 150.0) / T
    ch_if = 150.0 * np.exp(k * t)
    ch_ph = 2 * np.pi * 150.0 * (np.exp(k * t) - 1.0) / k
    tone_if = np.full_like(t, 4000.0)
    x = np.sin(fm_ph) + np.sin(ch_ph) + 0.5 * np.sin(2 * np.pi * 4000.0 * t)
    return x, [fm_if, ch_if, tone_if], [1.0, 1.0, 0.5]


def click_train(n=LS, fs=FS, rate=8.0):
    x = np.zeros(n)
    x[(np.arange(0, n / fs, 1.0 / rate) * fs).astype(int)] = 1.0
    return x


def vibrato_tone(n=LS, fs=FS, f0=220.0, depth=0.03, rate=5.5, harmonics=12):
    t = _t(n, fs)
    inst = f0 * (1.0 + depth * np.sin(2 * np.pi * rate * t))
    ph = 2 * np.pi * np.cumsum(inst) / fs
    x = sum(np.sin(h * ph) / h for h in range(1, harmonics + 1)
            if h * f0 * (1 + depth) < fs / 2)
    return x


def synthetic() -> dict[str, np.ndarray]:
    out = {
        "white": white_noise(),
        "pink": pink_noise(),
        "chirp": linear_chirp()[0],
        "fm-mix": fm_mix()[0],
        "clicks": click_train(),
        "vibrato": vibrato_tone(),
    }
    return {k: v / np.sqrt(np.mean(v ** 2)) for k, v in out.items()}


def all_signals() -> dict[str, np.ndarray]:
    d = dict(corpus())
    d.update(synthetic())
    return d
