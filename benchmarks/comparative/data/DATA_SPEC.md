# Data specification -- W52 comparative benchmark

Everything the benchmark measures is computed from two sources: nine short
excerpts of freely licensed recordings, and six deterministic synthetic
signals.  No other data is used.

## Recordings

All nine are distributed by librosa as its example audio
(`librosa.ex(<key>)`, fetched from `https://librosa.org/data/audio/<file>`,
librosa 0.11.0).  `src/t00_data.py` downloads them and records what it did in `data/corpus_manifest.json`: the SHA-256
of every source file, the excerpt offset, the DC offset removed, the RMS
before normalisation, and the SHA-256 of every float64 excerpt.

Processing, identical for every file:

1. decode and resample to **22,050 Hz mono** (`librosa.load(path, sr=22050, mono=True)`);
2. choose the **2^16-sample (2.97 s) window, starting on a 0.25 s grid, with
   the highest variance** (energy after removing that window's own mean, so
   a DC offset in the file cannot decide which excerpt is taken) -- a rule,
   so the excerpt regenerates identically; `robin` (2.7 s) is shorter than
   one window and is zero-padded at the end;
3. **subtract the excerpt's mean** (the humpback file carries a DC offset
   worth about 96 % of its excerpt's energy, which would otherwise dominate
   every error measure; for the other eight files the mean is below
   0.001 % of the energy);
4. **scale to unit RMS**.

The processed excerpts are shipped as `data/corpus.npz` (float64), so the
benchmark reproduces without network access; `t00_data.py` rebuilds and
re-hashes them from the sources.

| key | kind | source / attribution | licence | file | length | excerpt start | source SHA-256 |
|---|---|---|---|---|---|---|---|
| `libri1` | speech | Garth Comira (reader), LibriSpeech SLR12, https://www.openslr.org/12/ | CC BY 4.0 | `5703-47212-0000.ogg` | 14.8 s | 3.25 s | `a284612b46af0535…` |
| `libri2` | speech | Anders Lankford (reader), LibriSpeech SLR12, https://www.openslr.org/12/ | CC BY 4.0 | `3436-172162-0000.ogg` | 16.7 s | 3.50 s | `780e482b52f2c8a5…` |
| `libri3` | speech | Heather Barnett (reader), LibriSpeech SLR12, https://www.openslr.org/12/ | CC BY 4.0 | `198-209-0000.ogg` | 13.9 s | 5.00 s | `0473ba9613befa10…` |
| `trumpet` | solo instrument | Mihai Sorohan, "Jazz Trumpet Loops Pack in F 90 bpm", https://freesound.org/s/77711/ | CC BY 3.0 | `sorohanro_-_solo-trumpet-06.ogg` | 5.3 s | 0.00 s | `8374466fd3951d24…` |
| `brahms` | orchestra | J. Brahms, Hungarian Dance No. 5, US Army Strings, Musopen | Public Domain Mark 1.0 | `Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).ogg` | 45.8 s | 35.75 s | `919b48aa4cc66a03…` |
| `choice` | drums+bass | Admiral Bob, "Choice" (drum+bass stems, truncated by B. McFee), http://dig.ccmixter.org/files/admiralbob77/61638 | CC BY-NC (non-commercial) | `admiralbob77_-_Choice_-_Drum-bass.ogg` | 25.0 s | 11.25 s | `ac644f9645e7c151…` |
| `pistachio` | piano | The Piano Lady (Lena Orsa), "Pistachio Ice Cream Ragtime", https://freesound.org/people/lena_orsa/sounds/442789/ | CC BY-NC 3.0 (non-commercial) | `442789__lena-orsa__happy-music-pistachio-ice-cream-ragtime.ogg` | 70.8 s | 26.75 s | `9617c9be55c12817…` |
| `humpback` | bioacoustic | US National Park Service, Chris Gabriele, Glacier Bay, 2020-11-13 | Public domain (US government work) | `glacier-bay-humpback.ogg` | 64.8 s | 0.00 s | `64395c617b28b5e3…` |
| `robin` | bioacoustic | InspectorJ, "Bird Whistling, Robin, Single, 13", https://freesound.org/people/InspectorJ/sounds/456440/ | CC BY 3.0 | `456440__inspectorj__bird-whistling-robin-single-13.ogg` | 2.7 s | 0.00 s | `57c2b861d028e25d…` |

Licences: the excerpts are modified (excerpted, resampled, DC removed,
normalised) versions of the works above, redistributed here for
non-commercial research reproduction with attribution.  `choice` and
`pistachio` are under **non-commercial** licences: do not use this bundle's
`corpus.npz` commercially.

## Synthetic signals (`src/_signals.py`)

All at 22,050 Hz, 2^16 samples, unit RMS, seed 20260919 where random.

| key | definition | used for |
|---|---|---|
| `white` | standard normal noise | timing; worst case for magnitude-only reconstruction |
| `pink` | white noise shaped by 1/sqrt(f) in the DFT domain, zero below 20 Hz (an unfiltered 1/f spectrum puts about 40 % of its energy below 20 Hz, where no audio transform is meant to work) | round trip, phase retrieval |
| `chirp` | linear chirp 100 Hz -> 8 kHz over the excerpt | round trip, phase retrieval, IF ground truth (t08) |
| `fm-mix` | sinusoidal FM tone 1200 +- 300 Hz at 2 Hz + exponential chirp 150 -> 600 Hz + 0.5 x 4 kHz tone | IF ground truth (t08) |
| `clicks` | unit impulses at 8 per second | transients |
| `vibrato` | 12-harmonic tone, f0 = 220 Hz, 3 % vibrato at 5.5 Hz | harmonic, frequency-modulated content |

t08 also adds white noise (seed 20260919) at 10 dB and 0 dB SNR to `fm-mix`
and `chirp`.  t05 uses no signals (it analyses the identity matrix).  t09
uses its own seeded normal noise at 16 kHz (batch 8 x 1 s).  t10 uses seeded
white noise at every length.
