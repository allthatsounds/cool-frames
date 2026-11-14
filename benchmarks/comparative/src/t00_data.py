"""Task 0: the corpus -- verify the shipped excerpts, or rebuild them.

``data/corpus.npz`` ships with the bundle, so by default this task only
checks every excerpt against the SHA-256 recorded in
``data/corpus_manifest.json`` (no network needed) and records the result.
``python3 src/t00_data.py --rebuild`` re-downloads the nine recordings from
https://librosa.org/data/audio/ (via ``librosa.ex``), re-excerpts,
re-normalises and re-hashes them; the source files' own SHA-256 are in the
manifest too, so a changed upstream file is visible.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from _common import emit, quiet
from _signals import CORPUS_FILE, MANIFEST_FILE, build_corpus, synthetic


def verify() -> dict:
    man = json.loads(MANIFEST_FILE.read_text())
    with np.load(CORPUS_FILE) as z:
        ok = {}
        for e in man["excerpts"]:
            h = hashlib.sha256(z[e["key"]].astype(np.float64).tobytes()).hexdigest()
            ok[e["key"]] = h == e["excerpt_sha256_float64"]
    return ok


def main() -> None:
    quiet()
    rebuild = "--rebuild" in sys.argv or not CORPUS_FILE.exists()
    if rebuild:
        build_corpus()
    ok = verify()
    man = json.loads(MANIFEST_FILE.read_text())
    for e in man["excerpts"]:
        print(f"{e['key']:10s} {e['category']:16s} start {e['excerpt_start_s']:6.2f} s "
              f"of {e['source_duration_s']:6.1f} s  source sha256 {e['source_sha256'][:12]}  "
              f"excerpt hash {'OK' if ok[e['key']] else 'MISMATCH'}")
    if not all(ok.values()):
        raise SystemExit("corpus excerpts do not match the manifest")
    syn = synthetic()
    emit("t00_data", {"corpus": man, "synthetic": sorted(syn), "rebuilt": rebuild,
                      "excerpt_hashes_verified": ok,
                      "n_real": len(ok), "n_synthetic": len(syn)},
         fills="Data section; Table tab:corpus")


if __name__ == "__main__":
    main()
