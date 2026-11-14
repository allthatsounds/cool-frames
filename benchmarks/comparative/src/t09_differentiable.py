"""Task 9: differentiable front ends in PyTorch.

Question answered: *I need a time-frequency front end inside a training
graph -- ideally one I can also invert.  What does each library cost, is the
gradient right, and can I get back to the waveform?*

Setting: 16 kHz, 1 s per example, batch of 8, CPU, one thread.  (No GPU was
available on the benchmark machine; the JSON records ``cuda: false``.)

Front ends, each at a common configuration where one exists:

* cool-frames.torch -- ``audfilters`` (ERB, default) and ``cqtfilters``
  (12/oct from C1), analysis ``filterbank`` / synthesis ``ifilterbank`` with
  the canonical dual;
* PyTorch -- ``torch.stft`` / ``torch.istft`` (Hann 512, hop 128);
* torchaudio -- ``MelSpectrogram`` (512/128, 80 mels), no inverse;
* nnAudio -- ``STFT`` with its inverse (512/128), ``CQT1992v2`` and
  ``CQT2010v2`` (12/oct from C1, hop 128) and ``Gammatonegram`` (64 bands),
  the last three without inverse;
* hybra -- ``ISAC`` (ERB, 35 channels, matched to cool-frames' bank) with
  its decoder.

cool-frames' filters are built in the precision of the run (complex64 for
float32 input), so no call pays a cast.

Measured per front end: forward time; forward + backward time for the loss
mean(log(1 + |c|)) with the gradient taken with respect to the input;
round-trip error in float32 and in float64 where the library runs in
float64 (for hybra, its real part with the oracle gain from t03 is reported
too); ``torch.autograd.gradcheck`` of the analysis in float64 on a short
signal; and the peak increase of resident memory during one forward +
backward pass on a batch of 64, sampled every 0.5 ms from /proc in a fresh
subprocess (an estimate: allocator caching can hide or add a few MB).
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import warnings

import numpy as np

from _common import (ROOT, bench, emit, emit_tex, fmt_err, fmt_ms, quiet,
                     set_torch_threads, tex_escape, torch_module_to)

FS9, L9, B9 = 16000, 16000, 8
FMIN = 32.70319566257483
HYBRA_M = 35      # = channels of cool-frames' default ERB bank at 16 kHz (matched)


# --------------------------------------------------------------------------
# front ends: build(dtype, L) -> (fwd, inv or None, info)
# fwd/inv act on (B, L) real tensors
# --------------------------------------------------------------------------


def cf_bank(kind):
    def build(dtype, L):
        import torch
        from cool_frames.torch.filterbanks import filterbank, filterbankdual, ifilterbank
        from cool_frames.torch.filters import audfilters, cqtfilters
        cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "erb":
                g, a, fc, Lf, _ = audfilters(FS9, L, dtype=cdt)
            else:
                g, a, fc, Lf, _ = cqtfilters(FS9, L, fmin=FMIN, bins=12, dtype=cdt)
            gd = filterbankdual(g, a, Lf)
            gd = [{k: (v.to(cdt) if isinstance(v, torch.Tensor) and v.is_complex() else v)
                   for k, v in d.items()} for d in gd]

        def fwd(x):
            return filterbank(x.T, g, a)

        def inv(c):
            return ifilterbank(c, gd, a, Ls=x_len[0]).real.T

        x_len = [L]
        return fwd, inv, {"dtype_native": "float64/float32", "channels": len(g)}
    return build


def torch_stft(dtype, L):
    import torch
    w = torch.hann_window(512, dtype=dtype)

    def fwd(x):
        return torch.stft(x, 512, 128, window=w, return_complex=True)

    def inv(c):
        return torch.istft(c, 512, 128, window=w, length=L)
    return fwd, inv, {"channels": 257}


def torchaudio_mel(dtype, L):
    import torchaudio.transforms as T
    m = T.MelSpectrogram(sample_rate=FS9, n_fft=512, hop_length=128, n_mels=80).to(dtype)
    return m, None, {"channels": 80}


def nnaudio(kind):
    def build(dtype, L):
        import nnAudio.features as nf
        import torch
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            if kind == "stft":
                m = nf.STFT(n_fft=512, hop_length=128, iSTFT=True, output_format="Complex",
                            sr=FS9, verbose=False)
            elif kind == "cqt":
                m = nf.CQT1992v2(sr=FS9, hop_length=128, fmin=FMIN, n_bins=84,
                                 bins_per_octave=12, output_format="Complex", verbose=False)
            elif kind == "cqt2010":
                m = nf.CQT2010v2(sr=FS9, hop_length=128, fmin=FMIN, n_bins=84,
                                 bins_per_octave=12, output_format="Complex", verbose=False)
            else:
                m = nf.Gammatonegram(sr=FS9, n_fft=512, hop_length=128, n_bins=64,
                                     verbose=False)
        m = m.to(dtype)
        inv = None
        if kind == "stft":
            def inv(c):
                return m.inverse(c, onesided=True, length=L)
        return m, inv, {"channels": {"stft": 257, "cqt": 84, "cqt2010": 84, "gam": 64}[kind]}
    return build


def hybra_isac(dtype, L):
    import hybra
    import torch
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fb = hybra.ISAC(fs=FS9, L=L, num_channels=HYBRA_M, scale="erb")
    fb = torch_module_to(fb, dtype)
    Lh = int(fb.Ls)

    def fwd(x):
        if x.shape[-1] < Lh:
            x = torch.nn.functional.pad(x, (0, Lh - x.shape[-1]))
        return fb(x)

    def inv(c):
        return fb.decoder(c).real[..., :L]
    return fwd, inv, {"channels": HYBRA_M,
                      "note": "kernels are complex buffers, cast to complex64/complex128 with the input"}


FRONT_ENDS = [
    ("cool-frames", "audfilters (ERB) + canonical dual", cf_bank("erb")),
    ("cool-frames", "cqtfilters (12/oct) + canonical dual", cf_bank("cqt")),
    ("PyTorch", "stft / istft (512/128)", torch_stft),
    ("torchaudio", "MelSpectrogram (80 mels)", torchaudio_mel),
    ("nnAudio", "STFT + inverse (512/128)", nnaudio("stft")),
    ("nnAudio", "CQT1992v2 (12/oct)", nnaudio("cqt")),
    ("nnAudio", "CQT2010v2 (12/oct)", nnaudio("cqt2010")),
    ("nnAudio", "Gammatonegram (64)", nnaudio("gam")),
    ("hybra", "ISAC (ERB, 35) + decoder", hybra_isac),
]


def _parts(c):
    import torch
    if isinstance(c, (list, tuple)):
        return list(c)
    return [c]


def _loss(c):
    import torch
    tot = 0.0
    for ci in _parts(c):
        mag = ci.abs() if ci.is_complex() else ci.abs()
        tot = tot + torch.log1p(mag).mean()
    return tot


def _real_out(c):
    import torch
    outs = []
    for ci in _parts(c):
        outs.append(torch.view_as_real(ci).reshape(-1) if ci.is_complex() else ci.reshape(-1))
    return torch.cat(outs)


def measure(lib, name, build) -> dict:
    import torch
    row = {"library": lib, "front_end": name}
    rng = np.random.default_rng(20260919)
    x_np = rng.standard_normal((B9, L9))
    for dt, tag in ((torch.float32, "f32"), (torch.float64, "f64")):
        try:
            fwd, inv, info = build(dt, L9)
            row.update({k: v for k, v in info.items() if k not in row})
            x = torch.as_tensor(x_np, dtype=dt)
            c = fwd(x)
            if tag == "f64" and _parts(c)[0].dtype not in (torch.float64, torch.complex128):
                row["status_f64"] = (f"float64 input gives {_parts(c)[0].dtype} output: "
                                     "the library does not compute in float64")
                continue
            if inv is not None:
                y = inv(c)
                row[f"rt_err_{tag}"] = float(torch.linalg.norm(y - x) / torch.linalg.norm(x))
                if lib == "hybra":
                    yv, xv = y.detach().reshape(-1), x.reshape(-1)
                    gain = float(torch.dot(yv, xv) / torch.dot(yv, yv))
                    row[f"rt_err_{tag}_oracle_gain"] = float(
                        torch.linalg.norm(gain * yv - xv) / torch.linalg.norm(xv))
            out_dtype = _parts(c)[0].dtype
            row[f"out_dtype_{tag}"] = str(out_dtype).replace("torch.", "")
            if tag == "f32":
                row["fwd"] = bench(lambda: fwd(x), min_rounds=5, min_time=0.3)

                def fb():
                    xr = x.clone().requires_grad_(True)
                    _loss(fwd(xr)).backward()
                row["fwdbwd"] = bench(fb, min_rounds=5, min_time=0.3)
                if inv is not None:
                    row["inv"] = bench(lambda: inv(c), min_rounds=5, min_time=0.3)
        except Exception as exc:
            row[f"status_{tag}"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    # gradcheck in float64 on a short signal
    try:
        Lg = 16384      # nnAudio's CQT needs at least this much input
        fwd, inv, _ = build(torch.float64, Lg)
        xg = torch.tensor(rng.standard_normal((1, Lg)), dtype=torch.float64,
                          requires_grad=True)
        if _parts(fwd(xg.detach()))[0].dtype not in (torch.float64, torch.complex128):
            row["gradcheck"] = "not run: output is not float64"
        else:
            ok = torch.autograd.gradcheck(lambda z: _real_out(fwd(z)), (xg,), eps=1e-6,
                                          atol=1e-5, rtol=1e-4, fast_mode=True)
            row["gradcheck"] = "pass" if ok else "fail"
    except Exception as exc:
        row["gradcheck"] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    print(f"  {lib:12s} {name:38s} fwd {row.get('fwd', {}).get('median_s', float('nan'))*1e3:7.1f} ms "
          f"fwd+bwd {row.get('fwdbwd', {}).get('median_s', float('nan'))*1e3:7.1f} ms "
          f"rt32 {row.get('rt_err_f32', float('nan')):.1e} rt64 {row.get('rt_err_f64', float('nan')):.1e} "
          f"gradcheck {row.get('gradcheck')}")
    return row


# --------------------------------------------------------------------------
# peak memory in a fresh process
# --------------------------------------------------------------------------

_MEM_SNIPPET = r"""
import sys, json, os, threading, time, gc
sys.path.insert(0, {src!r})
import _common
_common.set_torch_threads()
import torch, numpy as np
from t09_differentiable import FRONT_ENDS, L9, _loss
PAGE = os.sysconf("SC_PAGE_SIZE")
def rss():
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * PAGE
lib, name, build = FRONT_ENDS[{i}]
fwd, inv, info = build(torch.float32, L9)
x = torch.as_tensor(np.random.default_rng(0).standard_normal(({B}, L9)), dtype=torch.float32)
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        peak[0] = max(peak[0], rss())
        time.sleep(0.0005)
th = threading.Thread(target=sampler); th.start()
xr = x.clone().requires_grad_(True)
_loss(fwd(xr)).backward()
stop[0] = True; th.join()
peak[0] = max(peak[0], rss())
print(json.dumps({{"batch": {B}, "peak_increase_mb": (peak[0] - base) / 2**20,
                  "baseline_mb": base / 2**20}}))
"""

MEM_BATCH = 64


def peak_memory(i: int) -> dict:
    code = _MEM_SNIPPET.format(src=str(ROOT / "src"), i=i, B=MEM_BATCH)
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=600)
        line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")][-1]
        return json.loads(line)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    quiet()
    set_torch_threads()
    print(f"Task 9 -- differentiable front ends, fs={FS9}, L={L9}, batch={B9}, CPU, 1 thread")
    rows = []
    for i, (lib, name, build) in enumerate(FRONT_ENDS):
        r = measure(lib, name, build)
        r["memory"] = peak_memory(i)
        print(f"      peak RSS increase during fwd+bwd: {r['memory'].get('peak_increase_mb', float('nan')):.1f} MB")
        rows.append(r)
    body = [r"\begin{tabular}{llrrrrlr}", r"\toprule",
            r"library & front end & fwd & fwd+bwd & round trip f32 & round trip f64 & gradcheck & mem. \\",
            r" & & ms & ms & & & & MB \\", r"\midrule"]
    for r in rows:
        def rt(tag):
            if f"rt_err_{tag}" not in r:
                return r"\emph{none}" if "inv" not in r and f"status_{tag}" not in r else "---"
            s = fmt_err(r[f"rt_err_{tag}"])
            if f"rt_err_{tag}_oracle_gain" in r:
                s += f" ({fmt_err(r[f'rt_err_{tag}_oracle_gain'])})"
            return s
        gc = r.get("gradcheck", "---")
        gc = gc if gc in ("pass", "fail") else ("n/a" if "not run" in gc else "error")
        mem = r["memory"].get("peak_increase_mb")
        body.append(f"{r['library']} & {tex_escape(r['front_end'])} & "
                    f"{fmt_ms(r.get('fwd', {}).get('median_s'))} & "
                    f"{fmt_ms(r.get('fwdbwd', {}).get('median_s'))} & {rt('f32')} & {rt('f64')} & "
                    f"{gc} & {'---' if mem is None else f'{mem:.0f}'} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    emit_tex("tab_t09_differentiable", "\n".join(body))
    emit("t09_differentiable", {"fs": FS9, "L": L9, "batch": B9, "rows": rows},
         fills="tab:t09 (differentiable front ends)")


if __name__ == "__main__":
    main()
