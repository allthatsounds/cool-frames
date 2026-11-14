"""Shared machinery for the W52 comparative-benchmark scripts.

Every task script imports from here, writes one JSON record into
``results/`` and, where the task is a table, bare ``tabular`` fragments into
``results/tex/``.  The pattern (and parts of the code) follow
``W03_reproduce/src/_common.py`` so the two bundles read the same way.

Rules that make a number in the paper traceable to a run:

* One script per task, ``tNN_<task>.py``.
* Every record carries the environment it was measured in: the cool-frames
  commit actually imported, every comparand's version, the machine, and the
  thread settings.
* A script never prints a number it did not compute.  A library that is
  missing or fails is recorded as such in the JSON, with the exception text,
  and appears as "---" in the tables -- never silently dropped.
* All evaluation metrics are computed with cool-frames transforms (the
  author's standing rule for this code base), never with a comparand's
  transform, so no library is graded in its own coordinates.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# threads: pin every backend to one thread BEFORE numpy/torch are imported,
# so that no library wins by parallelising where another cannot.
# --------------------------------------------------------------------------
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMBA_NUM_THREADS", "PYFFTW_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gc
import importlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEX = RESULTS / "tex"
FIG = RESULTS / "fig"
DATA = ROOT / "data"
for _d in (RESULTS, TEX, FIG, DATA):
    _d.mkdir(parents=True, exist_ok=True)

FS = 22050            # every task runs at this rate unless it says otherwise
LS = 2 ** 16          # excerpt length: 2.97 s at 22.05 kHz
SEED = 20260919

COMPARANDS = ("scipy", "librosa", "torch", "torchaudio", "nnAudio", "nsgt",
              "hybra", "tifresi", "ltfatpy", "pywt", "ssqueezepy", "pyfftw",
              "numba", "soxr")



def torch_module_to(m, real_dtype):
    """Cast every floating buffer/parameter of a torch module to ``real_dtype``
    and every complex one to the matching complex dtype.

    ``nn.Module.to(torch.float64)`` would cast *complex* tensors to float64 too,
    silently discarding their imaginary part (PyTorch only warns); hybra keeps
    its ISAC kernels as complex buffers, so a plain ``.to`` destroys the
    filterbank.  This helper keeps complex tensors complex."""
    import torch
    cdt = {torch.float64: torch.complex128, torch.float32: torch.complex64}[real_dtype]
    for mod in m.modules():
        for k, b in list(mod._buffers.items()):
            if b is not None and (b.is_complex() or b.is_floating_point()):
                mod._buffers[k] = b.to(cdt if b.is_complex() else real_dtype)
        for k, p in list(mod._parameters.items()):
            if p is not None and (p.is_complex() or p.is_floating_point()):
                p.data = p.data.to(cdt if p.is_complex() else real_dtype)
    return m

def set_torch_threads() -> None:
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


def _cool_frames_commit() -> str:
    try:
        import cool_frames
        pkg = Path(cool_frames.__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    pin = ROOT / "env" / "COOL_FRAMES_COMMIT"
    return pin.read_text().strip() if pin.exists() else "unknown"


def _cool_frames_fingerprint() -> dict:
    """Where cool-frames was imported from, and a content hash of its sources.

    A ``git archive`` tarball carries no ``.git``, so the commit then comes
    from ``env/COOL_FRAMES_COMMIT``; the SHA-256 over every ``.py`` file of the
    imported package is what proves which tree actually ran.
    """
    import hashlib
    try:
        import cool_frames
        pkg = Path(cool_frames.__file__).resolve().parent
        h = hashlib.sha256()
        for f in sorted(pkg.rglob("*.py")):
            h.update(str(f.relative_to(pkg)).encode())
            h.update(f.read_bytes())
        has_git = (pkg.parent / ".git").exists()
        return {"path": str(pkg), "source": "git checkout" if has_git else "source tree without .git",
                "py_tree_sha256": h.hexdigest()}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


DIST = {"pywt": "PyWavelets", "pyfftw": "pyFFTW", "nnAudio": "nnAudio"}


def versions() -> dict:
    """Installed *distribution* versions (importlib.metadata).

    Module ``__version__`` attributes are not reliable here: nsgt 0.19 still
    reports 0.18 and PyWavelets 1.9.0 reports 1.8.0, and hybra and tifresi
    define none.  Where the attribute exists and differs, it is kept in
    ``module_attr`` so the discrepancy stays visible.
    """
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in COMPARANDS:
        rec = None
        try:
            rec = version(DIST.get(name, name))
        except PackageNotFoundError:
            rec = "not installed"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = importlib.import_module(name)
            attr = getattr(mod, "__version__", None)
            if attr is not None and str(attr) != rec:
                rec = f"{rec} (module_attr {attr})"
        except Exception as exc:  # recorded, not hidden
            rec = f"{rec}; import failed ({type(exc).__name__})"
        out[name] = rec
    return out


def env_report() -> dict:
    env = {
        "cool_frames_commit": _cool_frames_commit(),
        "cool_frames_tree": _cool_frames_fingerprint(),
        "numpy_fft_backend": getattr(np.fft, "__name__", str(np.fft)),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "threads": {k: os.environ.get(k) for k in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMBA_NUM_THREADS", "PYFFTW_NUM_THREADS")},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": versions(),
    }
    try:
        import torch
        env["torch_threads"] = torch.get_num_threads()
        env["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        env["cuda"] = False
    return env


# --------------------------------------------------------------------------
# emitting
# --------------------------------------------------------------------------


def _jsonable(obj):
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else str(v)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


def emit(name: str, payload: dict, *, fills: str = "",
         status: str = "measured") -> Path:
    record = {"task": name, "fills": fills, "status": status,
              "env": env_report(), "result": _jsonable(payload)}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"[emit] {path.relative_to(ROOT)}  ({status})")
    return path


def emit_tex(name: str, body: str) -> Path:
    path = TEX / f"{name}.tex"
    header = ("% Generated by W52_reproduce -- do not edit by hand.\n"
              f"% {name}: regenerate with `bash reproduce.sh` (see README).\n")
    path.write_text(header + body.rstrip() + "\n")
    print(f"[tex ] {path.relative_to(ROOT)}")
    return path


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------


def bench(fn, *, min_time: float = 0.4, min_rounds: int = 5,
          max_rounds: int = 25) -> dict:
    """Wall-clock timing of ``fn()``.

    One untimed warm-up call (JIT compilation, FFT planning and caches are
    paid there), then at least ``min_rounds`` timed calls and until
    ``min_time`` seconds have been spent, capped at ``max_rounds``.  Garbage
    collection is disabled while timing.  The median is the headline number;
    min and the inter-quartile range are kept for the error bars.
    """
    gc.collect()
    gc.disable()
    try:
        fn()
        ts: list[float] = []
        spent = 0.0
        while (len(ts) < min_rounds or spent < min_time) and len(ts) < max_rounds:
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            ts.append(dt)
            spent += dt
    finally:
        gc.enable()
    a = np.asarray(ts)
    return {"median_s": float(np.median(a)), "min_s": float(a.min()),
            "q25_s": float(np.percentile(a, 25)),
            "q75_s": float(np.percentile(a, 75)), "rounds": int(a.size)}


def once(fn) -> tuple[object, float]:
    """Time a single call (setup costs, where repeating is the wrong model)."""
    gc.collect()
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------
# numerics
# --------------------------------------------------------------------------


def relerr(x, xhat) -> float:
    x = np.asarray(x, dtype=float).ravel()
    xhat = np.asarray(xhat).ravel()
    if np.iscomplexobj(xhat):
        xhat = xhat.real
    n = min(x.size, xhat.size)
    if xhat.size < x.size:
        xhat = np.concatenate([xhat, np.zeros(x.size - xhat.size)])
    return float(np.linalg.norm(xhat[: x.size] - x) / np.linalg.norm(x))


def db(v: float) -> float:
    return float(20.0 * np.log10(max(float(v), 1e-300)))


class GaborReference:
    """Neutral magnitude reference for grading reconstructions.

    A Hann-window discrete Gabor transform from ``cool_frames.gabor`` at a
    fixed (window, hop).  Used to compute spectral convergence of *every*
    method's output, so that no comparand is graded in its own transform.
    """

    def __init__(self, L: int, win: int = 1024, hop: int = 256):
        from cool_frames.filters import firwin
        self.L, self.win, self.hop = L, win, hop
        # firwin returns the window in DFT ordering (peak at index 0)
        self.g = firwin("hann", win)

    def mag(self, x) -> np.ndarray:
        from cool_frames.gabor import dgtreal
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.L:
            x = np.concatenate([x, np.zeros(self.L - x.size)])
        return np.abs(dgtreal(x[: self.L], self.g, self.hop, self.win))


def spectral_convergence(ref_mag: np.ndarray, mag: np.ndarray) -> float:
    return float(np.linalg.norm(mag - ref_mag) / np.linalg.norm(ref_mag))


class MultiResolutionSC:
    """Spectral convergence averaged over three Gabor resolutions (in dB).

    Windows of 256, 1024 and 4096 samples (11.6, 46 and 186 ms at 22.05 kHz),
    hop = window/4, Hann, all computed with ``cool_frames.gabor.dgtreal``.
    One resolution favours the method whose own analysis used it; averaging
    three removes most of that bias.
    """

    def __init__(self, L: int, wins=(256, 1024, 4096)):
        self.refs = [GaborReference(L, w, w // 4) for w in wins]
        self.wins = tuple(wins)

    def __call__(self, x, xhat) -> dict:
        per = {}
        for r in self.refs:
            per[r.win] = db(spectral_convergence(r.mag(x), r.mag(xhat)))
        return {"mrsc_db": float(np.mean(list(per.values()))),
                "per_window_db": per}


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------


def fmt_err(v) -> str:
    """Relative errors as the paper prints them: 1.2e-15 -> $1.2\\times10^{-15}$."""
    if v is None or (isinstance(v, str)):
        return "---"
    v = float(v)
    if not np.isfinite(v):
        return r"$\infty$"
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    if -2 <= e <= 1:
        return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
    m = v / 10.0 ** e
    return rf"${m:.1f}\times10^{{{e}}}$"


def fmt_ms(sec) -> str:
    if sec is None or isinstance(sec, str):
        return "---"
    ms = float(sec) * 1e3
    if ms >= 10000:
        return f"{ms/1000:.0f}\\,s"
    if ms >= 1000:
        return f"{ms/1000:.1f}\\,s"
    if ms >= 100:
        return f"{ms:.0f}"
    if ms >= 10:
        return f"{ms:.0f}"
    if ms >= 1:
        return f"{ms:.1f}"
    return f"{ms:.2f}"


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("^", r"\^{}").replace("~", r"\textasciitilde{}"))


def quiet():
    warnings.simplefilter("ignore")
    import logging
    logging.disable(logging.WARNING)


def run_isolated(fn, seconds: float, max_rss_bytes: int):
    """Run ``fn()`` in a forked child under a time and a resident-memory limit.

    Returns ``fn()``'s (small, picklable) result.  Raises TimeoutError or
    MemoryError when a limit is hit, RuntimeError when the child dies without a
    result (for example killed by the kernel's out-of-memory killer), so that
    one method that needs more memory than the machine has is recorded as a
    result instead of taking the whole task down.  Resident memory is read
    from /proc every 0.1 s (Linux; elsewhere only the time limit applies).
    """
    import multiprocessing as mp
    import os
    import queue
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def target():
        try:
            q.put(("ok", fn()))
        except BaseException as exc:  # recorded by the parent
            q.put(("err", f"{type(exc).__name__}: {exc}"))

    p = ctx.Process(target=target)
    p.start()
    page = os.sysconf("SC_PAGE_SIZE")
    t0 = time.perf_counter()
    while p.is_alive():
        try:
            with open(f"/proc/{p.pid}/statm") as fh:
                rss = int(fh.read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            rss = 0
        if rss > max_rss_bytes:
            p.kill()
            p.join()
            raise MemoryError(f"needs more than {max_rss_bytes / 2 ** 30:.0f} GiB of resident memory")
        if time.perf_counter() - t0 > seconds:
            p.kill()
            p.join()
            raise TimeoutError(f"did not finish within {seconds:.0f} s")
        p.join(0.1)
    try:
        status, out = q.get(timeout=10)
    except queue.Empty:
        raise RuntimeError(f"child process died without a result (exit code {p.exitcode}; "
                           "-9 is the kernel's out-of-memory killer)") from None
    if status != "ok":
        raise RuntimeError(out)
    return out


def run_with_timeout(fn, seconds: float):
    """Run ``fn()`` in a forked child; return (result, elapsed) or raise TimeoutError.

    Used to record, rather than wait out, methods that do not finish a
    single excerpt in reasonable time.  The result is read from the queue
    *before* the child is joined: a child that has put more than a pipe's
    buffer (64 KiB) cannot exit until the parent reads it, so joining first
    -- as the version of this function used for the f5edebe run did --
    deadlocks and reports a timeout for any large result, a signal of
    2**16 samples included.
    """
    import multiprocessing as mp
    import queue
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def target():
        t0 = time.perf_counter()
        try:
            out = fn()
            q.put(("ok", out, time.perf_counter() - t0))
        except Exception as exc:  # pragma: no cover
            q.put(("err", f"{type(exc).__name__}: {exc}", time.perf_counter() - t0))

    p = ctx.Process(target=target)
    p.start()
    try:
        status, out, dt = q.get(timeout=seconds)
    except queue.Empty:
        p.terminate()
        p.join()
        raise TimeoutError(f"did not finish within {seconds:.0f} s") from None
    p.join()
    if status != "ok":
        raise RuntimeError(out)
    return out, dt
