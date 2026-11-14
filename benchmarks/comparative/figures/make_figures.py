"""Figures for W52, drawn from the result JSONs only (no recomputation).

    python figures/make_figures.py

Colour follows the entity, and the paper's question is one library against
the field: cool-frames is the single coloured series (reference palette,
categorical slot 1); every comparand is drawn in one recessive grey and told
apart by marker shape plus a direct label, so identity never rests on colour
and no chart needs more than one hue.  Exact and approximate inverses are
separated by fill (filled = exact to <1e-12, hollow = approximate).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "fig"
FIG.mkdir(parents=True, exist_ok=True)

CF = "#2a78d6"          # reference palette, categorical slot 1 (light mode)
GREY = "#52514e"        # text-secondary: every comparand
GRID = "#e4e3df"
INK = "#0b0b0b"
MUTED = "#8a8984"

MARKER = {"cool-frames": "o", "scipy": "s", "SciPy": "s", "librosa": "^", "torch": "v",
          "PyTorch": "v", "torchaudio": "<", "nnAudio": ">", "nsgt": "D", "hybra": "P",
          "tifresi": "X", "ltfatpy": "h", "ssqueezepy": "p", "pywt": "*",
          "PyWavelets": "*"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "grid.linestyle": "-", "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text())["result"] if p.exists() else None


def short(label: str) -> str:
    return (label.replace(" (", "\n(").replace("cool-frames\n", "cool-frames ")
            .replace(", README path", ""))


def style(lib, exact=True):
    col = CF if lib == "cool-frames" else GREY
    return dict(marker=MARKER.get(lib, "o"), s=34 if lib == "cool-frames" else 26,
                facecolor=col if exact else "white", edgecolor=col if exact else col,
                linewidths=1.0 if exact else 1.2, zorder=3 if lib == "cool-frames" else 2)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"[fig ] results/fig/{name}.pdf")


# --------------------------------------------------------------------------
# Fig. 1: accuracy against cost, per transform family
# --------------------------------------------------------------------------


def _logfmt(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator
    lo, hi = ax.get_xlim()
    few = np.log10(hi / lo) < 1.5
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5) if few else (2, 3, 4, 5, 6, 7, 8, 9)))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if few else ""))


def fig_accuracy_cost():
    panels = []
    t1, t2, t3, t4 = (load(n) for n in ("t01_uniform_stft", "t02_constant_q",
                                         "t03_auditory", "t04_wavelet"))
    if t1:
        panels.append(("(a) Uniform STFT, Hann 1024 / hop 256", t1["rows"]))
    if t2:
        panels.append(("(b) Constant-Q, 24 bins per octave", t2["rows"]["bpo24"]))
    if t3:
        panels.append(("(c) ERB filterbank, 38 channels", t3["rows"]["erb"]))
    if t4:
        panels.append(("(d) Wavelet, 12 bins per octave", t4["rows"]))
    if not panels:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9), sharey=True)
    axes = axes.ravel()
    for ax, (title, rows) in zip(axes, panels):
        handles, oracle = {}, []
        for r in rows:
            # sensitivity rows (nsgt with pyFFTW, own process) are reported in
            # the tables and the text, not plotted: they are not scored.
            if (r.get("inverse") == "none" or "err_median" not in r or "README" in r["label"]
                    or r.get("sensitivity")):
                continue
            t = (r["analysis"]["median_s"] + r["synthesis"]["median_s"]) * 1e3
            e = max(r["err_median"], 1e-17)
            exact = r["err_median"] < 1e-12
            h = ax.scatter([t], [e], **style(r["lib"], exact=exact))
            name = r["label"].replace("cool-frames ", "cool-frames ")
            if "err_oracle_gain_median" in r:
                eo = r["err_oracle_gain_median"]
                ax.scatter([t], [eo], marker=MARKER["hybra"], s=20, facecolor="white",
                           edgecolor=GREY, linewidths=0.8, zorder=2)
                ax.plot([t] * 2, [eo, e], color=GREY, lw=0.6, ls=":", zorder=1)
                oracle.append((t, eo))
            if r["lib"] == "cool-frames":
                ax.annotate(r["label"].split("(")[1].rstrip(")").split(",")[0], (t, e),
                            xytext=(5, 4), textcoords="offset points", fontsize=6.5, color=INK)
            handles.setdefault(name, h)
        if oracle:
            t, eo = min(oracle, key=lambda z: z[1])
            ax.annotate("hybra, oracle gain\n(small hollow crosses)", (t, eo), xytext=(-6, -2),
                        textcoords="offset points", fontsize=5.5, color=GREY,
                        ha="right", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(3e-17, 60)
        ax.axhspan(3e-17, 1e-12, color="#f0efec", zorder=0, lw=0)
        ax.text(0.99, 0.035, "machine precision", transform=ax.transAxes, fontsize=5.5,
                color=MUTED, ha="right")
        ax.set_title(title, loc="left", color=INK)
        _logfmt(ax)
        ax.legend(handles.values(), handles.keys(), loc="upper left", fontsize=5.3,
                  handletextpad=0.3, labelspacing=0.25, borderaxespad=0.3, ncol=1)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes[0].set_ylabel("round-trip error")
    axes[2].set_ylabel("round-trip error")
    fig.supxlabel("analysis + synthesis per call, ms (2.97 s at 22.05 kHz, one thread)",
                  fontsize=7.5, color=INK)
    fig.text(0.5, -0.035, "Filled: exact inverse (< 1e-12); hollow: approximate. Median over 15 signals.",
             ha="center", fontsize=6.5, color=MUTED)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig_accuracy_cost")


# --------------------------------------------------------------------------
# Fig. 2: scaling with signal length
# --------------------------------------------------------------------------


def _end_labels(ax, items, min_gap_pt=7.5):
    """Place end-of-line labels without overlaps: items (x, y, text, color)."""
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    trans = ax.transData
    pts = sorted(((trans.transform((x, y))[1], x, y, t, c) for x, y, t, c in items), key=lambda z: z[0])
    ys = [p[0] for p in pts]
    gap = min_gap_pt * fig.dpi / 72.0
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    top = ax.transAxes.transform((0, 1))[1] - gap / 2
    if ys[-1] > top:                      # keep the stack inside the axes
        ys[-1] = top
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    for (y0, x, y, t, c), yd in zip(pts, ys):
        ydata = trans.inverted().transform((trans.transform((x, y))[0], yd))[1]
        ax.annotate(t, xy=(x, y), xytext=(x * 1.25, ydata), textcoords="data", fontsize=5.6,
                    va="center", color=c,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=GRID) if abs(yd - y0) > 2 else None)


def fig_scaling():
    d = load("t10_scaling")
    if not d:
        return
    fams = [("stft", "(a) Uniform STFT"), ("cqt12", "(b) Constant-Q, 12/oct"), ("erb", "(c) ERB filterbank")]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.3), sharex=True)
    labels = {(i, j): [] for i in range(2) for j in range(3)}
    for j, (fam, title) in enumerate(fams):
        for rec in d["families"].get(fam, []):
            pts = [p for p in rec["points"] if "analysis" in p]
            if not pts:
                continue
            sec = np.array([p["seconds"] for p in pts])
            call = np.array([p["analysis"]["median_s"] + p.get("synthesis", {}).get("median_s", 0)
                             for p in pts])
            setup = np.array([max(p.get("setup_s", np.nan), 1e-5) for p in pts])
            lib = rec["lib"]
            col = CF if lib == "cool-frames" else GREY
            lw = 1.5 if lib == "cool-frames" else 0.9
            name = rec["label"].split(" (")[0]
            if not any("synthesis" in p for p in pts):
                name += " (analysis only)"
            elif rec["lib"] == "librosa" and fam == "cqt12":
                name += " (approx.)"
            elif rec["lib"] == "hybra":
                name += " (approx.)"
            for i, y in enumerate((call, setup)):
                ax = axes[i, j]
                ax.plot(sec, y * 1e3, color=col, lw=lw, marker=MARKER.get(lib, "o"),
                        ms=3.5 if lib == "cool-frames" else 3, mfc=col, mec=col,
                        zorder=3 if lib == "cool-frames" else 2)
                labels[(i, j)].append((sec[-1], y[-1] * 1e3, name,
                                       INK if lib == "cool-frames" else GREY))
        axes[0, j].set_title(title, loc="left", color=INK)
        for i in range(2):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.6, 900)
            from matplotlib.ticker import FuncFormatter, LogLocator
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v <= 100 else ""))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axes[1, j].set_xlabel("signal length (s)")
    axes[0, 0].set_ylabel("analysis + synthesis (ms)")
    axes[1, 0].set_ylabel("set-up (ms)")
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    for (i, j), items in labels.items():
        _end_labels(axes[i, j], items)
    save(fig, "fig_scaling")


# --------------------------------------------------------------------------
# Fig. 3: phase retrieval, quality against time
# --------------------------------------------------------------------------


def _numbered_panel(ax, kax, pts, xlabel, title):
    """Scatter with numbered markers and a key beside the panel (no label
    collisions however the points cluster).  pts: (x, y, q25, q75, lib, label)."""
    pts = sorted(pts, key=lambda p: p[1])          # best (most negative dB) first
    for i, (xv, yv, q25, q75, lib, lab) in enumerate(pts, 1):
        st = style(lib, exact=True)
        ax.plot([xv, xv], [q25, q75], color=st["edgecolor"], lw=0.6, alpha=0.35, zorder=1)
        ax.scatter([xv], [yv], **st)
    ax.set_xscale("log")
    ax.invert_yaxis()
    # Number each marker where the number collides with no other marker or
    # number: the first free spot of up-right, up-left, down-right, down-left.
    ax.figure.canvas.draw()
    to_pt = ax.transData.transform
    scale = ax.figure.dpi / 72.0
    marks = [np.asarray(to_pt((p[0], p[1]))) / scale for p in pts]
    placed = []
    for i, ((xv, yv, q25, q75, lib, lab), m) in enumerate(zip(pts, marks), 1):
        best = None
        for dx, dy in ((4.5, 2.5), (-9.5, 2.5), (4.5, -8.0), (-9.5, -8.0), (4.5, 8.0)):
            c = m + np.array([dx + 2.5, dy + 2.5])            # centre of the number
            clear = (all(np.hypot(*(c - q)) > 6.5 for j, q in enumerate(marks) if j != i - 1)
                     and all(np.hypot(*(c - q)) > 7.0 for q in placed))
            if clear:
                best = (dx, dy, c)
                break
        if best is None:
            best = (4.5, 2.5, m + np.array([7.0, 5.0]))
        placed.append(best[2])
        ax.annotate(str(i), (xv, yv), xytext=best[:2], textcoords="offset points",
                    fontsize=5.8, color=INK if lib == "cool-frames" else GREY,
                    fontweight="bold" if lib == "cool-frames" else "normal")
    _logfmt(ax)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=INK)
    kax.axis("off")
    for i, (xv, yv, q25, q75, lib, lab) in enumerate(pts, 1):
        kax.text(0.04, 1.0 - (i - 1) * (1.0 / max(len(pts), 13)), f"{i:>2}  {lab}",
                 transform=kax.transAxes, fontsize=6.0, va="top",
                 color=INK if lib == "cool-frames" else GREY,
                 fontweight="bold" if lib == "cool-frames" else "normal")


def fig_phase():
    t6, t7 = load("t06_phase_uniform"), load("t07_phase_auditory")
    if not (t6 or t7):
        return
    fig = plt.figure(figsize=(7.16, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.05, hspace=0.42)
    ax_a, key_a = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_b, key_b = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    def short(lib, m):
        m = (m.replace(", 32 it.", " (32 it.)").replace(", 100 it.", " (100 it.)")
             .replace("griffinlim", "GLA").replace("GriffinLim", "GLA").replace("Griffin_Lim", "GLA")
             .replace(" (Gauss window)", ", Gauss window")
             .replace("PGHI on tifresi's Gauss input", "PGHI, tifresi's Gauss input"))
        return f"{'cool-frames' if lib == 'cool-frames' else lib}: {m}"
    if t6:
        pts = [(r["time_s_median"] * 1e3, r["mrsc_db_median"], r["mrsc_db_q25"], r["mrsc_db_q75"],
                r["library"], short(r["library"], r["method"]))
               for r in t6["rows"] if "mrsc_db_median" in r]
        _numbered_panel(ax_a, key_a, pts, "time per 2.97 s excerpt (ms)",
                        "(a) From an STFT magnitude")
        ax_a.set_ylabel("MR-SC (dB, median)")
    if t7:
        groups = {}
        for r in t7["rows"]:
            if "mrsc_db_median" not in r:
                continue
            key = (r["library"], r["method"].split(":")[0])
            if key not in groups or r["mrsc_db_median"] < groups[key]["mrsc_db_median"]:
                groups[key] = r
        pts = []
        for (lib, rep), r in groups.items():
            rep = rep.replace(" (default)", "*").replace(" ch.", " ch")
            meth = (r["method"].split(": ", 1)[1].replace(", 32 it.", " 32").replace(", 100 it.", " 100")
                    .replace("InverseMelScale+GL", "InvMel+GLA").replace("mel_to_audio", "mel_to_audio")
                    .replace("griffinlim_cqt", "GLA-CQT"))
            pts.append((r["mags_per_sample"], r["mrsc_db_median"], r["mrsc_db_q25"], r["mrsc_db_q75"],
                        lib, f"{'cool-frames' if lib == 'cool-frames' else lib}: {rep} [{meth}]"))
        _numbered_panel(ax_b, key_b, pts, "magnitudes per input sample",
                        "(b) From auditory / constant-Q magnitudes")
        ax_b.set_ylabel("MR-SC (dB, median)")
    fig.text(0.5, 0.01, "Up is better. Faint bars: inter-quartile range. Panel (b): best method per "
             "representation; * = the library's default; bold/blue = cool-frames.",
             ha="center", fontsize=6.2, color=MUTED)
    save(fig, "fig_phase")


if __name__ == "__main__":
    fig_accuracy_cost()
    fig_scaling()
    fig_phase()
