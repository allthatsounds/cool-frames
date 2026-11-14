"""Write results/STATUS.md: which task ran, when, against which cool-frames commit."""

from __future__ import annotations

import json

from _common import ROOT, RESULTS

TASKS = ["t00_data", "t01_uniform_stft", "t02_constant_q", "t03_auditory", "t04_wavelet",
         "t05_frame_diagnostics", "t06_phase_uniform", "t06b_pghi_ties", "t07_phase_auditory",
         "t08_reassignment", "t09_differentiable", "t10_scaling", "t11_verdict",
         "t12_findings", "t13_numbers"]


def main() -> None:
    pin = (ROOT / "env" / "COOL_FRAMES_COMMIT").read_text().strip()
    lines = ["# Status of this run", "",
             f"Pinned cool-frames commit: `{pin}`", "",
             "| task | status | measured (UTC) | cool-frames imported | tree sha256 | fills |",
             "|---|---|---|---|---|---|"]
    for t in TASKS:
        p = RESULTS / f"{t}.json"
        if not p.exists():
            lines.append(f"| {t} | **not run** | | | | |")
            continue
        d = json.loads(p.read_text())
        c = d["env"]["cool_frames_commit"]
        flag = "" if c == pin else " **(differs from pin)**"
        tree = d["env"].get("cool_frames_tree", {}).get("py_tree_sha256", "")[:12]
        lines.append(f"| {t} | {d['status']} | {d['env']['utc']} | `{c[:10]}`{flag} | `{tree}` | {d['fills']} |")
    stamps = []
    for t in TASKS:
        p = RESULTS / f"{t}.json"
        if p.exists():
            stamps.append(json.loads(p.read_text())["env"]["utc"])
    if len(stamps) > 1:
        from datetime import datetime
        a, b = (datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ") for v in (min(stamps), max(stamps)))
        lines += ["", f"Run: first task {min(stamps)}, last task {max(stamps)} "
                  f"({(b - a).total_seconds() / 60:.0f} minutes between them)."]
    env = json.loads((RESULTS / "t01_uniform_stft.json").read_text())["env"] \
        if (RESULTS / "t01_uniform_stft.json").exists() else None
    if env:
        lines += ["", "## Machine and versions (from t01)", "",
                  f"* CPU: {env['cpu']} ({env['cpu_count']} cores; every task pinned to 1 thread)",
                  f"* Python {env['python']}, NumPy {env['numpy']}, platform {env['platform']}",
                  f"* CUDA available: {env.get('cuda')}", ""]
        lines += [f"* {k} {v}" for k, v in sorted(env["versions"].items())]
    (RESULTS / "STATUS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
