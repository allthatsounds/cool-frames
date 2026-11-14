#!/usr/bin/env bash
# W52 comparative benchmark -- regenerate every number, table and figure.
#
#   bash reproduce.sh all          every task, then verdict, findings, figures
#   bash reproduce.sh quick        skips the three slow tasks (t06, t07, t10)
#   bash reproduce.sh t03_auditory one task (name of a script in src/, no .py)
#   bash reproduce.sh figures      figures and verdict from existing results
#
# Tasks run one after another, never in parallel, because they time things.
# Logs go to logs/<task>.log.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONUNBUFFERED=1

ALL="t00_data t01_uniform_stft t02_constant_q t03_auditory t04_wavelet t05_frame_diagnostics t06_phase_uniform t06b_pghi_ties t07_phase_auditory t08_reassignment t09_differentiable t10_scaling"
QUICK="t00_data t01_uniform_stft t02_constant_q t03_auditory t04_wavelet t05_frame_diagnostics t06b_pghi_ties t08_reassignment t09_differentiable"

run() {
  echo "== $1  ($(date -u +%H:%M:%S) UTC)"
  set +e
  python3 "src/$1.py" > "logs/$1.log" 2>&1
  rc=$?
  set -e
  grep -v -i "warning" "logs/$1.log" | tail -n 80 || true
  if [ "$rc" != "0" ]; then echo "!! $1 failed (exit $rc); see logs/$1.log"; exit 1; fi
}

post() {
  run t11_verdict
  run t12_findings
  run t13_numbers
  python3 figures/make_figures.py 2>&1 | tee logs/figures.log
  python3 src/status.py
}

case "${1:-all}" in
  all)     for t in $ALL; do run "$t"; done; post ;;
  quick)   for t in $QUICK; do run "$t"; done; post ;;
  figures) post ;;
  t*)      run "$1" ;;
  *)       echo "unknown target: $1"; exit 2 ;;
esac
