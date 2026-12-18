#!/usr/bin/env bash
# Linux / macOS: set up a virtual environment, run the tests, then reproduce the study.
#   ./run_all.sh            full run, 30 to 60 minutes, writes to results_rerun/ (the shipped results/ stay untouched)
#   ./run_all.sh --quick    smoke test, a few minutes, writes to results_quick/
#   JOBS=4 ./run_all.sh     more parallel workers (default 2)
set -euo pipefail
cd "$(dirname "$0")"
JOBS="${JOBS:-2}"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
if [ "${1:-}" = "--quick" ]; then
  .venv/bin/python scripts/run_all.py --quick --results results_quick --jobs "$JOBS"
else
  .venv/bin/python scripts/run_all.py --results results_rerun --jobs "$JOBS"
fi
