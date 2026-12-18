#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -m src.final_study.submit "$@"
fi
exec python3 -m src.final_study.submit "$@"
