#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec "${T1_RETARGET_PY:-$PWD/.venv/retarget/bin/python}" -B scripts/data.py "$@"
