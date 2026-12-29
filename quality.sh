#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
PY="${T1_RETARGET_PY:-$PWD/.venv/retarget/bin/python}"
if [[ ! -x "$PY" ]]; then PY=python3; fi
exec "$PY" -B -m scripts.quality "$@"
