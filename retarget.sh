#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export T1_PROTO="${T1_PROTO:-$PWD/.deps/ProtoMotions}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL="${MUJOCO_GL:-egl}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$PWD/.cache/jax}"
PY="${T1_RETARGET_PY:-$PWD/.venv/retarget/bin/python}"
if [[ ! -x "$PY" ]]; then PY=python3; fi
exec "$PY" -B -m retarget.pipeline "$@"
