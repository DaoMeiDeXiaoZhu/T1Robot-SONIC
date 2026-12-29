#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
target="${1:-all}"
case "$target" in all|train|retarget|cpu) ;; *) echo "usage: ./install.sh [all|train|retarget|cpu]"; exit 2;; esac
for tool in git g++ python3.11; do command -v "$tool" >/dev/null || { echo "Missing $tool"; exit 1; }; done
git lfs version
rev() { python3.11 -c "import json;print(json.load(open('configs/t1/launch.json'))['$1'])"; }
fetch_tree() {
  local dir="$1" repo="$2" sha="$3" include="$4"
  shift 4
  if [[ ! -e "$dir" ]]; then
    mkdir -p "$(dirname "$dir")"
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
  fi
  if [[ ! -d "$dir/.git" ]] || [[ "$(git -C "$dir" remote get-url origin)" != "https://github.com/$repo.git" ]]; then
    echo "Unexpected local directory $dir, refusing to overwrite"; exit 2
  fi
  if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dir" lfs install --local
    git -C "$dir" sparse-checkout init --cone
    git -C "$dir" sparse-checkout set "$@"
    git -C "$dir" fetch --depth 1 --filter=blob:none origin "$sha"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$dir" checkout --detach "$sha"
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$sha" || { echo "Wrong commit in $dir"; exit 2; }
  git -C "$dir" lfs pull --include="$include" --exclude=""
}
if [[ "$target" != train ]]; then
  fetch_tree .deps/ProtoMotions NVlabs/ProtoMotions "$(rev proto)" 'data/soma/**,protomotions/data/assets/mjcf/soma23_humanoid.xml' data/scripts data/soma protomotions/components protomotions/utils protomotions/simulator/base_simulator protomotions/data/assets/mjcf
  python3.11 -m venv .venv/retarget
  py="$PWD/.venv/retarget/bin/python"
  "$py" -m pip install -U pip
  "$py" -m pip install -r requirements-retarget.txt
  if [[ "$target" != cpu ]]; then "$py" -m pip install 'jax[cuda12]==0.6.2'; fi
  "$py" -m pip install --no-deps "git+https://github.com/chungmin99/pyroki.git@$(rev pyroki)"
  "$py" -m pip check
  T1_PROTO="$PWD/.deps/ProtoMotions" MUJOCO_GL=egl "$py" -B -c 'from retarget import keypoints,solver,optimize; print("Retarget imports OK")'
fi
if [[ "$target" == train || "$target" == all ]]; then
  fetch_tree engine NVlabs/GR00T-WholeBodyControl "$(rev upstream)" 'gear_sonic/**' gear_sonic
  python3.11 -m venv .venv/train
  py="$PWD/.venv/train/bin/python"
  "$py" -m pip install -U pip
  "$py" -m pip install -r requirements.txt
  "$py" -m pip install --no-deps -e engine/gear_sonic
  "$py" -m pip check
  PYTHONPATH="$PWD/engine:$PWD" "$py" -B -c 'import torch, isaaclab, gear_sonic, trl; print(torch.__version__, torch.cuda.device_count(), gear_sonic.__file__)'
fi
