#!/usr/bin/env bash
# Install the benchmark and the isolated Isaac Sim 6 rendering worker.
set -Eeuo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$directory")"
cd "$root"
usage='Usage: bash eval/setup_isaacsim.sh [--renderer-only | --sim-only | --smoke-test [OUTPUT_DIR]]'
smoke_output=
case "${1:-}" in
    -h|--help) echo "$usage"; exit 0 ;;
    --smoke-test)
        (( $# <= 2 )) || { echo "$usage" >&2; exit 2; }
        smoke_output="${2:-results/isaacsim-smoke-$(date +%Y%m%d-%H%M%S)}"
        set -- --sim-only ;;
    ''|--renderer-only|--sim-only) (( $# <= 1 )) || exit 2 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
source "$root/scripts/setup_common.sh"
setup_host patch libvulkan1 libglu1-mesa libxkbcommon-x11-0 libxrandr2 libxinerama1 libxcursor1 libxi6 libxt6
if [[ "${1:-}" != --renderer-only ]]; then
    bash "$directory/setup_env.sh" "$@"
    if [[ $# == 0 ]] && grep -ql '^version https://git-lfs.github.com/spec/' "$directory"/sync_eval_mujoco_wbwam/text_embeddings/*.pt; then
        git lfs pull --include="eval/sync_eval_mujoco_wbwam/text_embeddings/*.pt"
    fi
fi

runtime="${LOCOMAN_ISAAC_RUNTIME:-$root/.tools/isaacsim}"
mkdir -p "$runtime"
runtime="$(cd "$runtime" && pwd)"
python="$runtime/venv/bin/python"
if [[ ! -x "$python" ]]; then
    "$UV_BIN" --system-certs venv --python 3.12 "$runtime/venv"
fi
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.executable'
"$UV_BIN" --system-certs --no-config pip install --python "$python" --index-strategy unsafe-best-match \
    -r "$directory/isaacsim/requirements.txt"
"$UV_BIN" pip check --python "$python"

# Patch a private copy of Lab 2.3.2. Its stock MJCF converter targets Sim 5.
revision=b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8
digest=e71bff69bfc39d6e6545c57b1853e3f69c99113ffa39f55a9dd289d08e3ff822
patch_file="$directory/isaacsim/isaaclab.patch"
lab="$runtime/IsaacLab"
if [[ ! -d "$lab" ]]; then
    staging="$(mktemp -d "$runtime/lab.XXXXXXXX")"
    trap 'rm -rf -- "$staging"' EXIT
    curl -fsSL --retry 3 "https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/$revision" -o "$staging/lab.tar.gz"
    echo "$digest  $staging/lab.tar.gz" | sha256sum -c -
    mkdir "$staging/src"
    tar -xzf "$staging/lab.tar.gz" -C "$staging/src" --strip-components=1 \
        "IsaacLab-$revision/"{apps,source/isaaclab,source/isaaclab_assets,source/isaaclab_contrib,VERSION,LICENSE}
    patch --batch -d "$staging/src" -p1 < "$patch_file"
    mv "$staging/src" "$lab"
fi
PYTHONPATH="$lab/source/isaaclab" "$python" - <<'PY'
import importlib.util
import os
import torch
for module in ("isaaclab", "isaacsim"):
    if not importlib.util.find_spec(module):
        raise SystemExit(f"Missing {module} in renderer environment")
if os.environ.get("OMNI_KIT_ACCEPT_EULA") == "YES":
    from isaaclab.app import AppLauncher
else:
    print("Review the NVIDIA Omniverse EULA before launching Isaac Sim. See README.md.")
if not torch.cuda.is_available():
    raise SystemExit("Isaac Sim evaluation needs a visible NVIDIA RTX GPU")
print("Isaac Sim rendering environment ready. PyTorch", torch.__version__)
PY

if [[ -n "$smoke_output" ]]; then
    bash "$directory/sync_eval_mujoco_wbwam/run_gs.sh" --smoke-test \
        --task Upper-Body-Manipulation/task3 --scene scene_00 --timeout 0.4 \
        --record-chunks --output "$smoke_output"
    "${EVAL_ENV_DIR:-$directory/.venv}/bin/python" - "$smoke_output" <<'PY'
from pathlib import Path
import sys
import numpy as np

path = Path(sys.argv[1]) / "scene_00/chunks/000000_observation.npz"
with np.load(path) as obs:
    left, right = obs["video_head_camera_left"], obs["video_head_camera_right"]
    depth = obs["depth_head_camera_left"]
    if (left.shape != (1, 1, 376, 672, 3) or right.shape != left.shape
            or left.dtype != np.uint8 or right.dtype != np.uint8 or np.array_equal(left, right)
            or depth.shape != left.shape[:-1] or depth.dtype != np.float32
            or not np.isfinite(depth).all() or (depth < 0).any() or (depth > 100).any()):
        raise SystemExit(f"Unexpected stereo or depth output in {path}")
    # The drawer covers only about 5.5% of this fixed view. A mesh-only pass used
    # to satisfy a simple nonzero check while omitting the entire room.
    coverage = np.mean(depth > 0)
    if coverage < .5:
        raise SystemExit(f"Missing room depth in {path} ({coverage:.2%} valid pixels)")
    print(f"Verified stereo RGB and composite depth in {path} ({coverage:.2%} valid pixels)")
PY
fi
