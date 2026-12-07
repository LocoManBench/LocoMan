#!/usr/bin/env bash
# Install the simulator and both policy servers. Visualization uses the simulator.
set -Eeuo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$directory")"
case "${1:-}" in
    -h|--help) echo 'Usage: bash eval/setup_env.sh [--sim-only]'; exit 0 ;;
    ''|--sim-only) (( $# <= 1 )) || exit 2 ;;
    *) echo 'Usage: bash eval/setup_env.sh [--sim-only]' >&2; exit 2 ;;
esac
source "$root/scripts/setup_common.sh"
setup_host libegl1 libgl1
if [[ "${MUJOCO_GL:-auto}" == osmesa || ! -e /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 ]]; then
    ensure_packages libosmesa6
fi

install_env() {
    local env_dir="$1" version="$2" requirements="$3"
    if [[ ! -x "$env_dir/bin/python" ]]; then
        "$UV_BIN" --system-certs venv --python "$version" "$env_dir"
    fi
    "$env_dir/bin/python" -c 'import sys; assert f"{sys.version_info.major}.{sys.version_info.minor}" == sys.argv[1], sys.executable' "$version"
    if [[ ! -L "$env_dir" ]]; then
        "$UV_BIN" --system-certs --no-config pip install --python "$env_dir/bin/python" \
            --index-strategy unsafe-best-match -r "$requirements"
    fi
}

sim="${EVAL_ENV_DIR:-$directory/.venv}"
install_env "$sim" 3.11 "$directory/requirements.txt"
export SYNC_EVAL_PYTHON="$sim/bin/python"
bash "$directory/sync_eval_mujoco/launch.sh"
if [[ "${1:-}" == --sim-only ]]; then exit 0; fi

wbwam="${WBWAM_EVAL_ENV_DIR:-$directory/.venv-wbwam}"
gr00t="${GROOT_EVAL_ENV_DIR:-$directory/.venv-gr00t}"
install_env "$wbwam" 3.10 "$directory/sync_eval_mujoco_wbwam/requirements-server.txt"
install_env "$gr00t" 3.12 "$directory/sync_eval_mujoco_gr00t/requirements-server.txt"
export NO_ALBUMENTATIONS_UPDATE=1
for model in wbwam gr00t; do
    package="$directory/sync_eval_mujoco_$model"
    PYTHONPATH="$package/vendor:$root" "${!model}/bin/python" - "$model" <<'PY'
import sys
import torch
if sys.argv[1] == 'gr00t':
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from flash_attn import flash_attn_func
else:
    from wbwam.models.wan22.wan_video_dit import flash_attention
    from websockets.asyncio.server import serve
if not torch.cuda.is_available():
    raise SystemExit("Policy inference requires a visible NVIDIA GPU and a compatible driver")
print(sys.argv[1], torch.__version__, "visible GPUs", torch.cuda.device_count())
PY
done
echo 'Evaluation and visualization environments ready.'
