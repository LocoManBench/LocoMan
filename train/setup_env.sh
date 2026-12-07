#!/usr/bin/env bash
# Install both SONIC training environments on the current server.
set -Eeuo pipefail
train_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$train_dir")"
if [[ $# != 0 ]]; then
    echo 'Usage: bash train/setup_env.sh'
    [[ $# == 1 && ( $1 == --help || $1 == -h ) ]]; exit
fi
source "$root/scripts/setup_common.sh"
setup_host build-essential pkg-config libavcodec-dev libavformat-dev libavutil-dev
setup_cuda_toolkit
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -x /usr/bin/python3.10 && ! -f /usr/include/python3.10/Python.h ]]; then
    ensure_packages python3.10-dev
fi
bash "$train_dir/scripts/setup_gr00t_n17.sh"
bash "$train_dir/scripts/setup_wbwam.sh"
for env_dir in "${GROOT_ENV_DIR:-$train_dir/.venv-gr00t}" "${WBWAM_ENV_DIR:-$train_dir/.venv-wbwam}"; do
    "$env_dir/bin/python" -c 'import torch; assert torch.cuda.is_available(), "This PyTorch environment cannot use the NVIDIA driver"; print("Visible training GPUs:", torch.cuda.device_count())'
done
echo 'Training environments ready. Start either launcher in train/.'
