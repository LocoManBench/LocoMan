#!/usr/bin/env bash
# Install the versions used by the SONIC trainer.
set -Eeuo pipefail
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package="$training_dir/repo/WB-WAM-Official/training"
env_dir="${WBWAM_ENV_DIR:-$training_dir/.venv-wbwam}"
uv_bin="${WBWAM_UV:-${UV_BIN:-uv}}"
if [[ ! -x "$env_dir/bin/python" ]]; then
    python_version=3.10
    if [[ -x /usr/bin/python3.10 ]]; then python_version=/usr/bin/python3.10; fi
    "$uv_bin" venv --python "${WBWAM_BOOTSTRAP_PYTHON:-$python_version}" "$env_dir"
fi

export DS_BUILD_OPS=0
export UV_CACHE_DIR="${UV_CACHE_DIR:-$training_dir/../results/training/.cache/uv}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
python_bin="$env_dir/bin/python"
install=("$uv_bin" --system-certs --no-config pip install --python "$python_bin")
# The lock includes all transitive dependencies and pins the CUDA 12.8 wheels.
"${install[@]}" --no-deps --index-url "${WBWAM_PYPI_INDEX_URL:-https://pypi.org/simple}" \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    -r "$package/requirements-sonic.lock"
"${install[@]}" --no-deps --editable "$package"
"$uv_bin" pip check --python "$python_bin"
"$python_bin" -c 'import torch, wbwam; from torchcodec.decoders import VideoDecoder; print("WB-WAM", wbwam.__file__, "PyTorch", torch.__version__)'
