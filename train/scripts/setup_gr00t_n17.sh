#!/usr/bin/env bash
# Install the frozen GR00T runtime into a local Python 3.12 environment.
set -Eeuo pipefail
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repo="$training_dir/repo/Isaac-GR00T"
env_dir="${GROOT_ENV_DIR:-$training_dir/.venv-gr00t}"
env_dir="$(realpath -ms "$env_dir")"
uv_bin="${UV_BIN:-uv}"
python_bin="$env_dir/bin/python"
work_dir="$(mktemp -d)"
trap 'rm -rf -- "$work_dir"' EXIT
cd "$repo"
pypi="${GROOT_PYPI_INDEX_URL:-https://pypi.org/simple}"
install=("$uv_bin" --system-certs --no-config pip install --python "$python_bin" --index-url "$pypi")
if [[ -L "$env_dir" && -x "$python_bin" ]]; then
    echo "Using existing training environment at $(readlink -f "$env_dir")"
else
    export DS_BUILD_OPS=0
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$training_dir/../results/training/.cache/uv}"
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
    [[ -x "$python_bin" ]] || "$uv_bin" venv --python 3.12 "$env_dir"
    export UV_PROJECT_ENVIRONMENT="$env_dir"
    case "${GROOT_INSTALL_PROFILE:-training}" in
        training)
            "$uv_bin" export --frozen --extra dev --no-emit-project --no-emit-index-url \
                --output-file "$work_dir/frozen.txt" >/dev/null
            "$python_bin" "$training_dir/scripts/prepare_gr00t_n17_training_requirements.py" \
                --exported "$work_dir/frozen.txt" --lockfile "$repo/uv.lock" \
                --output "$work_dir/training.txt"
            "${install[@]}" --no-deps --require-hashes -r "$work_dir/training.txt"
            "${install[@]}" --no-deps -e "$repo"
            ;;
        official)
            "$uv_bin" --system-certs sync --frozen --python 3.12 --extra dev
            ;;
        *) echo 'GROOT_INSTALL_PROFILE must be training or official.' >&2; exit 2 ;;
    esac
fi
tracking_args=()
if [[ -L "$env_dir" ]]; then
    # The linked environment belongs to another project. Keep the SDK local to this checkout.
    tracking_args=(--target "$training_dir/.swanlab-gr00t")
fi
constraints="$work_dir/tracking-constraints.txt"
"$uv_bin" pip freeze --python "$python_bin" --exclude-editable --exclude swanlab > "$constraints"
"${install[@]}" "${tracking_args[@]}" --constraint "$constraints" swanlab==0.9.2

# The official processor opens this model by its Hub ID relative to the working directory.
mkdir -p "$repo/nvidia"
alias_path="$repo/nvidia/Cosmos-Reason2-2B"
if [[ ! -L "$alias_path" && ! -e "$alias_path" ]]; then
    ln -s ../../../../models/gr00t/Cosmos-Reason2-2B "$alias_path"
fi
PYTHONPATH="$repo" "$python_bin" -c 'import torch, deepspeed, gr00t, transformers; from torchcodec.decoders import VideoDecoder; print("GR00T", gr00t.__file__, "PyTorch", torch.__version__, "Transformers", transformers.__version__)'
