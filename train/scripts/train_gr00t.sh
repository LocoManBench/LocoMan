#!/usr/bin/env bash
# Start one torchrun process per visible local GPU.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_ROOT="${GR00T_WORK_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
REPO="$SCRIPT_DIR/repo/Isaac-GR00T"
EXAMPLE="$REPO/examples/UNITREE_G1_SONIC"
MODALITY_CONFIG="$EXAMPLE/g1_sonic_config.py"
EMBODIMENT_TAG=UNITREE_G1_SONIC
PYTHON_BIN="${PYTHON_BIN:-${GROOT_ENV_DIR:-$SCRIPT_DIR/.venv-gr00t}/bin/python}"
DATASET_PATH="${DATASET_PATH:?missing dataset path}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$TASK_ROOT/models/gr00t/GR00T-N1.7-3B}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
BATCH_PER_GPU="${BATCH_SIZE:?missing batch size}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
MAX_STEPS="${MAX_STEPS:-70000}"  # Total optimizer steps, including any resumed steps.
SAVE_STEPS="${SAVE_STEPS:-5000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
LOG_STEPS="${LOG_STEPS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
DDP_TIMEOUT_SECONDS="${DDP_TIMEOUT_SECONDS:-3600}"
SHARD_SIZE="${SHARD_SIZE:-1024}"
NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.1}"
USE_WANDB="${USE_WANDB:-0}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
SWANLAB_PROJECT_NAME="${SWANLAB_PROJECT:-${SWANLAB_PROJECT_NAME:-gr00t-n17-g1-sonic-frozen}}"
SWANLAB_RUN_NAME="${SWANLAB_RUN_NAME:-}"
SWANLAB_WORKSPACE="${SWANLAB_WORKSPACE:-}"
RESUME="${RESUME:-0}"
RESUME_FROM="${RESUME_FROM:-}"
if [[ "$RESUME" == 1 ]]; then RESUME_FROM=''; fi

source "$SCRIPT_DIR/scripts/distributed.sh"
MODE="${GROOT_TRAIN_MODE:-train}"
case "$MODE" in
    train|dry-run|check-runtime|check-data|prepare-data) ;;
    *) echo "Unknown GROOT_TRAIN_MODE: $MODE" >&2; exit 2 ;;
esac

die() { echo "GR00T DLC launcher: $*" >&2; exit 2; }
absolute_path() {
    case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$TASK_ROOT" "$1" ;; esac
}
while (($#)); do
    option="${1%%=*}"
    case "$option" in
        -h|--help)
            echo 'Usage: launcher_gr00t_n17_dlc.sh [--dataset-path PATH] [--output-dir PATH] [--batch-size N]'
            echo 'Default dataset: data/sonic_six_isaacsim_left. Paths are relative to the project. Batch size is per GPU.'
            exit 0 ;;
        --dataset-path|--output-dir|--batch-size)
            if [[ "$1" == *=* ]]; then value="${1#*=}"; shift
            else
                (($# >= 2)) && [[ "$2" != --* ]] || die "$option requires a value"
                value="$2"; shift 2
            fi
            [[ -n "$value" ]] || die "$option requires a value"
            case "$option" in
                --dataset-path) DATASET_PATH="$value" ;;
                --output-dir) OUTPUT_DIR="$value" ;;
                --batch-size) BATCH_PER_GPU="$value" ;;
            esac ;;
        *) die "Unknown argument: $1 (see --help)" ;;
    esac
done
# Select the output after applying --dataset-path so the two training runs stay separate.
if [[ -z "$OUTPUT_DIR" ]]; then
    dataset="${DATASET_PATH%/}"
    OUTPUT_DIR="results/training/gr00t_n17_g1_${dataset##*/}"
fi
export DATASET_PATH OUTPUT_DIR BATCH_SIZE="$BATCH_PER_GPU"
if [[ "$MODE" == train ]]; then slurm_launch "$SCRIPT_DIR/launcher_gr00t_n17_dlc.sh"; fi
training_topology 29517
[[ "$TASK_ROOT" == /* ]] || die 'GR00T_WORK_ROOT must be an absolute path'
[[ -z "${LOCAL_RANK:-}" ]] || die 'Run once per node, not inside another torchrun'
[[ "$RESUME" == 0 || "$RESUME" == 1 ]] || die 'RESUME must be 0 or 1'
[[ "$USE_WANDB" == 0 || "$USE_WANDB" == 1 ]] || die 'USE_WANDB must be 0 or 1'
[[ "$SWANLAB_MODE" == cloud || "$SWANLAB_MODE" == offline || "$SWANLAB_MODE" == disabled ]] || die 'Invalid SWANLAB_MODE'
for name in NNODES BATCH_PER_GPU GRAD_ACCUM MAX_STEPS SAVE_STEPS SAVE_TOTAL_LIMIT LOG_STEPS DDP_TIMEOUT_SECONDS SHARD_SIZE NUM_SHARDS_PER_EPOCH MASTER_PORT; do
    [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
done
for name in NODE_RANK DATALOADER_NUM_WORKERS; do
    [[ "${!name}" =~ ^(0|[1-9][0-9]*)$ ]] || die "$name must be a nonnegative integer"
done
[[ -z "$NUM_GPUS" || "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || die 'NUM_GPUS must be positive'
((NODE_RANK < NNODES)) || die 'NODE_RANK must be less than NNODES'
((MASTER_PORT <= 65535)) || die 'MASTER_PORT must be <= 65535'
if ((NNODES > 1)) && [[ "$MODE" != prepare-data ]]; then
    case "$MASTER_ADDR" in ''|localhost|127.*|0.0.0.0|::1) die 'Multi-node training needs MASTER_ADDR' ;; esac
fi
for name in LEARNING_RATE WARMUP_RATIO WEIGHT_DECAY EPISODE_SAMPLING_RATE; do
    [[ "${!name}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || die "$name must be a finite nonnegative number"
done
awk -v lr="$LEARNING_RATE" -v warmup="$WARMUP_RATIO" -v rate="$EPISODE_SAMPLING_RATE" \
    'BEGIN { exit !(lr > 0 && warmup >= 0 && warmup <= 1 && rate > 0 && rate <= 1) }' \
    || die 'Require learning-rate > 0, warmup-ratio in [0,1], episode-sampling-rate in (0,1]'

[[ "$DATASET_PATH" != :* && "$DATASET_PATH" != *: && "$DATASET_PATH" != *::* ]] || die 'Empty dataset path in mixture'
IFS=: read -r -a DATASETS <<< "$DATASET_PATH"
for i in "${!DATASETS[@]}"; do DATASETS[$i]="$(absolute_path "${DATASETS[$i]}")"; done
DATASET_PATH="$(IFS=:; printf '%s' "${DATASETS[*]}")"
BASE_MODEL_PATH="$(absolute_path "$BASE_MODEL_PATH")"
OUTPUT_DIR="$(absolute_path "$OUTPUT_DIR")"
if [[ -n "$RESUME_FROM" ]]; then
    RESUME_FROM="$(absolute_path "$RESUME_FROM")"
    BASE_MODEL_PATH="$RESUME_FROM"
fi
if [[ "$PYTHON_BIN" == */* ]]; then PYTHON_BIN="$(absolute_path "$PYTHON_BIN")"
else PYTHON_BIN="$(command -v "$PYTHON_BIN" || true)"; fi

export PYTHONPATH="$REPO:$EXAMPLE"
if [[ "$SWANLAB_MODE" != disabled && -L "${GROOT_ENV_DIR:-$SCRIPT_DIR/.venv-gr00t}" && -d "$SCRIPT_DIR/.swanlab-gr00t" ]]; then
    export PYTHONPATH="$PYTHONPATH:$SCRIPT_DIR/.swanlab-gr00t"
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
if [[ -x "${LOCOMAN_CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc" ]]; then
    export CUDA_HOME="${LOCOMAN_CUDA_HOME:-/usr/local/cuda-12.8}"
fi
export PATH="$(dirname -- "$PYTHON_BIN"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" HF_HUB_DISABLE_TELEMETRY=1
export GROOT_SKIP_HF_MODEL_WEIGHTS=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
# Per-node local compilation cache avoids cross-node locks on the shared dataset mount.
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/gr00t-n17-$UID/torch-extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/gr00t-n17-$UID/triton}"
# SwanLab 0.9 reads SWANLAB_PROJECT as JSON during import. Pass its name separately.
unset SWANLAB_PROJECT
export SWANLAB_MODE SWANLAB_PROJECT_NAME SWANLAB_RUN_NAME
if [[ -n "$SWANLAB_WORKSPACE" ]]; then export SWANLAB_WORKSPACE
else unset SWANLAB_WORKSPACE; fi

if [[ "$MODE" != dry-run ]]; then
    [[ -x "$PYTHON_BIN" ]] || die "Missing Python: $PYTHON_BIN; run bash train/setup_env.sh"
    [[ -f "$MODALITY_CONFIG" ]] || die "Missing G1 modality config: $MODALITY_CONFIG"
    cd "$REPO"
fi
if [[ "$MODE" == train ]]; then
    mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
fi
if [[ "$MODE" != dry-run && "$MODE" != prepare-data ]]; then
    VISIBLE_GPUS="$("$PYTHON_BIN" - "$REPO" "$BASE_MODEL_PATH" <<'PY'
import importlib.util
import json
from pathlib import Path
import sys

repo, base = map(Path, sys.argv[1:])
for model in (base, repo / "nvidia/Cosmos-Reason2-2B"):
    if not (model / "config.json").is_file():
        raise SystemExit(f"Missing local model {model}; mount both official models and the Cosmos alias")
    index = model / "model.safetensors.index.json"
    files = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    for filename in files:
        if not (model / filename).is_file():
            raise SystemExit(f"Missing weight shard: {model / filename}")
if json.loads((base / "config.json").read_text()).get("tune_top_llm_layers", 0) != 0:
    raise SystemExit("Use the official N1.7 base with tune_top_llm_layers=0 to freeze the entire LLM")

import gr00t
import torch
import torchvision
import transformers
import torchcodec

assert sys.version_info[:2] == (3, 12), "Use the prepared Python 3.12 environment"
assert Path(gr00t.__file__).resolve().is_relative_to(repo.resolve()), "Wrong GR00T import path"
assert torch.__version__.split("+")[0] == "2.9.0", "Use the pinned GR00T torch 2.9.0 environment"
assert transformers.__version__ == "4.57.3", "Use GR00T transformers 4.57.3, not the pi05 environment"
assert torch.cuda.is_available(), "CUDA is unavailable"
print(f"Runtime: Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}, transformers {transformers.__version__}", file=sys.stderr)
print(f"Source: {gr00t.__file__}", file=sys.stderr)
attention = "FlashAttention" if importlib.util.find_spec("flash_attn") else "official SDPA fallback"
print(f"Attention: {attention}", file=sys.stderr)
import os
if os.environ.get("SWANLAB_MODE") != "disabled":
    import swanlab
    from packaging.version import Version
    if Version(swanlab.__version__) < Version("0.9.0"):
        raise SystemExit(f"SwanLab {swanlab.__version__} cannot open this project; SDK >= 0.9.0 is required")
    print(f"SwanLab: {swanlab.__version__}, mode={os.environ['SWANLAB_MODE']}", file=sys.stderr)
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        assert torch.cuda.is_bf16_supported(), f"GPU {i} does not support BF16"
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GiB", file=sys.stderr)
print(torch.cuda.device_count())
PY
    )" || die 'Runtime/model preflight failed; see the error above'
    NUM_GPUS="${NUM_GPUS:-$VISIBLE_GPUS}"
    ((NUM_GPUS <= VISIBLE_GPUS)) || die "Requested $NUM_GPUS GPUs/node, but only $VISIBLE_GPUS are visible"
else
    if [[ -z "$NUM_GPUS" && -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != -1 ]]; then
        IFS=, read -r -a VISIBLE_GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
        NUM_GPUS="${#VISIBLE_GPU_IDS[@]}"
    fi
    if [[ -z "$NUM_GPUS" && -z "${CUDA_VISIBLE_DEVICES+x}" ]] && command -v nvidia-smi >/dev/null; then
        NUM_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
    fi
    NUM_GPUS="${NUM_GPUS:-1}"
fi

TOTAL_GPUS=$((NNODES * NUM_GPUS))
GLOBAL_BATCH_SIZE=$((TOTAL_GPUS * BATCH_PER_GPU))
EFFECTIVE_BATCH=$((GLOBAL_BATCH_SIZE * GRAD_ACCUM))
printf 'GR00T frozen: node=%s/%s GPUs/node=%s total_GPUs=%s batch/GPU=%s accumulation=%s effective_batch=%s\n' \
    "$NODE_RANK" "$NNODES" "$NUM_GPUS" "$TOTAL_GPUS" "$BATCH_PER_GPU" "$GRAD_ACCUM" "$EFFECTIVE_BATCH"
printf 'SwanLab: mode=%s project=%s run=%s (global rank 0)\n' \
    "$SWANLAB_MODE" "$SWANLAB_PROJECT_NAME" "${SWANLAB_RUN_NAME:-${OUTPUT_DIR##*/}}"
printf 'NCCL/Trainer collective timeout: %s seconds\n' "$DDP_TIMEOUT_SECONDS"
[[ "$MODE" != check-runtime ]] || exit 0

if [[ "$MODE" != dry-run ]]; then
    for dataset in "${DATASETS[@]}"; do
        [[ -s "$dataset/meta/info.json" && -s "$dataset/meta/modality.json" ]] || die "Missing LeRobot metadata: $dataset/meta/{info,modality}.json"
    done
fi
if [[ "$MODE" != dry-run ]]; then
    # Run once per node before any process group exists. Shared metadata writes
    # are locked/atomic, so peers reuse the validated statistics immediately.
    for dataset in "${DATASETS[@]}"; do
        "$PYTHON_BIN" -m gr00t.data.prepare_stats --dataset-path "$dataset" \
            --embodiment-tag "$EMBODIMENT_TAG" --modality-config-path "$MODALITY_CONFIG"
    done
fi
[[ "$MODE" != prepare-data ]] || exit 0
if [[ "$MODE" == check-data ]]; then
    for i in "${!DATASETS[@]}"; do
        "$PYTHON_BIN" "$EXAMPLE/check.py" --dataset-path "${DATASETS[$i]}" \
            --base-model-path "$BASE_MODEL_PATH" \
            --report "$TASK_ROOT/results/training/gr00t_n17_checks/dlc_data-node-$NODE_RANK-dataset-$i.json"
    done
    exit 0
fi

if [[ "$MODE" != dry-run ]]; then
    RESUME_CHECK_ARGS=()
    if [[ "$RESUME" == 1 ]]; then RESUME_CHECK_ARGS+=(--resume-latest); fi
    if [[ -n "$RESUME_FROM" ]]; then RESUME_CHECK_ARGS+=(--resume-from "$RESUME_FROM"); fi
    "$PYTHON_BIN" "$SCRIPT_DIR/scripts/gr00t_n17_resume.py" \
        --output-dir "$OUTPUT_DIR" "${RESUME_CHECK_ARGS[@]}" \
        --num-gpus "$TOTAL_GPUS" --global-batch-size "$GLOBAL_BATCH_SIZE" \
        --gradient-accumulation-steps "$GRAD_ACCUM" --max-steps "$MAX_STEPS" \
        --dataset-path "$DATASET_PATH" --embodiment-tag "$EMBODIMENT_TAG"
fi

# Always use torchrun, including one GPU: it replaces DLC's node-level RANK/WORLD_SIZE.
COMMAND=("$PYTHON_BIN" -m torch.distributed.run --nnodes "$NNODES" --nproc_per_node "$NUM_GPUS" --max_restarts 0)
if ((NNODES > 1)); then
    COMMAND+=(--node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")
else
    COMMAND+=(--standalone)
fi
COMMAND+=("$REPO/gr00t/experiment/launch_finetune.py"
    --base-model-path "$BASE_MODEL_PATH" --dataset-path "$DATASET_PATH"
    --embodiment-tag "$EMBODIMENT_TAG" --modality-config-path "$MODALITY_CONFIG"
    --output-dir "$OUTPUT_DIR" --num-gpus "$TOTAL_GPUS"
    --global-batch-size "$GLOBAL_BATCH_SIZE" --gradient-accumulation-steps "$GRAD_ACCUM"
    --no-tune-llm --no-tune-visual --tune-projector --tune-diffusion-model
    --learning-rate "$LEARNING_RATE" --warmup-ratio "$WARMUP_RATIO" --weight-decay "$WEIGHT_DECAY"
    --max-steps "$MAX_STEPS" --save-steps "$SAVE_STEPS" --save-total-limit "$SAVE_TOTAL_LIMIT"
    --logging-steps "$LOG_STEPS"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --ddp-timeout-seconds "$DDP_TIMEOUT_SECONDS"
    --shard-size "$SHARD_SIZE" --num-shards-per-epoch "$NUM_SHARDS_PER_EPOCH"
    --episode-sampling-rate "$EPISODE_SAMPLING_RATE"
    --state-dropout-prob 0.2 --use-percentiles
    --require-cached-stats
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
    --no-save-only-model --no-skip-weight-loading)
if [[ "$RESUME" == 1 ]]; then COMMAND+=(--resume-from-checkpoint); fi
if [[ -n "$RESUME_FROM" ]]; then COMMAND+=(--resume-checkpoint-path "$RESUME_FROM"); fi
if [[ "$USE_WANDB" == 1 ]]; then COMMAND+=(--use-wandb); else COMMAND+=(--no-use-wandb); fi
if [[ "$SWANLAB_MODE" != disabled ]]; then COMMAND+=(--use-swanlab); else COMMAND+=(--no-use-swanlab); fi
printf '%q ' "${COMMAND[@]}"
printf '\n'
[[ "$MODE" != dry-run ]] || exit 0
training_login
exec "${COMMAND[@]}"
