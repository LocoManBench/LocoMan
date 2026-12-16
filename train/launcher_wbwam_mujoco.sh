#!/usr/bin/env bash
# Start once per node. torchrun uses all visible local GPUs by default.
# WORLD_SIZE/RANK from DLC count nodes; torchrun supplies process ranks to Python.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GR00T_WORK_ROOT="${GR00T_WORK_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
WBWAM_ROOT="$SCRIPT_DIR/repo/WB-WAM-Official"
PYTHON_BIN="${WBWAM_PYTHON:-${WBWAM_ENV_DIR:-$SCRIPT_DIR/.venv-wbwam}/bin/python}"
source "$SCRIPT_DIR/scripts/distributed.sh"

# SONIC training defaults.
DATASET_PATH="${DATASET_PATH:-$GR00T_WORK_ROOT/data/sonic_six_isaacsim_left}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$GR00T_WORK_ROOT/models/wbwam/base}"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-$GR00T_WORK_ROOT/models/wbwam/pretrain/step_037617.pt}"
TEXT_CACHE_PATH="${TEXT_CACHE_PATH:-$GR00T_WORK_ROOT/eval/sync_eval_mujoco_wbwam/text_embeddings}"
dataset="${DATASET_PATH%/}"
OUTPUT_DIR="${OUTPUT_DIR:-$GR00T_WORK_ROOT/results/training/wbwam_${dataset##*/}}"
# Microbatch and accumulation target the local RTX 4090s.
BATCH_PER_GPU="${BATCH_PER_GPU:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-64}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}" # Used only for GRAD_ACCUM=auto.
MAX_STEPS="${MAX_STEPS:-15000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
SAVE_FINAL="${SAVE_FINAL:-true}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-4}"
LOG_STEPS="${LOG_STEPS:-10}"
NUM_WORKERS="${NUM_WORKERS:-2}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-9}"
VIDEO_STRIDE="${VIDEO_STRIDE:-5}" # 40 actions at 50 Hz, video offsets 0,5,...,40.
RESUME_FROM="${RESUME_FROM:-}"
TEXT_DEVICE="${TEXT_DEVICE:-auto}"
# Global rank 0 creates the SONIC training experiment.
SWANLAB_MODE="${SWANLAB_MODE:-cloud}" # cloud / offline / disabled
SWANLAB_PROJECT="${SWANLAB_PROJECT:-wbwam-g1-sonic}"
SWANLAB_WORKSPACE="${SWANLAB_WORKSPACE:-}"
SWANLAB_RUN_NAME="${SWANLAB_RUN_NAME:-}"

MODE=train
DRY_RUN=false

die() { echo "WB-WAM launcher: $*" >&2; exit 2; }
absolute_path() {
    case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$GR00T_WORK_ROOT" "$1" ;; esac
}
hydra_string() {
    local value="${1//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "$value"
}
usage() {
    cat <<'EOF'
Usage: bash launcher_wbwam_mujoco.sh [options]
  --dry-run             Print the command; no writes, model loading or GPU allocation
  --check-data          Read three real episodes on CPU; requires no model weights
  --check-assets        Validate model files and all task text embeddings on CPU
  --prepare-text        Cache the actual Wan T5 embeddings, once on a single node
  --inspect-checkpoint  Check every pretrained backbone tensor shape on CPU
  --smoke-test          Two optimizer steps, workers=0, separate OUTPUT_DIR_smoke
  --resume PATH         Restore a complete checkpoints/state/step_XXXXXX directory
  -h, --help

Run bash train/launcher_wbwam_mujoco.sh from LocoMan.
DATASET_PATH defaults to data/sonic_six_isaacsim_left. Set it to
data/sonic_six_mujoco_left to train on MuJoCo images.
For distributed jobs, run this script once per node with shared data and outputs.
NUM_GPUS/NNODES/NODE_RANK override NPROC_PER_NODE/WORLD_SIZE/RANK from DLC.

Environment variables override the settings at the top of this file. Relative
paths use GR00T_WORK_ROOT. The Python 3.10 environment needs a CUDA 12.8-capable
driver and the FFmpeg/C++/Python development libraries from the setup guide.
Training uses both pretrained experts, BF16, gradient checkpointing and ZeRO-2;
the text encoder and VAE stay frozen. Text is precomputed before training.
Effective batch = nodes * GPUs/node * BATCH_PER_GPU * GRAD_ACCUM.
SAVE_FINAL=false skips the checkpoint at exit. SAVE_STEPS sets the periodic interval.
GRAD_ACCUM=auto derives accumulation from GLOBAL_BATCH_SIZE and rejects rounding.
The default 40-action horizon is (NUM_VIDEO_FRAMES-1)*VIDEO_STRIDE at 50 Hz.
For SONIC's longer temporal setting, set NUM_VIDEO_FRAMES=33 VIDEO_STRIDE=4.
Cloud training uses the current user’s SwanLab login on global rank 0.
Check and smoke modes disable SwanLab. Each training invocation creates a new
experiment, including checkpoint resumes; its URL is saved in swanlab_run.json.
Resume uses the saved config, dataset, batch and GPU count, ignoring new settings.
--prepare-text uses one GPU if available; TEXT_DEVICE=cpu avoids GPU use.
EOF
}
launch_args=("$@")
while (($#)); do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --check-data|--check-assets|--prepare-text|--inspect-checkpoint|--smoke-test)
            [[ "$MODE" == train ]] || die 'Select one operation'
            MODE="${1#--}"; shift ;;
        --resume)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || die '--resume requires a directory'
            RESUME_FROM="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done
if [[ "$DRY_RUN" == false && ( "$MODE" == train || "$MODE" == smoke-test ) ]]; then
    slurm_launch "$SCRIPT_DIR/launcher_wbwam_mujoco.sh" "${launch_args[@]}"
fi
training_topology 23461
[[ -z "${LOCAL_RANK:-}" ]] || die 'Run this script once per node, outside another torchrun'
[[ -z "$RESUME_FROM" || "$MODE" == train ]] || die '--resume cannot be combined with another operation'
for name in PYTHON_BIN DATASET_PATH BASE_MODEL_PATH INITIAL_CHECKPOINT TEXT_CACHE_PATH OUTPUT_DIR; do
    printf -v "$name" '%s' "$(absolute_path "${!name}")"
done
if [[ -x "${LOCOMAN_CUDA_HOME:-/usr/local/cuda-12.8}/bin/nvcc" ]]; then
    export CUDA_HOME="${LOCOMAN_CUDA_HOME:-/usr/local/cuda-12.8}"
fi
export PATH="$(dirname -- "$PYTHON_BIN"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export PYTHONPATH="$WBWAM_ROOT/training/src"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WBWAM_SONIC_DATASET="$DATASET_PATH"
export DIFFSYNTH_MODEL_BASE_PATH="$BASE_MODEL_PATH" DIFFSYNTH_SKIP_DOWNLOAD=true
export WBWAM_PRETRAIN_CHECKPOINT="$INITIAL_CHECKPOINT"
export WBWAM_TEXT_CACHE_ROOT="$(dirname -- "$TEXT_CACHE_PATH")"
export WBWAM_RUNS_ROOT="$GR00T_WORK_ROOT/results/training"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/tmp/wbwam/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/wbwam/triton}"
export TMPDIR="${WBWAM_TMPDIR:-/tmp/wbwam/tmp}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NO_PROXY="localhost,127.0.0.1${MASTER_ADDR:+,$MASTER_ADDR}${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

if [[ -n "$RESUME_FROM" ]]; then
    RESUME_FROM="$(absolute_path "$RESUME_FROM")"
    [[ -x "$PYTHON_BIN" ]] || die "Missing Python: $PYTHON_BIN"
restored="$("$PYTHON_BIN" - "$RESUME_FROM" <<'PY'
import json
import sys
from pathlib import Path
from omegaconf import OmegaConf
p = Path(sys.argv[1]).resolve()
if p.parent.name != 'state' or p.parent.parent.name != 'checkpoints':
    raise SystemExit('Expected checkpoints/state/step_XXXXXX')
if not (p / 'trainer_state.json').is_file():
    raise SystemExit('Missing trainer_state.json')
done = json.loads((p / 'complete.json').read_text())
cfg = OmegaConf.load(p.parents[2] / 'config.yaml')
expected_target = 'wbwam.datasets.sonic_mujoco.SonicMujocoDataset'
if cfg.data.get('_target_', expected_target) != expected_target:
    raise SystemExit('Checkpoint does not use the SONIC MuJoCo dataset')
if Path(cfg.output_dir).resolve() != p.parents[2]:
    raise SystemExit('Use the original shared mount path to resume')
for value in (cfg.output_dir, cfg.data.root, cfg.batch_size, cfg.gradient_accumulation_steps,
              done['world_size'], cfg.data.text_embedding_cache_dir, cfg.model.initial_checkpoint,
              cfg.base_model_path, cfg.data.get('num_frames', 9),
              cfg.data.get('action_video_freq_ratio', 5)):
    print(value)
PY
    )" || die 'Cannot read complete resume checkpoint'
    mapfile -t values <<< "$restored"
    OUTPUT_DIR="${values[0]}" DATASET_PATH="${values[1]}"
    BATCH_PER_GPU="${values[2]}" GRAD_ACCUM="${values[3]}" RESUME_WORLD_SIZE="${values[4]}"
    TEXT_CACHE_PATH="${values[5]}" INITIAL_CHECKPOINT="${values[6]}"
    BASE_MODEL_PATH="${values[7]}"
    NUM_VIDEO_FRAMES="${values[8]}" VIDEO_STRIDE="${values[9]}"
fi
if [[ "$MODE" == smoke-test ]]; then
    OUTPUT_DIR="${OUTPUT_DIR%/}_smoke"
    MAX_STEPS=2 SAVE_STEPS=2 SAVE_FINAL=false LOG_STEPS=1 NUM_WORKERS=0 GRAD_ACCUM=1
fi

TOOLS=("$PYTHON_BIN" "$WBWAM_ROOT/training/scripts/sonic_tools.py")
TOOL_ARGS=(--dataset "$DATASET_PATH" --base-models "$BASE_MODEL_PATH" --checkpoint "$INITIAL_CHECKPOINT"
           --text-cache "$TEXT_CACHE_PATH" --num-frames "$NUM_VIDEO_FRAMES" --video-stride "$VIDEO_STRIDE")
case "$MODE" in
    check-data|check-assets|prepare-text|inspect-checkpoint)
        COMMAND=("${TOOLS[@]}" "$MODE" "${TOOL_ARGS[@]}" --device "$TEXT_DEVICE")
        if [[ "$DRY_RUN" == true ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
        [[ -x "$PYTHON_BIN" ]] || die "Missing environment: run bash train/setup_env.sh"
        mkdir -p "$TMPDIR"
        unset WORLD_SIZE RANK LOCAL_WORLD_SIZE
        exec "${COMMAND[@]}"
        ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != -1 ]]; then
    IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
    VISIBLE_COUNT="${#devices[@]}"
fi
if [[ -z "$NUM_GPUS" ]]; then
    if [[ -n "${VISIBLE_COUNT:-}" ]]; then NUM_GPUS="$VISIBLE_COUNT"
    elif [[ "$DRY_RUN" == true ]]; then
        NUM_GPUS=1
        if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]] && command -v nvidia-smi >/dev/null; then
            NUM_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
        fi
    else NUM_GPUS="$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')"; fi
fi
for name in NNODES NUM_GPUS BATCH_PER_GPU MASTER_PORT MAX_STEPS SAVE_STEPS SAVE_TOTAL_LIMIT LOG_STEPS NUM_VIDEO_FRAMES VIDEO_STRIDE; do
    [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
done
[[ "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] && ((NODE_RANK < NNODES)) || die 'Invalid NODE_RANK'
[[ "$NUM_WORKERS" =~ ^(0|[1-9][0-9]*)$ ]] || die 'NUM_WORKERS must be a nonnegative integer'
[[ "$SAVE_FINAL" == true || "$SAVE_FINAL" == false ]] || die 'SAVE_FINAL must be true or false'
((MASTER_PORT <= 65535)) || die 'Invalid MASTER_PORT'
((NUM_VIDEO_FRAMES >= 5 && (NUM_VIDEO_FRAMES - 1) % 4 == 0)) || die 'NUM_VIDEO_FRAMES must be 4k+1 >= 5'
[[ -z "${VISIBLE_COUNT:-}" ]] || ((NUM_GPUS <= VISIBLE_COUNT)) || die 'NUM_GPUS exceeds visible GPUs'
TOTAL_GPUS=$((NNODES * NUM_GPUS))
if [[ "$GRAD_ACCUM" == auto ]]; then
    [[ "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || die 'Invalid GLOBAL_BATCH_SIZE'
    ((GLOBAL_BATCH_SIZE % (TOTAL_GPUS * BATCH_PER_GPU) == 0)) || die 'GLOBAL_BATCH_SIZE is not divisible by total microbatch'
    GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / (TOTAL_GPUS * BATCH_PER_GPU)))
fi
[[ "$GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]] || die 'GRAD_ACCUM must be a positive integer or auto'
[[ -z "$RESUME_FROM" ]] || ((TOTAL_GPUS == RESUME_WORLD_SIZE)) || die "Resume requires $RESUME_WORLD_SIZE GPUs"
case "$SWANLAB_MODE" in cloud|offline|disabled) ;; *) die 'SWANLAB_MODE must be cloud, offline, or disabled' ;; esac
[[ "$MODE" == train ]] || SWANLAB_MODE=disabled
SWANLAB_RUN_NAME="${SWANLAB_RUN_NAME:-$(basename -- "$OUTPUT_DIR")}"
export SWANLAB_MODE SWANLAB_PROJECT SWANLAB_RUN_NAME
if [[ -n "$SWANLAB_WORKSPACE" ]]; then export SWANLAB_WORKSPACE; fi

DIST_ARGS=(--nnodes="$NNODES" --nproc_per_node="$NUM_GPUS" --max_restarts=0)
if ((NNODES > 1)); then
    case "$MASTER_ADDR" in ''|localhost|127.*|0.0.0.0|::1) die 'Multi-node training needs a non-loopback MASTER_ADDR' ;; esac
    DIST_ARGS+=(--node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
else
    DIST_ARGS+=(--standalone)
fi
TRAIN_ARGS=()
if [[ -n "$RESUME_FROM" ]]; then
    TRAIN_ARGS+=(--resume "$RESUME_FROM")
else
    TRAIN_ARGS+=(--set "output_dir=$(hydra_string "$OUTPUT_DIR")"
        "data.root=$(hydra_string "$DATASET_PATH")"
        "data.text_embedding_cache_dir=$(hydra_string "$TEXT_CACHE_PATH")"
        "model.initial_checkpoint=$(hydra_string "$INITIAL_CHECKPOINT")"
        "batch_size=$BATCH_PER_GPU" "gradient_accumulation_steps=$GRAD_ACCUM"
        "max_steps=$MAX_STEPS" "save_every=$SAVE_STEPS" "save_final=$SAVE_FINAL" "save_total_limit=$SAVE_TOTAL_LIMIT"
        "log_every=$LOG_STEPS" "num_workers=$NUM_WORKERS" "learning_rate=$LEARNING_RATE"
        "data.num_frames=$NUM_VIDEO_FRAMES" "data.action_video_freq_ratio=$VIDEO_STRIDE")
fi
COMMAND=("$PYTHON_BIN" -m torch.distributed.run "${DIST_ARGS[@]}"
         "$WBWAM_ROOT/training/scripts/train_sonic_mujoco.py" "${TRAIN_ARGS[@]}")
export ACCELERATE_USE_DEEPSPEED=true
export ACCELERATE_DEEPSPEED_CONFIG_FILE="$WBWAM_ROOT/training/scripts/ds_configs/ds_zero2_config.json"
echo "WB-WAM: nodes=$NNODES GPUs/node=$NUM_GPUS rank=$NODE_RANK batch/GPU=$BATCH_PER_GPU accumulation=$GRAD_ACCUM effective_batch=$((TOTAL_GPUS * BATCH_PER_GPU * GRAD_ACCUM))" >&2
echo "Dataset: $DATASET_PATH" >&2
echo "Output: $OUTPUT_DIR" >&2
echo "SwanLab: mode=$SWANLAB_MODE project=$SWANLAB_PROJECT run_name=$SWANLAB_RUN_NAME" >&2
if [[ "$DRY_RUN" == true ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
[[ -x "$PYTHON_BIN" ]] || die 'Missing environment: run bash train/setup_env.sh'
if [[ "$SWANLAB_MODE" != disabled ]]; then
    "$PYTHON_BIN" - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    print('SwanLab SDK:', version('swanlab'))
except PackageNotFoundError:
    raise SystemExit('Missing SwanLab SDK: install swanlab==0.9.2 in the WB-WAM environment')
PY
fi
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
"${TOOLS[@]}" check-assets "${TOOL_ARGS[@]}"
"$PYTHON_BIN" - "$NUM_GPUS" <<'PY'
import sys
import torch
count = int(sys.argv[1])
if torch.cuda.device_count() < count:
    raise SystemExit(f'Need {count} CUDA GPUs, detected {torch.cuda.device_count()}')
for i in range(count):
    with torch.cuda.device(i):
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(f'GPU {i} does not support BF16')
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
PY
"$PYTHON_BIN" "$SCRIPT_DIR/scripts/check_triton_runtime.py"
cd "$WBWAM_ROOT/training"
training_login
exec "${COMMAND[@]}"
