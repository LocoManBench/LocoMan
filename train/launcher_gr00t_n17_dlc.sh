#!/usr/bin/env bash
set -euo pipefail

export DATASET_PATH="${DATASET_PATH:-data/sonic_six_mujoco_left}"
export OUTPUT_DIR="${OUTPUT_DIR:-results/training/gr00t_n17_g1_sonic_six_mujoco_left}"
export BATCH_SIZE="${BATCH_SIZE:-4}"  # 每张 GPU 的 batch size

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/scripts/train_gr00t.sh" "$@"
