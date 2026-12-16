#!/usr/bin/env bash
set -euo pipefail

export DATASET_PATH="${DATASET_PATH:-data/sonic_six_isaacsim_left}"
export BATCH_SIZE="${BATCH_SIZE:-4}"  # 每张 GPU 的 batch size

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/scripts/train_gr00t.sh" "$@"
