#!/usr/bin/env bash
set -euo pipefail

directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
models="$directory/../../models/wbwam"
weights="checkpoints/state/step_015000/step_015000.pt"
checkpoint="$models/wbwam_sonic_six_isaacsim_left/$weights"
legacy="$models/wbwam_sonic_fpv_task_bound_20261210/$weights"
if [[ ! -f "$checkpoint" && -f "$legacy" ]]; then
    checkpoint="$legacy"
fi
export WBWAM_CHECKPOINT="${WBWAM_CHECKPOINT:-$checkpoint}"
export LOCOMAN_GS_ROOT="${LOCOMAN_GS_ROOT:-$directory/../../data/isaacsim_gs}"
exec bash "$directory/run.sh" "$@"
