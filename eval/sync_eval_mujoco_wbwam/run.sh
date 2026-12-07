#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT=""  # 填写 WBWAM 的 checkpoints/state/step_XXXXXX 目录或独立的 step_XXXXXX.pt 文件
export WBWAM_CHECKPOINT="${WBWAM_CHECKPOINT:-$CHECKPOINT}"

directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
module=eval.sync_eval_mujoco_wbwam.run
case "${1:-all}" in
    all) module=eval.sync_eval_mujoco_wbwam.batch ;;
    --dry-run|--gpus|--tasks|--workers-per-gpu)
        exec bash "$directory/../sync_eval_mujoco/launch.sh" -m eval.sync_eval_mujoco_wbwam.batch "$@" ;;
    preflight|prepare|audit) module="eval.sync_eval_mujoco_wbwam.$1" ;;
    render) module=eval.sync_eval_mujoco.render ;;
    *) exec bash "$directory/../sync_eval_mujoco/launch.sh" -m "$module" "$@" ;;
esac
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$directory/../sync_eval_mujoco/launch.sh" -m "$module" "$@"
