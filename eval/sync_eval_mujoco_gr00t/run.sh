#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT=""  # 填写 GR00T 微调 checkpoint 目录
export GROOT_CHECKPOINT="${GROOT_CHECKPOINT:-$CHECKPOINT}"

directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
module=eval.sync_eval_mujoco_gr00t.run
case "${1:-all}" in
    all|parallel|parallel-eval) module=eval.sync_eval_mujoco_gr00t.parallel_eval ;;
    --dry-run|--gpus|--tasks|--workers-per-gpu)
        exec bash "$directory/../sync_eval_mujoco/launch.sh" -m eval.sync_eval_mujoco_gr00t.parallel_eval "$@" ;;
    audit) module=eval.sync_eval_mujoco_gr00t.audit_eval ;;
    render) module=eval.sync_eval_mujoco.render ;;
    render-all) module=eval.sync_eval_mujoco_gr00t.render_all ;;
    rescore) module=eval.sync_eval_mujoco_gr00t.rescore ;;
    *) exec bash "$directory/../sync_eval_mujoco/launch.sh" -m "$module" "$@" ;;
esac
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$directory/../sync_eval_mujoco/launch.sh" -m "$module" "$@"
