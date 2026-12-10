






#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The shared launcher enters the project directory to load its environment.
export LOCOMAN_REPLAY_CWD="$PWD"
exec bash "$root/sync_eval_mujoco/launch.sh" -m eval.sync_eval_mujoco.replay_raw "$@"
