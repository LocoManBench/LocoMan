#!/usr/bin/env bash
# Render the saved MuJoCo states from one evaluation episode.
set -euo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LOCOMAN_RENDER_CWD="$PWD"
exec bash "$directory/sync_eval_mujoco/launch.sh" -m eval.sync_eval_mujoco.render "$@"
