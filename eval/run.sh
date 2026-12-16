#!/usr/bin/env bash
# Batch evaluation. The model-specific scripts also support single scenes and replay.
set -euo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher=run_gs.sh
if [[ "${1:-}" == --mujoco ]]; then
    launcher=run.sh
    unset LOCOMAN_GS_ROOT
    shift
fi
case "${1:-}" in
    gr00t|wbwam) policy="$1"; shift ;;
    -h|--help)
        echo 'Usage: bash eval/run.sh [--mujoco] [wbwam|gr00t] [batch options]'
        echo 'Defaults to Isaac Sim and WB-WAM. Use wbwam --help or gr00t --help for batch options.'
        exit 0 ;;
    ''|-*) policy=wbwam ;;
    *) echo "Unknown policy: $1 (expected wbwam or gr00t)" >&2; exit 2 ;;
esac

if [[ "$policy" == gr00t ]]; then
    # The released GR00T checkpoint was trained on MuJoCo images.
    checkpoint=results/training/gr00t_n17_g1_sonic_six_isaacsim_left/checkpoint-70000
    if [[ "$launcher" == run.sh ]]; then checkpoint=models/gr00t/checkpoint-70000; fi
    export GROOT_CHECKPOINT="${GROOT_CHECKPOINT:-$checkpoint}"
elif [[ "$launcher" == run.sh ]]; then
    export WBWAM_CHECKPOINT="${WBWAM_CHECKPOINT:-models/wbwam/wbwam_sonic_six_mujoco_left/checkpoints/state/step_015000/step_015000.pt}"
fi
exec bash "$directory/sync_eval_mujoco_$policy/$launcher" all "$@"
