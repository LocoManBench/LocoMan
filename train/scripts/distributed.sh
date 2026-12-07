# Sourced by both SONIC trainers. A scheduler starts one launcher per node.
slurm_launch() {
    local nodes="${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}"
    if ((nodes > 1)) && [[ -z ${NODE_RANK+x} && -z ${RANK+x} ]]; then
        case "${SLURM_STEP_ID:-}" in
            batch|extern|interactive) ;;
            '') [[ -z ${SLURM_PROCID+x} ]] || return 0 ;;
            *) return 0 ;;  # srun already started this worker on its node.
        esac
        exec srun --ntasks="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1 bash "$@"
    fi
}

training_topology() {
    NNODES="${NNODES:-${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-${WORLD_SIZE:-1}}}}"
    if [[ "$NNODES" != 1 && -z "${NODE_RANK:-${SLURM_NODEID:-${RANK:-}}}" ]]; then
        echo 'A multi-node launch needs NODE_RANK, SLURM_NODEID or DLC RANK on each node.' >&2
        return 2
    fi
    NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-${RANK:-0}}}"
    NUM_GPUS="${NUM_GPUS:-${NPROC_PER_NODE:-}}"
    MASTER_ADDR="${MASTER_ADDR:-}"
    MASTER_PORT="${MASTER_PORT:-$1}"
    if [[ "$NNODES" != 1 && -z "$MASTER_ADDR" && -n "${SLURM_JOB_NODELIST:-}" ]]; then
        local hosts
        hosts="$(scontrol show hostnames "$SLURM_JOB_NODELIST")"
        MASTER_ADDR="${hosts%%$'\n'*}"
    fi
}

training_login() {
    if [[ "$SWANLAB_MODE" == cloud && "$NODE_RANK" == 0 ]]; then
        # Keep stdin attached for the first login, before torchrun spawns the workers.
        env -u SWANLAB_PROJECT "$PYTHON_BIN" -c '
import os
from swanlab import sdk
if not os.environ.get("SWANLAB_API_KEY"):
    if not sdk.login_cli(save="root"):
        raise SystemExit("SwanLab login cancelled")
'
    fi
}
