#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
if [[ -f "$root/.env" ]]; then
    source "$root/.env"
fi
if [[ -f "$root/eval/.env" ]]; then
    source "$root/eval/.env"
fi
# Report an unconfigured managed evaluation before probing a GPU or starting Python.
case "${2:-}" in
    eval.sync_eval_mujoco_gr00t.run|eval.sync_eval_mujoco_gr00t.parallel_eval) checkpoint_var=GROOT_CHECKPOINT ;;
    eval.sync_eval_mujoco_wbwam.run|eval.sync_eval_mujoco_wbwam.batch) checkpoint_var=WBWAM_CHECKPOINT ;;
    *) checkpoint_var='' ;;
esac
if [[ -n "$checkpoint_var" && -z "${!checkpoint_var:-}" ]]; then
    needs_checkpoint=true
    for argument in "$@"; do
        case "$argument" in
            --checkpoint|--checkpoint=*|--external-server|--smoke-test|--dry-run|--preflight-only|--help|-h)
                needs_checkpoint=false; break ;;
        esac
    done
    if [[ "$needs_checkpoint" == true ]]; then
        echo '请在该模型的 run.sh 中填写 CHECKPOINT，或通过 --checkpoint PATH 指定评测权重。' >&2
        exit 2
    fi
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
python="${SYNC_EVAL_PYTHON:-${EVAL_ENV_DIR:-$root/eval/.venv}/bin/python}"
if [[ ! -x "$python" ]]; then
    echo "Missing evaluation Python at $python. Run bash eval/setup_env.sh." >&2
    exit 1
fi
for argument in "$@"; do
    case "$argument" in
        --view)
            if [[ "${2:-}" == eval.sync_eval_mujoco.replay_raw ]]; then
                # The interactive window owns its GLFW context; the MP4 path uses the headless probe.
                export MUJOCO_GL=glfw
                unset PYOPENGL_PLATFORM
                exec "$python" "$@"
            fi
            ;;
        eval.sync_eval_mujoco_wbwam.preflight|eval.sync_eval_mujoco_wbwam.audit|eval.sync_eval_mujoco_wbwam.prepare|eval.sync_eval_mujoco_gr00t.audit_eval|--help|-h|--dry-run|--preflight-only)
            if [[ "${MUJOCO_GL:-auto}" == auto ]]; then export MUJOCO_GL=egl; fi
            exec "$python" "$@"
            ;;
    esac
done
# The GS policy camera runs in its own Kit process. Only the optional
# third-person replay still needs a MuJoCo OpenGL context.
if [[ -n "${LOCOMAN_GS_ROOT:-}" && "${2:-}" != *render* && " $* " != *" --video "* && " $* " != *" --videos "* ]]; then
    export MUJOCO_GL=disable
    exec "$python" "$@"
fi
if [[ "${MUJOCO_GL:-auto}" != osmesa && -f /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$root/eval/sync_eval_mujoco/egl_nvidia.json}"
fi
exec "$python" -m eval.sync_eval_mujoco.runtime -- "$@"
