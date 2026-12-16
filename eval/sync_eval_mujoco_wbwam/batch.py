"""Evaluate fixed scenes with one persistent WBWAM server on each selected GPU."""
import copy
import signal

from eval.sync_eval_mujoco import gs_bindings
from eval.sync_eval_mujoco.dataset import profiles
from eval.sync_eval_mujoco.gpus import select_gpus
from eval.sync_eval_mujoco.task_ids import resolve_task, task_sort_key
from . import run
from .deployment import VARIANTS, resolve_scenes
from .prepare import prepare_for_tasks
from .parallel import execute


def plan(argv=None, *, variant="sonic_1_1"):
    parser = run.argument_parser(variant)
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--gpus", help="Comma-separated GPU indices (default: all visible GPUs)")
    parser.add_argument("--workers-per-gpu", type=int, default=1 if gs_bindings.enabled() else 2)
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(task=None, episodes=20, continue_on_error=True, server_port=0)
    args = run.parse_args(argv, parser=parser, resolve_task=False)
    if args.external_server:
        parser.error("Parallel mode manages its own per-GPU servers")
    if any(v is not None for v in (args.task, args.scene, args.language)):
        parser.error("Batch mode uses --tasks and the exact per-task training prompts")
    try:
        available = profiles(args.eval_root)
        names = available.keys() if args.tasks == ["all"] else [resolve_task(t, available) for t in args.tasks]
        if not names:
            raise ValueError(f"No tasks in {args.eval_root}")
        requested = None if args.gpus is None else [int(g) for g in args.gpus.split(",")]
        gpus = select_gpus(requested, allow_empty=args.dry_run)
        args.gpus = ",".join(map(str, gpus))
        if args.workers_per_gpu < 1 or args.server_port + len(gpus) > 65536:
            raise ValueError("Invalid workers-per-gpu or server port range")
        tasks = []
        for name in sorted(set(names), key=task_sort_key):
            task_args = copy.deepcopy(args)
            task_args.task = name
            _, scenes = resolve_scenes(task_args)
            tasks.append((task_args, scenes))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    return args, tasks


def main(argv=None, *, variant="sonic_1_1"):
    args, tasks = plan(argv, variant=variant)
    if not args.dry_run and not args.smoke_test:
        prepare_for_tasks(args, tasks)
    return execute(args, tasks, VARIANTS[variant]["package"])


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    raise SystemExit(main())
