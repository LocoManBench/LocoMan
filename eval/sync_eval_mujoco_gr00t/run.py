"""Headless synchronous GR00T N1.7 + SONIC evaluation of fixed eval_tasks scenes."""
import argparse
from datetime import datetime
import hashlib
import math
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import signal
import sys
import traceback

from .paths import CHECKPOINT, COSMOS, SERVER_PYTHON, PACKAGE, ROOT
from .checkpoint import validate as validate_checkpoint
from functools import partial
from eval.sync_eval_mujoco.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, VIDEO_FPS, configure_training_camera, resolve_scenes
from eval.sync_eval_mujoco.dataset_timeouts import TIMEOUT_HELP
from eval.sync_eval_mujoco.paths import checkpoint_path, DEFAULT_EVAL_ROOT, POLICY_DIR
from eval.sync_eval_mujoco.task_ids import source_task_id, task_index
from .scoring import checker_for
from .policy import ObservationBuilder, RemotePolicy, StandingPolicy
from .server import ManagedServer
from eval.sync_eval_mujoco.gs_camera import Renderer
from eval.sync_eval_mujoco.runtime import rendering_info
from eval.sync_eval_mujoco.report import build_summary, format_summary, save_task_report
from eval.sync_eval_mujoco.paths import PARAMETERS, STANDING_POSE
from eval.sync_eval_mujoco.physics import integer_steps
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.run import episode
from eval.sync_eval_mujoco.sonic import SonicController


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-after-success", action="store_true",
                        help="Keep querying the policy and recording until the task timeout after first success; task/fall failures still stop recording")
    parser.add_argument("--checkpoint", type=checkpoint_path, default=CHECKPOINT,
                        help="User-supplied checkpoint path (or GROOT_CHECKPOINT)")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--language", "--prompt", dest="language",
                        help="Exact evaluation instruction of the selected task")
    parser.add_argument("--task", default="Upper-Body-Manipulation/task3", help="Category-qualified task, e.g. Bimanual-Coordination/task1")
    parser.add_argument("--scene", type=Path, help="One benchmark scene directory/XML, relative to the selected task")
    parser.add_argument("--start-index", type=int, default=1, help="1-based position in numeric scene order (1 = scene_00)")
    parser.add_argument("--num-scenes", "--episodes", dest="episodes", type=int,
                        help="Number of existing scenes; default: all remaining from --start-index")
    cadence = parser.add_mutually_exclusive_group()
    cadence.add_argument("--execute-seconds", "--exec-seconds", type=float,
                         help="Simulation seconds per GR00T chunk; multiple of 0.02 (default: 0.1)")
    cadence.add_argument("--exec-steps", type=int, help="SONIC ticks per chunk, 1..40")
    cadence.add_argument("--inference-hz", type=float, help="Queries per simulation second, 50/N Hz")
    parser.add_argument("--timeout", "--duration", type=float, default=None,
                        help=TIMEOUT_HELP + " Overrides are capped at the task limit.")
    parser.add_argument("--settle-seconds", type=float, default=.4,
                        help="Seconds of SONIC standing control before the first observation (default: 0.4)")
    parser.add_argument("--physics-dt", type=float, help="In-memory override; source XML unchanged")
    parser.add_argument("--initial-pose", choices=["dataset", "standing", "xml"], default="dataset")
    parser.add_argument("--policy-dir", type=Path, default=POLICY_DIR)
    parser.add_argument("--parameters", type=Path, default=PARAMETERS)
    parser.add_argument("--initial-token", type=Path)
    parser.add_argument("--onnx-threads", type=int, default=1)
    parser.add_argument("--hand-update-dt", type=float, default=.002)
    parser.add_argument("--hand-kp", type=float, default=1.5)
    parser.add_argument("--hand-kd", type=float, default=.1)
    parser.add_argument("--hand-delta", type=float, default=.25)
    parser.add_argument("--max-close-ratio", type=float, default=1.)
    parser.add_argument("--success-hold", type=float, default=0.)
    parser.add_argument("--position-tolerance", type=float, help="Override the source task's goal tolerance in meters")
    parser.add_argument("--max-object-speed", type=float, default=.05)
    parser.add_argument("--fall-height", type=float, default=.4)
    parser.add_argument("--fall-hold", type=float, default=.5)
    parser.add_argument("--server-python", type=Path, default=SERVER_PYTHON)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=5552)
    parser.add_argument("--external-server", action="store_true", help="Use an existing GR00T N1.7 SONIC server")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cosmos", type=Path, default=COSMOS, help="Local Cosmos tokenizer/backbone assets")
    parser.add_argument("--server-warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="Seed for the automatically launched GR00T server")
    parser.add_argument("--startup-timeout", type=float, default=900.,
                        help="Model startup wall seconds, including imports and checkpoint reads from NAS (default: 900)")
    parser.add_argument("--inference-timeout", type=float, default=120.)
    parser.add_argument("--video-width", type=int, default=IMAGE_WIDTH, help="Width of EACH video panel")
    parser.add_argument("--video-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--video-fps", type=int, default=VIDEO_FPS)
    parser.add_argument("--third-lookat", type=float, nargs=3)
    parser.add_argument("--third-azimuth", type=float, default=135.)
    parser.add_argument("--third-elevation", type=float, default=-25.)
    parser.add_argument("--third-distance", type=float, default=3.)
    parser.add_argument("--no-video", action="store_true", default=True, help="Keep the trajectory for offline rendering (default)")
    parser.add_argument("--video", dest="no_video", action="store_false")
    parser.add_argument("--record-chunks", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--smoke-test", action="store_true", help="Standing token, excluded from GR00T success metrics")
    parser.add_argument("--output", type=Path, help="A new output directory; existing runs are never overwritten")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Record a scene error and continue with the remaining scenes")
    return parser


def parse_args(argv=None, *, parser=None, resolve_task=True):
    parser = parser or argument_parser()
    args = parser.parse_args(argv)
    needs_checkpoint = not (args.smoke_test or args.external_server or getattr(args, "dry_run", False) or getattr(args, "preflight_only", False))
    if needs_checkpoint and args.checkpoint is None:
        parser.error("请在该模型的 run.sh 中填写 CHECKPOINT，或通过 --checkpoint PATH 指定评测权重。")
    args.auto_timeout = args.timeout is None
    if args.auto_timeout:
        args.timeout = 120.
    args.eval_root = args.eval_root.expanduser().resolve()
    args.control_dt = .02
    if args.execute_seconds is None:
        if args.exec_steps is not None:
            args.execute_seconds = args.exec_steps * args.control_dt
        elif args.inference_hz is not None:
            if not math.isfinite(args.inference_hz) or args.inference_hz <= 0:
                parser.error("--inference-hz must be finite and positive")
            args.execute_seconds = 1. / args.inference_hz
        else:
            args.execute_seconds = .1
    args.camera_name = args.camera_key = "head_camera_left"
    args.image_width, args.image_height = IMAGE_WIDTH, IMAGE_HEIGHT
    args.prompt_source = "annotation" if args.language is None else "override"
    floats = [value for value in vars(args).values() if isinstance(value, float)] + (args.third_lookat or [])
    if not all(math.isfinite(value) for value in floats):
        parser.error("Numeric parameters must be finite")
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--num-scenes/--episodes must be positive; omit it to evaluate all scenes")
    if min(args.start_index, args.execute_seconds, args.timeout, args.onnx_threads,
           args.hand_update_dt, args.hand_kp, args.hand_delta, args.max_object_speed,
           args.fall_height, args.startup_timeout, args.inference_timeout, args.video_fps,
           args.third_distance) <= 0 or (args.physics_dt is not None and args.physics_dt <= 0):
        parser.error("Counts, rates and time limits must be positive")
    if min(args.settle_seconds, args.success_hold, args.position_tolerance or 0.,
           args.fall_hold, args.hand_kd, args.server_warmup, args.seed) < 0:
        parser.error("Settling, tolerances, damping, warmup and seed cannot be negative")
    if not 0 < args.max_close_ratio <= 1 or not 0 < args.server_port < 65536:
        parser.error("max-close-ratio must be in (0,1]; server-port must be in [1,65535]")
    if min(args.video_width, args.video_height) < 2 or args.video_width % 2 or args.video_height % 2:
        parser.error("Video dimensions must be positive even integers")
    if args.language is not None and not args.language.strip():
        parser.error("--language/--prompt must be nonempty")
    try:
        args.exec_steps = integer_steps(args.execute_seconds, args.control_dt, "execute-seconds")
        timeout_steps = integer_steps(args.timeout, args.control_dt, "timeout")
        integer_steps(args.settle_seconds, args.control_dt, "settle-seconds")
        if args.exec_steps < 1 or timeout_steps < 1:
            raise ValueError("Execution and timeout must each allow at least 0.02 simulation seconds")
        if resolve_task:
            resolve_scenes(args, cap_timeout=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.server_python = args.server_python.expanduser().absolute()
    args.cosmos = args.cosmos.expanduser().resolve()
    args.inference_hz = 1. / args.execute_seconds
    if not 1 <= args.exec_steps <= 40:
        parser.error("GR00T SONIC requires 1..40 control ticks (0.02..0.8 seconds) per chunk")
    if needs_checkpoint:
        try:
            validate_checkpoint(args.checkpoint)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    return args


def main(argv=None, *, shared_runtime=None):
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv)
    directory, scenes = resolve_scenes(args, cap_timeout=True)
    name = args.task_name
    output = (args.output or PACKAGE / "results" / name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}\nFixed {name} scenes: {len(scenes)}\n"
          f"Prompt ({args.prompt_source}): {args.language}\n"
          f"GR00T every {args.execute_seconds:g} simulation seconds; timeout {args.timeout:g}s/scene", flush=True)
    checker_sources = [*sorted((ROOT / "eval/sync_eval_mujoco/tasks").glob("*.py")),
                       PACKAGE / "task_goals.py", PACKAGE / "relaxed_goals.py", PACKAGE / "asset_regions.py",
                       PACKAGE / "scoring.py", ROOT / "eval/sync_eval_mujoco/progress.py"]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(policy="gr00t_n17_sonic", rtc_enabled=False, inference_advances_physics=False, headless=True, rendering=rendering_info(), task_directory=str(directory),
                  scenes=[str(path) for path in scenes], selected_episodes=len(scenes),
                  success_checker=f"task_goals.{source_task_id(name)}",
                  automatic_scoring=True,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [*scenes, args.annotations_file, *checker_sources, STANDING_POSE,
                                           Path(args.training_profile["camera_file"]), Path(args.timeout_config_file),
                                           ROOT / "eval/sync_eval_mujoco/dataset.py", ROOT / "eval/sync_eval_mujoco/task_ids.py",
                                           PACKAGE / "serve.py",
                                           PACKAGE / "checkpoint.py", PACKAGE / "policy.py"]},
                  checkpoint_verified_by_launch=False)
    write_json(output / "config.json", config)
    results = []
    report = partial(save_task_report, output, args=args, model="GR00T + sonic_1_1")
    report(build_summary(results, len(scenes), smoke_test=args.smoke_test))
    gs_renderer = Renderer(args.device, output) if "gs_scenes" in args.training_profile else None
    server = policy = None
    try:
        sonic = (shared_runtime[0] if shared_runtime is not None else
                 SonicController.for_evaluation(args))
        write_json(output / "sonic.json", sonic.metadata())
        builder = ObservationBuilder(args.language, args.camera_key)
        checker_type = checker_for(name)
        if shared_runtime is not None:
            policy = shared_runtime[1]
            if not args.smoke_test:
                write_json(output / "server_metadata.json", policy.metadata)
                config["checkpoint_verified_by_launch"] = not args.external_server
                write_json(output / "config.json", config)
        elif args.smoke_test:
            policy = StandingPolicy(sonic.initial_token, max(40, args.exec_steps))
        else:
            if not args.external_server:
                server = ManagedServer(args, output)
                server.start()
            host = "127.0.0.1" if args.server_host == "0.0.0.0" else args.server_host
            policy = RemotePolicy(host, args.server_port, args.inference_timeout, args.exec_steps,
                                  None if args.external_server else args.checkpoint)
            write_json(output / "server_metadata.json", policy.metadata)
            config["checkpoint"] = policy.metadata["checkpoint"]
            if not args.external_server and Path(policy.metadata["checkpoint"]).resolve() != args.checkpoint:
                raise RuntimeError("Launched server reports a different checkpoint")
            config["checkpoint_verified_by_launch"] = not args.external_server
            write_json(output / "config.json", config)
        for index, scene in enumerate(scenes, 1):
            scene_id = scene.parent.name
            episode_seed = args.seed + (task_index(name) * 100 + int(scene_id[6:])) * 100000
            if not args.smoke_test:
                policy.episode_seed = episode_seed
            print(f"[{index}/{len(scenes)}] {name}/{scene_id}", flush=True)
            result = episode(scene, output / scene_id, args, sonic, policy, builder, checker_type,
                             gs_renderer=gs_renderer,
                             camera_setup=partial(configure_training_camera, profile=args.training_profile))
            result.update(policy="gr00t_n17_sonic", rtc_enabled=False, inference_advances_physics=False, execute_seconds=args.execute_seconds, headless=True,
                          task=name, scene_id=scene_id, automatic_scoring=True)
            result["episode_seed"] = episode_seed
            write_json(output / scene_id / "result.json", result)
            results.append(result)
            summary = build_summary(results, len(scenes), smoke_test=args.smoke_test)
            report(summary)
            print(f"  RESULT {result['status']}: {result['reason']}", flush=True)
            if (result["status"] == "error" or "video_error" in result) and not args.continue_on_error:
                print(format_summary(summary), flush=True)
                return 2
        print(format_summary(summary), flush=True)
        print(f"Finished: {output}", flush=True)
        return 2 if any(r["status"] == "error" or "video_error" in r for r in results) else 0
    except KeyboardInterrupt:
        write_json(output / "interrupted.json", dict(completed=len(results), reason="interrupted"))
        return 130
    except Exception as error:
        write_json(output / "error.json", dict(completed=len(results), error=str(error)))
        (output / "error.log").write_text(traceback.format_exc())
        print(f"ERROR: {error}; see {output}", file=sys.stderr)
        return 2
    finally:
        if gs_renderer is not None:
            gs_renderer.close()
        try:
            if policy is not None and shared_runtime is None:
                policy.close()
        finally:
            if server is not None:
                server.close()


if __name__ == "__main__":
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
