"""Headless synchronous wbwam evaluation of existing eval_tasks layouts."""
import argparse
from datetime import datetime
import math
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import signal
import sys
import traceback

from functools import partial
from .deployment import PACKAGE, ROOT, SERVER_PYTHON, VARIANTS, resolve_scenes, hashes, source_paths, configure_training_camera
from .checkpoint import validate as validate_checkpoint
from .progress import checker_for, observed_checker, scoring_revision
from .policy import ObservationBuilder, RemotePolicy, StandingPolicy
from .server import ManagedServer
from eval.sync_eval_mujoco.dataset import IMAGE_HEIGHT, IMAGE_WIDTH, VIDEO_FPS
from eval.sync_eval_mujoco.runtime import rendering_info
from .checkpoint import metadata_paths
from .metrics import build_summary, format_summary, save_summary
from eval.sync_eval_mujoco.sonic import SonicController
from eval.sync_eval_mujoco.paths import checkpoint_path, PARAMETERS
from eval.sync_eval_mujoco.task_ids import task_index
from eval.sync_eval_mujoco.physics import integer_steps
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.run import episode


def argument_parser(variant="sonic_1_1"):
    defaults = VARIANTS[variant]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-after-success", action="store_true",
                        help="Keep querying the policy and recording until the task timeout after first success; task/fall failures still stop recording")
    parser.add_argument("--checkpoint", type=checkpoint_path, default=defaults["checkpoint"],
                        help="User-supplied checkpoint path (or WBWAM_CHECKPOINT)")
    parser.set_defaults(variant=variant)
    parser.add_argument("--eval-root", type=Path, default=defaults["eval_root"])
    parser.add_argument("--language", "--prompt", dest="language",
                        help="Optional override; by default read task_language_annotations.txt")
    parser.add_argument("--task", default="Upper-Body-Manipulation/task3", help="Category-qualified task, e.g. Bimanual-Coordination/task1")
    parser.add_argument("--scene", type=Path, help="One generated scene directory/XML, relative to the selected task")
    parser.add_argument("--start-index", type=int, default=1, help="1-based position in numeric scene order (1 = scene_00)")
    parser.add_argument("--num-scenes", "--episodes", dest="episodes", type=int,
                        help="Number of existing scenes; default: all remaining from --start-index")
    cadence = parser.add_mutually_exclusive_group()
    cadence.add_argument("--execute-seconds", "--exec-seconds", type=float)
    cadence.add_argument("--exec-steps", type=int, help="50 Hz control ticks per policy query, 1..40")
    cadence.add_argument("--inference-hz", type=float, help="Queries per simulated second; default 5")
    parser.add_argument("--timeout", "--duration", type=float,
                        help="Optional smoke/debug override; defaults to the dataset's eval_timeouts.json")
    parser.add_argument("--settle-seconds", type=float, default=defaults["settle_seconds"])
    parser.add_argument("--physics-dt", type=float, help="In-memory override; source XML unchanged")
    parser.add_argument("--initial-pose", choices=["standing", "xml"], default="xml")
    parser.add_argument("--policy-dir", type=Path, default=defaults["policy_dir"])
    parser.add_argument("--parameters", type=Path, default=PARAMETERS)
    parser.add_argument("--initial-token", type=Path)
    parser.add_argument("--onnx-threads", type=int, default=1)
    parser.add_argument("--record-chunks", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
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
    parser.add_argument("--server-port", type=int, default=defaults["port"],
                        help="Policy port. Batch default: 0 assigns a free port per GPU. A positive batch port starts a consecutive range.")
    parser.add_argument("--external-server", action="store_true", help="Use an existing wbwam WebSocket server")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-steps", type=int, default=10, help="Action denoising steps in native first_frame mode (independent of 5 Hz queries)")
    parser.add_argument("--server-warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43, help="Seed for the automatically launched wbwam server")
    parser.add_argument("--startup-timeout", type=float, default=1800.,
                        help="Model startup wall seconds, including imports and checkpoint reads from NAS (default: 1800)")
    parser.add_argument("--inference-timeout", type=float, default=120.)
    parser.add_argument("--video-width", type=int, default=IMAGE_WIDTH, help="Width of EACH video panel")
    parser.add_argument("--video-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--video-fps", type=int, default=VIDEO_FPS)
    parser.add_argument("--third-lookat", type=float, nargs=3)
    parser.add_argument("--third-azimuth", type=float, default=135.)
    parser.add_argument("--third-elevation", type=float, default=-25.)
    parser.add_argument("--third-distance", type=float, default=3.)
    parser.add_argument("--no-video", action="store_true", default=True, help="Default: keep trajectories without videos")
    parser.add_argument("--video", dest="no_video", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", help="Standing token, excluded from wbwam success metrics")
    parser.add_argument("--output", type=Path, help="A new output directory; existing runs are never overwritten")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Record a scene error and continue with the remaining scenes")
    return parser


def parse_args(argv=None, *, parser=None, resolve_task=True, variant="sonic_1_1"):
    parser = parser or argument_parser(variant)
    args = parser.parse_args(argv)
    needs_checkpoint = not (args.smoke_test or args.external_server or getattr(args, "dry_run", False))
    if needs_checkpoint and args.checkpoint is None:
        parser.error("请在该模型的 run.sh 中填写 CHECKPOINT，或通过 --checkpoint PATH 指定评测权重。")
    args.control_dt = .02
    args.auto_timeout = args.timeout is None
    args.timeout = 60. if args.timeout is None else args.timeout
    if args.inference_hz is not None and (not math.isfinite(args.inference_hz) or args.inference_hz <= 0):
        parser.error("--inference-hz must be finite and positive")
    if args.execute_seconds is None:
        args.execute_seconds = (args.exec_steps * args.control_dt if args.exec_steps is not None else
                                1. / args.inference_hz if args.inference_hz is not None else .2)
    args.inference_hz = 1. / args.execute_seconds if args.execute_seconds else 0.
    args.eval_root = args.eval_root.expanduser().resolve()
    args.policy_dir = args.policy_dir.expanduser().resolve()
    if args.policy_dir != VARIANTS[args.variant]["policy_dir"].resolve():
        parser.error("Sonic decoder must match the checkpoint training variant")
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
           args.third_distance, args.num_steps, args.log_every) <= 0 or (args.physics_dt is not None and args.physics_dt <= 0):
        parser.error("Counts, rates and time limits must be positive")
    if min(args.settle_seconds, args.success_hold, args.position_tolerance or 0.,
           args.fall_hold, args.hand_kd, args.server_warmup, args.seed) < 0:
        parser.error("Settling, tolerances, damping, warmup and seed cannot be negative")
    if not 0 < args.max_close_ratio <= 1:
        parser.error("max-close-ratio must be in (0,1]")
    if not 0 <= args.server_port < 65536 or (args.external_server and args.server_port == 0):
        parser.error("server-port must be in [0,65535]; an external server needs a positive port")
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
            resolve_scenes(args)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    args.server_python = args.server_python.expanduser().absolute()
    if not 1 <= args.exec_steps <= 40:
        parser.error("wbwam requires 1..40 control ticks per inference")
    try:
        if needs_checkpoint:
            validate_checkpoint(args.checkpoint, args.variant, prompts=[args.language] if resolve_task else [])
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return args


def main(argv=None, *, shared_runtime=None, variant="sonic_1_1"):
    args = argv if isinstance(argv, argparse.Namespace) else parse_args(argv, variant=variant)
    directory, scenes = resolve_scenes(args)
    name = args.task_name
    output = (args.output or PACKAGE / "results" / name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}\nwbwam + {args.variant}: {name}, {len(scenes)} scenes; "
          f"{args.inference_hz:g} Hz; timeout {args.timeout:g}s", flush=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    checkpoint_metadata = [] if args.smoke_test or args.external_server else metadata_paths(args.checkpoint)
    config.update(policy="wbwam_g1_sonic", headless=True, rtc_enabled=False, inference_advances_physics=False,
                  rendering=rendering_info(), task_directory=str(directory), scenes=list(map(str, scenes)),
                  selected_episodes=len(scenes), automatic_scoring=True, scoring_revision=scoring_revision(name),
                  source_sha256=hashes([*source_paths(), *scenes, args.annotations_file,
                                        Path(args.timeout_config_file), Path(args.training_profile["camera_file"]),
                                        *checkpoint_metadata]), checkpoint_verified_by_launch=False)
    write_json(output / "config.json", config)
    results = []
    save_summary(output, build_summary(results, len(scenes), smoke_test=args.smoke_test))
    server = policy = None
    try:
        sonic = (shared_runtime[0] if shared_runtime is not None else
                 SonicController(args.policy_dir, args.parameters, args.onnx_threads, args.initial_token))
        write_json(output / "sonic.json", sonic.metadata())
        builder = ObservationBuilder(args.language, args.camera_key)
        checker_type = observed_checker(checker_for(args.variant, name))
        if shared_runtime is not None:
            policy = shared_runtime[1]
        elif args.smoke_test:
            policy = StandingPolicy(sonic.initial_token, 40)
        else:
            if not args.external_server:
                server = ManagedServer(args, output)
                server.start()
            host = "127.0.0.1" if args.server_host == "0.0.0.0" else args.server_host
            policy = RemotePolicy(host, args.server_port, args.inference_timeout, args.exec_steps, None if args.external_server else args.checkpoint)
        if not args.smoke_test:
            if policy.metadata["sonic_variant"] != args.variant:
                raise RuntimeError("Server Sonic variant differs from the requested evaluation")
            if policy.metadata.get("num_steps") != args.num_steps:
                raise RuntimeError("Server denoising steps differ from the requested evaluation")
            write_json(output / "server_metadata.json", policy.metadata)
            config["server_port"] = args.server_port
            config["checkpoint"] = policy.metadata["checkpoint"]
            config["checkpoint_verified_by_launch"] = not args.external_server
            write_json(output / "config.json", config)
        for index, scene in enumerate(scenes, 1):
            scene_id = scene.parent.name
            episode_seed = args.seed + task_index(name) * 100000 + int(scene_id[6:])
            if hasattr(policy, "set_episode_seed"):
                policy.set_episode_seed(episode_seed)
            print(f"[{index}/{len(scenes)}] {name}/{scene_id}", flush=True)
            result = episode(scene, output / scene_id, args, sonic, policy, builder, checker_type,
                             camera_setup=partial(configure_training_camera, profile=args.training_profile))
            criteria = result.get("criteria", {})
            result.update(policy="wbwam_g1_sonic", sonic_variant=args.variant, checkpoint=config["checkpoint"],
                          execute_seconds=args.execute_seconds, inference_hz=args.inference_hz,
                          timeout_seconds=args.timeout, headless=True, task=name, scene_id=scene_id,
                          episode_seed=episode_seed, automatic_scoring=True, scoring_revision=config["scoring_revision"],
                          initial_goal_satisfied=criteria.get("initial_goal_satisfied", False),
                          initial_progress_score=criteria.get("initial_progress_score", 0.),
                          score=float(criteria.get("score", result["status"] == "success")),
                          completed_atomic_steps=criteria.get("completed_atomic_steps"),
                          total_atomic_steps=criteria.get("total_atomic_steps"))
            write_json(output / scene_id / "result.json", result)
            results.append(result)
            summary = build_summary(results, len(scenes), smoke_test=args.smoke_test)
            save_summary(output, summary)
            print(f"  RESULT {result['status']}: {result['reason']}; score={result['score']:g}", flush=True)
            if result["status"] == "error" and not args.continue_on_error:
                return 2
        print(format_summary(summary), flush=True)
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
        try:
            if policy is not None and shared_runtime is None:
                policy.close()
        finally:
            if server is not None:
                server.close()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    raise SystemExit(main())
