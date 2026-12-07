"""Multi-GPU evaluation: one persistent model/GPU and isolated simulation workers.

Threaded model startup, spawn-based MuJoCo/SONIC workers, a dynamic scene queue,
per-scene RNG streams, bounded retries and resumable, atomic CSV/JSON reports.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
from datetime import datetime
from functools import partial
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import sys
import time
import traceback

from . import run
from .assets import inspect_xml, verify_assets, wait_for_extraction
from .checkpoint import prepare
from .paths import PACKAGE, ROOT
from .policy import ObservationBuilder, RemotePolicy, StandingPolicy
from .server import ManagedServer
from .scoring import SCORE_FIELDS, progress_summary
from .relaxed_goals import CRITERIA_VERSION
from .task_goals import checker_for
from eval.sync_eval_mujoco.dataset import configure_training_camera, resolve_scenes, profiles
from eval.sync_eval_mujoco.gpus import select_gpus
from eval.sync_eval_mujoco.paths import dataset_file
from eval.sync_eval_mujoco.task_ids import resolve_task, task_index, task_sort_key
from eval.sync_eval_mujoco.metrics import build_summary, save_summary
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.run import episode
from eval.sync_eval_mujoco.sonic import SonicController


def plan(argv=None):
    parser = run.argument_parser()
    parser.description = __doc__
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--gpus", nargs="+", type=int, help="GPU indices (default: all visible GPUs)")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=16550)
    parser.add_argument("--retries", type=int, default=1, help="Retries for infrastructure errors only")
    parser.add_argument("--wait-assets", action="store_true", help="Wait for an active local archive extraction before verifying scene assets")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--videos", action="store_true", help="Render all videos after each trial (slow)")
    parser.set_defaults(task=None, episodes=20,
                        initial_pose="xml", settle_seconds=.4, onnx_threads=1, no_video=True,
                        continue_on_error=True, startup_timeout=1200.,
                        success_hold=0., timeout=None)
    args = run.parse_args(argv, parser=parser, resolve_task=False)
    args.no_video = args.no_video and not args.videos
    if args.external_server or any(v is not None for v in (args.task, args.scene, args.language)):
        parser.error("parallel manages its own servers and per-task prompts/checkers; use --tasks")
    try:
        args.gpus = select_gpus(args.gpus, allow_empty=args.dry_run or args.preflight_only)
    except ValueError as error:
        parser.error(str(error))
    if min(args.workers_per_gpu, args.log_every) < 1 or args.retries < 0 or not 0 < args.base_port < 65536-len(args.gpus):
        parser.error("Invalid concurrency, retries, log interval or port range")
    names = sorted(profiles(args.eval_root), key=task_sort_key)
    if args.tasks != ["all"]:
        try:
            selected = {resolve_task(n, names) for n in args.tasks}
        except ValueError as error:
            parser.error(str(error))
        names = [name for name in names if name in selected]
    tasks = []
    for name in names:
        task_args = copy.copy(args)
        task_args.task = name
        try:
            checker_for(name)
            _, scenes = resolve_scenes(task_args, cap_timeout=True)
        except (KeyError, ValueError, OSError) as error:
            parser.error(str(error))
        tasks.append(dict(task=name, profile=task_args.training_profile, timeout_seconds=task_args.timeout,
                          scenes=[str(p) for p in scenes]))
    if not tasks:
        parser.error("No tasks")
    args.timeout_config_file = str(dataset_file(args.eval_root, "eval_timeouts.json"))
    return args, tasks


def preflight(tasks, output):
    import mujoco
    rows = []
    for task in tasks:
        try:
            model = mujoco.MjModel.from_xml_path(task["scenes"][0])
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            checker = checker_for(task["task"])(model)
            criteria = checker.evaluate(data, 0.)
            if criteria["success"]:
                raise ValueError("Initial state already satisfies success")
            camera = configure_training_camera(model, data, task["scenes"][0], profile=task["profile"])
            rows.append(dict(task=task["task"], ok=True, ngeom=model.ngeom, camera=camera,
                             initial_criteria=criteria))
        except Exception as error:
            rows.append(dict(task=task["task"], ok=False, error=str(error)))
        print(f"PREFLIGHT {task['task']}: {'OK' if rows[-1]['ok'] else rows[-1]['error']}", flush=True)
        write_json(output / "checker_preflight.json", rows)
    errors = [r for r in rows if not r["ok"]]
    if errors:
        raise RuntimeError(f"{len(errors)} task checker/scene errors; see checker_preflight.json")
    return rows


def snapshot_scene_inputs(scenes, output, *, resume=False):
    """Record XML and referenced asset hashes before any policy runs."""
    pending = {str(Path(scene).resolve()) for scene in scenes}
    files = set()
    while pending:
        batch, pending = pending, set()
        for name in sorted(batch):
            if name in files:
                continue
            files.add(name)
            if Path(name).suffix.lower() == ".xml":
                pending.update(inspect_xml(Path(name)) - files)

    def digest(name):
        path = Path(name)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        return name, dict(bytes=path.stat().st_size, sha256=sha)

    with ThreadPoolExecutor(max_workers=8) as pool:
        snapshot = dict(files=dict(pool.map(digest, sorted(files))))
    path = output / "scene_input_hashes.json"
    if resume and path.exists():
        if json.loads(path.read_text())["files"] != snapshot["files"]:
            raise ValueError("Scene XML/assets changed since the original run")
    else:
        write_json(path, snapshot)
    return snapshot


def worker(index, gpu, port, args, jobs, messages):
    # EGL contexts, ZeroMQ sockets and SONIC history are local to this process.
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["LOCOMAN_RENDER_GPU"] = str(gpu)
    output = Path(args.output)
    log = (output / "workers" / f"worker_{index:02d}.log").open("a", buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    policy = None
    def timed_out(*_):
        raise TimeoutError("Episode wall-time watchdog expired")
    signal.signal(signal.SIGALRM, timed_out)
    try:
        sonic = SonicController(args.policy_dir, args.parameters, args.onnx_threads, args.initial_token)
        policy = (StandingPolicy(sonic.initial_token, 40) if args.smoke_test else
                  RemotePolicy("127.0.0.1", port, args.inference_timeout, args.exec_steps, args.checkpoint))
        write_json(output / "workers" / f"worker_{index:02d}_runtime.json", dict(
            gpu=gpu, pid=os.getpid(), sonic=sonic.metadata(),
            server_metadata=getattr(policy, "metadata", {})))
        messages.put(dict(event="ready", worker=index, gpu=gpu))
        while True:
            job = jobs.get()
            if job is None:
                break
            name, scene = job["task"], Path(job["scene"])
            destination = output / name / scene.parent.name
            destination.mkdir(parents=True, exist_ok=True)
            messages.put(dict(event="started", worker=index, task=name, scene_id=scene.parent.name, job=job))
            trial_args = copy.copy(args)
            trial_args.timeout = job["timeout_seconds"]
            trial_args.language = job["profile"]["prompt"]
            # Reserving 100000 seeds/episode prevents overlap between chunks.
            seed = args.seed + (task_index(name)*100 + int(scene.parent.name.split('_')[1])) * 100000
            if not args.smoke_test:
                policy.episode_seed = seed
            attempts = []
            for retry in range(args.retries+1):
                existing = list(destination.glob("attempt_*"))
                attempt = destination / f"attempt_{len(existing):02d}"
                signal.alarm(max(240, int(trial_args.timeout*40)))
                try:
                    result = episode(scene, attempt, trial_args, sonic, policy,
                                     ObservationBuilder(trial_args.language, args.camera_key), checker_for(name),
                                     camera_setup=partial(configure_training_camera, profile=job["profile"]))
                finally:
                    signal.alarm(0)
                attempts.append(dict(directory=str(attempt.relative_to(output)), status=result["status"],
                                     error=result.get("error"), wall_seconds=result.get("evaluation_wall_seconds")))
                result.update(task=name, scene_id=scene.parent.name, gpu=gpu, worker=index,
                              episode_seed=seed, policy="gr00t_n17_sonic", inference_hz=args.inference_hz,
                              rtc_enabled=False, inference_advances_physics=False,
                              attempt_directory=str(attempt.relative_to(output)), attempts=attempts,
                              automatic_scoring=True, checkpoint=str(args.checkpoint) if args.checkpoint is not None else None, language=trial_args.language)
                write_json(destination / "result.json", result)
                if result["status"] != "error":
                    break
            messages.put(dict(event="result", worker=index, result=result))
    except BaseException as error:
        traceback.print_exc()
        messages.put(dict(event="worker_error", worker=index, error=str(error)))
    finally:
        if policy is not None:
            policy.close()
        log.close()


FIELDS = ("task", "timeout_seconds", "planned", "completed", "successes", "failures",
          "infrastructure_errors", "valid_trials", "success_rate", "success_rate_planned", "mean_success_seconds",
          *SCORE_FIELDS)


def save_report(output, tasks, results, *, finished=False, smoke_test=False):
    rows = []
    for task in tasks:
        name = task["task"]
        episodes = [r for (t, s), r in results.items() if t == name]
        valid = [r for r in episodes if r.get("valid_trial") and not smoke_test]
        successes = [r for r in valid if r["status"] == "success"]
        planned = len(task["scenes"])
        row = dict(task=name, timeout_seconds=task["timeout_seconds"], planned=planned, completed=len(episodes),
            successes=len(successes), failures=sum(r["status"]=="fail" for r in valid),
            infrastructure_errors=sum(r["status"]=="error" for r in episodes), valid_trials=len(valid),
            success_rate=len(successes)/len(valid) if valid else None,
            success_rate_planned=len(successes)/planned if not smoke_test else None,
            mean_success_seconds=sum(r["sim_seconds"] for r in successes)/len(successes) if successes else None)
        row.update(progress_summary(valid))
        rows.append(row)
    total = {key: sum(row[key] for row in rows) for key in
             ("planned", "completed", "successes", "failures", "infrastructure_errors", "valid_trials")}
    total.update(task="TOTAL", timeout_seconds=None, mean_success_seconds=None,
                 success_rate=total["successes"]/total["valid_trials"] if total["valid_trials"] else None,
                 success_rate_planned=total["successes"]/total["planned"] if not smoke_test else None)
    total.update(progress_summary([] if smoke_test else results.values()))
    complete = total["completed"] == total["planned"]
    report = dict(finished=finished, batch_complete=complete, smoke_test=smoke_test, tasks=rows, total=total,
                  denominator="success_rate = successes / valid_trials; success_rate_planned = successes / all planned trials",
                  score_denominator="Milestone means use scored_trials only, excluding infrastructure errors. Completion is the mean of each trial's score/max_score; each step rate uses trials containing that step.",
                  updated_at=datetime.now().isoformat())
    write_json(output / "summary.json", report)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader(); writer.writerows(rows+[total])
    temporary = output / "summary.csv.tmp"
    temporary.write_text(buffer.getvalue()); temporary.replace(output / "summary.csv")
    lines = ["| 任务 | 超时(s) | 已完成 | 成功 | 失败 | 运行错误 | 成功率(有效场次) | 平均步骤分 | 步骤完成率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows+[total]:
        rate = "—" if r["success_rate"] is None else f"{r['success_rate']:.1%}"
        score = "—" if not r["scored_trials"] or r["max_score"] is None else f"{r['mean_score']:.2f}/{r['max_score']}"
        completion = "—" if not r["scored_trials"] else f"{r['mean_completion']:.1%}"
        lines.append(f"| {r['task']} | {r['timeout_seconds'] or '—'} | {r['completed']}/{r['planned']} | {r['successes']} | {r['failures']} | {r['infrastructure_errors']} | {rate} | {score} | {completion} |")
    (output / "metrics.txt").write_text("\n".join(lines)+"\n")
    return report


def main(argv=None):
    args, tasks = plan(argv)
    if args.dry_run:
        print(json.dumps(dict(tasks=[dict(task=t["task"], scenes=len(t["scenes"]), timeout=t["timeout_seconds"],
                           prompt=t["profile"]["prompt"], pitch=t["profile"]["camera"]["camera_config"]["pitch_degrees"]) for t in tasks],
                           checkpoint=str(args.checkpoint) if args.checkpoint is not None else None, planned=sum(len(t["scenes"]) for t in tasks), gpus=args.gpus,
                           workers=len(args.gpus)*args.workers_per_gpu, inference_hz=args.inference_hz), indent=2))
        return 0
    args.output = (args.output or PACKAGE / "results/sonc11" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    output = args.output
    output.mkdir(parents=True, exist_ok=args.resume)
    (output / "workers").mkdir(exist_ok=True)
    sources = [PACKAGE/name for name in ("parallel_eval.py", "task_goals.py", "relaxed_goals.py", "asset_regions.py", "scoring.py",
               "assets.py", "serve.py", "server.py", "checkpoint.py", "policy.py", "run.py")]
    sources += [ROOT/"eval/sync_eval_mujoco/dataset_timeouts.py", ROOT/"eval/sync_eval_mujoco/loop.py", ROOT/"eval/sync_eval_mujoco/run.py",
                ROOT/"eval/sync_eval_mujoco/physics.py", ROOT/"eval/sync_eval_mujoco/sonic.py", ROOT/"eval/sync_eval_mujoco/render.py",
               ROOT/"eval/sync_eval_mujoco/dataset.py", ROOT/"eval/sync_eval_mujoco/task_ids.py", args.eval_root / "task_profiles.json",
                args.eval_root / "task_language_annotations.txt", *sorted((ROOT/"eval/sync_eval_mujoco/tasks").glob("*.py"))]
    if args.timeout_config_file:
        sources.append(Path(args.timeout_config_file))
    criteria_version = CRITERIA_VERSION
    signature = dict(checkpoint=str(args.checkpoint) if args.checkpoint is not None else None, inference_hz=args.inference_hz, initial_pose=args.initial_pose,
                     settle_seconds=args.settle_seconds, physics_dt=args.physics_dt, success_hold=args.success_hold,
                     criteria_version=criteria_version, position_tolerance=args.position_tolerance,
                     max_object_speed=args.max_object_speed,
                     seed=args.seed, tasks=tasks, source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    if args.resume:
        if json.loads((output/"signature.json").read_text()) != signature:
            raise ValueError("Resume configuration/source differs from the original run")
    else:
        write_json(output / "signature.json", signature)
        write_json(output / "config.json", {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    results = {}
    jobs_list = []
    for task in tasks:
        (output / task["task"]).mkdir(parents=True, exist_ok=True)
        write_json(output / task["task"] / "config.json", task)
        for scene in task["scenes"]:
            scene_id = Path(scene).parent.name
            path = output / task["task"] / scene_id / "result.json"
            if args.resume and path.exists():
                r = json.loads(path.read_text())
                if r["status"] in ("success", "fail"):
                    results[task["task"], scene_id] = r
                    continue
            jobs_list.append(dict(task=task["task"], scene=scene, timeout_seconds=task["timeout_seconds"], profile=task["profile"]))
    save_report(output, tasks, results, smoke_test=args.smoke_test)
    servers, processes = [], []
    jobs = messages = None
    interrupted, error = False, None
    try:
        wait_for_extraction(args.wait_assets)
        all_scenes = [Path(p) for task in tasks for p in task["scenes"]]
        assets = verify_assets(all_scenes, eval_root=args.eval_root)
        write_json(output / "assets.json", assets)
        if not assets["ready"]:
            raise RuntimeError("Invalid scene assets; see assets.json")
        snapshot_scene_inputs(all_scenes, output, resume=args.resume)
        preflight(tasks, output)
        if args.preflight_only:
            return 0
        if not args.smoke_test:
            prepare(args.checkpoint, args.cosmos)  # Complete the shared view before 8 concurrent readers.
            for index, gpu in enumerate(args.gpus):
                server_args = copy.copy(args)
                server_args.device, server_args.server_port = "cuda:0", args.base_port+index
                directory = output / f"gpu_{gpu}"
                directory.mkdir(exist_ok=True)
                servers.append(ManagedServer(server_args, directory))
            with ThreadPoolExecutor(max_workers=len(servers)) as pool:
                for future in as_completed([pool.submit(s.start, gpu) for s, gpu in zip(servers, args.gpus)]):
                    future.result()
        context = mp.get_context("spawn")
        jobs, messages = context.Queue(), context.Queue()
        # Mix tasks to avoid a single expensive scene family occupying all CPUs.
        jobs_list.sort(key=lambda j:(int(Path(j["scene"]).parent.name.split('_')[1]), -j["timeout_seconds"], j["task"]))
        for job in jobs_list:
            jobs.put(job)
        count = len(args.gpus)*args.workers_per_gpu
        for _ in range(count):
            jobs.put(None)
        for index in range(count):
            slot = index % len(args.gpus)
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.gpus[slot])
            os.environ["OMP_NUM_THREADS"] = "1"
            p = context.Process(target=worker, args=(index,args.gpus[slot],args.base_port+slot,args,jobs,messages))
            p.start(); processes.append(p)
        current, worker_errors = {}, []
        last_report = 0.
        expected = sum(len(t["scenes"]) for t in tasks)
        while len(results) < expected:
            try:
                message = messages.get(timeout=5)
            except queue.Empty:
                if not any(p.is_alive() for p in processes):
                    raise RuntimeError(f"All workers exited with {len(results)}/{expected} completed; {worker_errors}")
                message = None
            if message:
                event, index = message["event"], message["worker"]
                if event == "started":
                    current[index] = dict(task=message["task"], scene=message["scene_id"], started_at=datetime.now().isoformat())
                elif event == "result":
                    r=message["result"]
                    results[r["task"], r["scene_id"]] = r
                    current.pop(index,None)
                    task = next(t for t in tasks if t["task"] == r["task"])
                    episodes = [v for (t,s),v in results.items() if t == r["task"]]
                    save_summary(output/r["task"],build_summary(episodes,len(task["scenes"]),smoke_test=args.smoke_test))
                    print(f"[{len(results)}/{expected}] GPU {r['gpu']} {r['task']}/{r['scene_id']}: {r['status']} {r['reason']} ({r.get('sim_seconds',0):.2f}s)",flush=True)
                elif event == "worker_error":
                    worker_errors.append(message)
                    raise RuntimeError(f"Worker {index} failed: {message['error']}")
            if time.monotonic()-last_report >= 15:
                report = save_report(output,tasks,results,smoke_test=args.smoke_test)
                write_json(output/"progress.json",dict(active_workers=current,worker_errors=worker_errors,total=report["total"]))
                print(f"PROGRESS {len(results)}/{expected}; active={len(current)}; successes={report['total']['successes']}",flush=True)
                last_report=time.monotonic()
        for p in processes:
            p.join(timeout=10)
    except KeyboardInterrupt:
        interrupted = True
        write_json(output/"interrupted.json",dict(completed=len(results)))
    except Exception as exc:
        error=str(exc)
        write_json(output/"error.json",dict(error=error))
        (output/"error.log").write_text(traceback.format_exc())
        print(traceback.format_exc(),file=sys.stderr,flush=True)
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.kill(); p.join(timeout=3)
        for server in servers:
            server.close()
        # On interruption, the job feeder still has unconsumed scenes. Do not
        # let multiprocessing's exit hook wait forever on its full pipe.
        for channel in (jobs, messages):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()
        report=save_report(output,tasks,results,finished=not interrupted and error is None and not args.preflight_only,smoke_test=args.smoke_test)
        print(f"Report: {output/'summary.csv'}; {report['total']}",flush=True)
    return 130 if interrupted else 2 if error or report["total"]["infrastructure_errors"] else 0


if __name__ == "__main__":
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
