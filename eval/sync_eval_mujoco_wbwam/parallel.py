"""One persistent WBWAM server per GPU, with independent simulation threads.

GPU processes isolate CUDA/EGL state. Each thread owns its MuJoCo model, SONIC
history and WebSocket connection. The coordinator alone writes the aggregate reports.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from eval.sync_eval_mujoco import gs_bindings
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.report import batch_directory
from eval.sync_eval_mujoco.server import set_parent_death_signal


def pack(args):
    return {k: {"__path__": str(v)} if isinstance(v, Path) else v for k, v in vars(args).items()}


def unpack(value):
    return argparse.Namespace(**{k: Path(v["__path__"]) if isinstance(v, dict) and "__path__" in v else v
                                 for k, v in value.items()})


def shards(tasks, count):
    bins, loads = [[] for _ in range(count)], [0.] * count
    # Longest tasks first; whole task ownership avoids report write races.
    for args, scenes in sorted(tasks, key=lambda t: t[0].timeout * len(t[1]), reverse=True):
        index = min(range(count), key=lambda i: loads[i])
        bins[index].append((args, scenes))
        loads[index] += args.timeout * len(scenes)
    return bins


def worker(config_path):
    cfg = json.loads(Path(config_path).read_text())
    run = importlib.import_module(cfg["package"] + ".run")
    args, output = unpack(cfg["arguments"]), Path(cfg["output"])
    server = None
    try:
        if not args.smoke_test:
            server = run.ManagedServer(args, output)
            server.start()

        def evaluate(item):
            task_args = unpack(item)
            task_args.server_port = args.server_port
            sonic = run.SonicController.for_evaluation(task_args)
            host = "127.0.0.1" if args.server_host == "0.0.0.0" else args.server_host
            policy = (run.StandingPolicy(sonic.initial_token, 40) if task_args.smoke_test else
                      run.RemotePolicy(host, args.server_port, args.inference_timeout,
                                       args.exec_steps, args.checkpoint))
            try:
                code = run.main(task_args, shared_runtime=(sonic, policy))
                write_json(task_args.output / "exit.json", {"code": code})
                return code
            finally:
                policy.close()

        with ThreadPoolExecutor(max_workers=cfg["threads"], thread_name_prefix="simulation") as pool:
            codes = list(pool.map(evaluate, cfg["tasks"]))
        return max(codes, default=0)
    except BaseException:
        (output / "worker_error.log").write_text(traceback.format_exc())
        raise
    finally:
        if server is not None:
            server.close()


def execute(args, tasks, package):
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if (not gpus and not args.dry_run) or len(gpus) != len(set(gpus)) or args.workers_per_gpu < 1:
        raise ValueError("Use unique GPU IDs and positive --workers-per-gpu")
    if args.external_server:
        raise ValueError("Parallel mode manages its own per-GPU servers")
    print(f"Parallel: {len(tasks)} tasks / {sum(len(s) for _, s in tasks)} scenes; "
          f"GPUs={gpus}, simulation threads/GPU={args.workers_per_gpu}", flush=True)
    print(f"Checkpoint: {args.checkpoint or '未指定'}", flush=True)
    for a, s in tasks:
        print(f"  {a.task_name}: {len(s)} scenes, timeout={a.timeout:g}s, {a.inference_hz:g}Hz", flush=True)
        if gs_bindings.enabled() and args.dry_run:
            print("    GS " + ", ".join(f"{k}={v}" for k, v in gs_bindings.scene_ids(a.training_profile).items()))
    if args.dry_run:
        return 0
    paths = importlib.import_module(package + ".paths")
    from .metrics import parallel_report as reporter
    output = (args.output or paths.PACKAGE / "results/all" / batch_directory(args.checkpoint, args.smoke_test)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    if gs_bindings.enabled():
        gs_bindings.write_plan(output, ((a.task_name, a.training_profile) for a, _ in tasks))
    write_json(output / "config.json", dict(arguments=pack(args), package=package,
               tasks=[dict(task=a.task_name, timeout_seconds=a.timeout, prompt=a.language,
                           scenes=[str(p) for p in s],
                           **({"gs_scenes": gs_bindings.scene_ids(a.training_profile)} if gs_bindings.enabled() else {}))
                      for a, s in tasks]))
    processes, errors = [], {}
    code = 0
    try:
        for index, (gpu, assigned) in enumerate(zip(gpus, shards(tasks, len(gpus)))):
            if not assigned:
                continue
            directory = output / "workers" / f"gpu_{gpu}"
            directory.mkdir(parents=True)
            worker_args = copy.deepcopy(args)
            worker_args.server_port = args.server_port + index if args.server_port else 0
            worker_args.device = "cuda:0"
            prepared = []
            for a, _ in assigned:
                a = copy.deepcopy(a)
                a.server_port = worker_args.server_port
                a.output = output / a.task_name
                prepared.append(pack(a))
            config = directory / "worker.json"
            write_json(config, dict(package=package, arguments=pack(worker_args), tasks=prepared,
                                   threads=args.workers_per_gpu, output=str(directory)))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, LOCOMAN_RENDER_GPU=gpu, OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", LP_NUM_THREADS="2",
                       PYTHONUNBUFFERED="1", WBWAM_OWNER_PID=str(os.getpid()))
            render_info = json.loads(env.get("LOCOMAN_RENDER_INFO", "{}"))
            if render_info.get("software_rendering", False):
                env.pop("MUJOCO_EGL_DEVICE_ID", None)
            elif render_info.get("backend") == "egl":
                env["MUJOCO_EGL_DEVICE_ID"] = gpu
            log = (directory / "worker.log").open("w")
            proc = subprocess.Popen([sys.executable, "-m", "eval.sync_eval_mujoco_wbwam.parallel",
                                     "--worker-config", str(config)], cwd=paths.ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
            processes.append((gpu, proc, directory))
        write_json(output / "processes.json", {g: p.pid for g, p, _ in processes})
        last = None
        while True:
            running = False
            for g, p, d in processes:
                status = p.poll()
                if status is None:
                    running = True
                elif status and g not in errors:
                    log = d / "worker.log"
                    detail = d / "worker_error.log"
                    lines = detail.read_text(errors="replace").rstrip().splitlines() if detail.is_file() else []
                    reason = lines[-1] if lines else f"worker exited with code {status}"
                    errors[g] = dict(exit_code=status, log=str(log), reason=reason)
                    print(f"GPU {g}: {reason} (see {log})", file=sys.stderr, flush=True)
            total = reporter(output, tasks, finished=not running, worker_errors=errors)
            key = total["completed"], total["successes"], total["infrastructure_errors"]
            if key != last:
                print(f"PROGRESS completed={total['completed']}/{total['planned']} "
                      f"success={total['successes']}/{total['valid_trials']} errors={total['infrastructure_errors']}", flush=True)
                last = key
            if not running:
                break
            time.sleep(10)
        code = 2 if errors or total["infrastructure_errors"] or not total["batch_complete"] else 0
    except KeyboardInterrupt:
        code = 130
    finally:
        for _, p, _ in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for _, p, _ in processes:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        total = reporter(output, tasks, finished=code != 130, worker_errors=errors)
        print((output / "metrics.txt").read_text(), flush=True)
        print(f"Report: {output / 'report.md'}", flush=True)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-config", type=Path)
    arguments, remaining = parser.parse_known_args()
    if arguments.worker_config:
        # SIGTERM must stop simulation threads too, even during a blocking policy or render call.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        set_parent_death_signal(os.environ.get("WBWAM_OWNER_PID"), signal.SIGKILL)
        raise SystemExit(worker(arguments.worker_config))
    parser.error("--worker-config is required")
