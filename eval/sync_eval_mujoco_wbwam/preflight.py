"""CPU-only task mapping, initial scoring, training-camera and XML validation."""
import argparse
import json
import multiprocessing
import os
os.environ["MUJOCO_GL"] = "disable"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import traceback

from .batch import plan
from .deployment import hashes, source_paths, configure_training_camera
from .progress import checker_for
from eval.sync_eval_mujoco_gr00t.scoring import checker_for as groot_checker
from eval.sync_eval_mujoco.physics import integer_steps
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.run import episode_physics, warmup
from eval.sync_eval_mujoco.sonic import SonicController


def check(item):
    import numpy as np
    args, scene = item
    variant, name = args.variant, args.task_name
    try:
        sonic = SonicController.for_evaluation(args)
        physics = episode_physics(scene, sonic, args)
        model, data = physics.model, physics.data
        steps = integer_steps(args.settle_seconds, args.control_dt, "settle-seconds")
        stance = warmup(physics, sonic, args, steps)
        saved = data.qpos.copy()
        camera = configure_training_camera(model, data, Path(scene), profile=args.training_profile)
        assert np.array_equal(saved, data.qpos)
        checker = checker_for(variant, name)(model)
        baseline = groot_checker(name)(model)
        initial = checker.evaluate(data, 0.)
        reference = baseline.evaluate(data, 0.)
        assert initial["success"] == reference["success"], "Full goal differs from current GR00T criteria"
        initial_reference_score = reference.get("normalized_score", reference.get("score", float(reference["success"])))
        assert initial["score"] == initial_reference_score, f"Unearned initial partial score: {initial['score']}"
        for elapsed in (.02, .1, .2):
            repeated = checker.evaluate(data, elapsed)
            assert repeated["score"] == initial["score"], "Static initial state accumulates reward"
        return dict(variant=variant, task=name, scene=scene, passed=True,
                    initial_goal_satisfied=initial["success"],
                    initial_progress_score=initial["score"],
                    atomic_steps=initial["total_atomic_steps"], camera=camera, warmup_steps=steps, **stance)
    except Exception:
        return dict(variant=variant, task=name, scene=scene, passed=False, error=traceback.format_exc())


def main(argv=None, *, variant="sonic_1_1"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--all-scenes", action="store_true", help="Compile/score all planned scenes instead of one per task")
    args = parser.parse_args(argv)
    planned, jobs, scene_hashes = [], [], {}
    for variant in (variant,):
        _, tasks = plan(["--dry-run"], variant=variant)
        for task, scenes in tasks:
            assert len(scenes) == 20
            assert [p.parent.name for p in scenes] == [f"scene_{i:02}" for i in range(20)]
            scene_hashes.update(hashes(scenes))
            planned.append(dict(variant=variant, task=task.task_name, prompt=task.language,
                                timeout=task.timeout, scenes=list(map(str, scenes))))
            for scene in scenes if args.all_scenes else scenes[:1]:
                jobs.append((task, str(scene)))
    results = []
    source_sha256 = hashes(source_paths())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    progress_path = args.output.with_suffix(".jsonl")
    progress = progress_path.open("w")
    with multiprocessing.get_context("spawn").Pool(processes=args.workers, maxtasksperchild=15) as pool:
        for result in pool.imap_unordered(check, jobs, chunksize=1):
            results.append(result)
            progress.write(json.dumps(result, ensure_ascii=False)+"\n")
            progress.flush()
            if not result["passed"] or len(results) % 10 == 0:
                print(f"PREFLIGHT {len(results)}/{len(jobs)}: {result['variant']}/{result['task']} "
                      f"{'PASS' if result['passed'] else result['error']}", flush=True)
    progress.close()
    failed = [r for r in results if not r["passed"]]
    write_json(args.output, dict(passed=not failed, planned_tasks=len(planned),
               planned_trials=sum(len(t["scenes"]) for t in planned), checked_scenes=len(results),
               failures=len(failed), plans=planned, results=results,
               initial_goal_scenes=[r["scene"] for r in results if r.get("initial_goal_satisfied")],
               initial_progress_scenes=[r["scene"] for r in results if r.get("initial_progress_score", 0) > 0],
               scene_sha256=scene_hashes, source_sha256=source_sha256))
    print(f"Preflight: {len(results)-len(failed)}/{len(results)} passed; {args.output}", flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
