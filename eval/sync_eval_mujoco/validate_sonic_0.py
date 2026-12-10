"""Check SONIC 0 scenes, referenced assets, camera calibration and initial scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco

from .dataset import configure_training_camera, profiles, task_directory
from .dataset_timeouts import load_task_timeouts
from .paths import DEFAULT_EVAL_ROOT
from .task_ids import task_source
from .recording import write_json
from .tasks.sonic_0 import EVENT_TASKS, SCORING_REVISION, checker_for
from eval.sync_eval_mujoco_gr00t.assets import verify_assets


def scene_list(root):
    mapping = profiles(root)
    legacy = root.name == "sonic_0"
    tasks = {name for name in mapping if legacy or task_source(name)[0] == "sonic_0"}
    deadlines = load_task_timeouts(root, "sonic_0" if legacy else "sonic_1_1")
    if not tasks or deadlines is None or mapping.keys() != deadlines["seconds"].keys():
        raise ValueError("SONIC 0 profiles and deadlines must identify the same tasks")
    if legacy and tasks != {f"task{number}" for number in EVENT_TASKS}:
        raise ValueError("Incomplete SONIC 0 release")
    scenes = []
    for name in sorted(tasks, key=lambda name: task_source(name)[1]):
        checker_for(task_source(name)[1])
        directory = task_directory(root, name)
        expected = [directory / f"scene_{i:02d}/scene_43dof.xml" for i in range(20)]
        if set(directory.glob("scene_*/scene_43dof.xml")) != set(expected):
            raise ValueError(f"Unexpected scene list for {name}")
        scenes.extend(expected)
    return scenes


def check_scene(scene, *, root=DEFAULT_EVAL_ROOT):
    directory = scene.parent.parent
    mapping = profiles(root)
    task = directory.relative_to(root).as_posix()
    if task not in mapping:
        task = directory.name
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = configure_training_camera(model, data, scene, profile=mapping[task])
    checker = checker_for(task_source(task)[1])(model)
    for elapsed in (0., 10.):
        result = checker.evaluate(data, elapsed)
        if result["success"] or result["score"] != 0 or result["required_hold_seconds"] != 0:
            raise ValueError(f"Unexpected initial score for {scene}: {result}")
    for stage in checker.stages:
        for predicate in stage:
            _, details = predicate.evaluate(data, 0.)
            json.dumps(details, allow_nan=False)
    return dict(task=task, scene=scene.parent.name, initial_score=result["score"], scoring_revision=result["scoring_revision"],
                camera_sha256=camera["calibration_sha256"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--all-scenes", action="store_true", help="Compile and score all 20 scenes per task")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Write per-scene results to this JSON file")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.eval_root.resolve()
    scenes = scene_list(root)
    assets = verify_assets(scenes, eval_root=root)
    if not assets["ready"]:
        raise ValueError(f"Invalid SONIC 0 assets: {assets['errors']}")
    selected = scenes if args.all_scenes else [p for p in scenes if p.parent.name == "scene_00"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(check_scene, root=root), selected))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(variant="sonic_0", scoring_revision=SCORING_REVISION,
                                     assets=assets, checked_scenes=results))
    print(f"SONIC 0: {len({p.parent.parent for p in scenes})} tasks, {len(scenes)} scenes, {assets['assets']} verified assets, "
          f"{len(results)} scenes loaded and scored at reset")


if __name__ == "__main__":
    main()
