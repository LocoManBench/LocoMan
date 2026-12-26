"""Dataset identity, policy cadence and state order are part of the evaluation contract."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from eval.sync_eval_mujoco.dataset import (
    HOURGLASS_EVAL_PROMPT, HOURGLASS_TRAINING_PROMPT, evaluation_profile, profiles, task_directory,
)
from eval.sync_eval_mujoco.gpus import visible_gpus
from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT, ROOT
from eval.sync_eval_mujoco.task_ids import normalize_task, resolve_task, task_index
from eval.sync_eval_mujoco.validate_sonic_0 import scene_list
from eval.sync_eval_mujoco_gr00t.parallel_eval import plan as groot_plan
from eval.sync_eval_mujoco_gr00t.policy import ObservationBuilder as GrootObservation
from eval.sync_eval_mujoco_gr00t.run import parse_args as groot_args_for_run
from eval.sync_eval_mujoco_wbwam.batch import plan as wbwam_plan
from eval.sync_eval_mujoco_wbwam.checkpoint import text_cache_path
from eval.sync_eval_mujoco_wbwam.paths import TEXT_CACHE
from eval.sync_eval_mujoco_wbwam.policy import ObservationBuilder
from eval.sync_eval_mujoco_wbwam.run import parse_args as wbwam_args_for_run
from eval.sync_eval_mujoco_wbwam.protocol import wire_observation, validate_action


@pytest.mark.parametrize("model", ["gr00t", "wbwam"])
def test_evaluation_entry_points(model):
    package = ROOT / f"eval/sync_eval_mujoco_{model}"
    entry = package / "run.sh"
    assert set(package.glob("*.sh")) == {entry, package / "run_gs.sh"}
    names = ["Bimanual-Coordination/task1", "Upper-Body-Manipulation/task1"]
    plan = subprocess.run(["bash", str(entry), "--dry-run", "--tasks", *names],
                          env={**os.environ, "SYNC_EVAL_PYTHON": sys.executable},
                          capture_output=True, text=True, check=True)
    assert all(name in plan.stdout for name in names)


@pytest.mark.parametrize("model,variable", [("gr00t", "GROOT_CHECKPOINT"), ("wbwam", "WBWAM_CHECKPOINT")])
def test_checkpoint_selection_in_public_launchers(model, variable, tmp_path):
    entry = ROOT / f"eval/sync_eval_mujoco_{model}/run.sh"
    requested = str(tmp_path / "selected checkpoint")
    env_path = str(tmp_path / "environment checkpoint")
    env = {**os.environ, variable: env_path, "SYNC_EVAL_PYTHON": sys.executable}
    preview = ["bash", str(entry), "all", "--dry-run", "--tasks", "Upper-Body-Manipulation/task1"]
    for options, expected in [([], env_path), (["--checkpoint", requested], requested)]:
        output = subprocess.check_output([*preview, *options], env=env, text=True)
        if model == "gr00t":
            assert json.loads(output)["checkpoint"] == expected
        else:
            assert f"Checkpoint: {expected}" in output.splitlines()


@pytest.mark.parametrize("model", ["gr00t", "wbwam"])
def test_managed_evaluation_requires_checkpoint(model):
    from importlib import import_module

    run = import_module(f"eval.sync_eval_mujoco_{model}.run")
    parser = run.argument_parser()
    parser.set_defaults(checkpoint=None)
    with pytest.raises(SystemExit) as error:
        run.parse_args([], parser=parser)
    assert error.value.code == 2
    assert run.parse_args(["--smoke-test"], parser=parser).checkpoint is None


@pytest.mark.parametrize(("single", "batch"), [(groot_args_for_run, groot_plan), (wbwam_args_for_run, wbwam_plan)])
def test_dataset_stance_and_warmup_defaults(single, batch):
    for args in (single(["--smoke-test"]), batch(["--dry-run", "--tasks", "Upper-Body-Manipulation/task2"])[0]):
        assert args.initial_pose == "dataset"
        assert args.settle_seconds == .4
    legacy = single(["--smoke-test", "--initial-pose", "xml", "--settle-seconds", "0"])
    assert legacy.initial_pose == "xml" and legacy.settle_seconds == 0.


def write_hourglass_dataset(tmp_path, baseline, prompt):
    task = "Whole-Body-Coordination/task2"
    scene = tmp_path / task / "scene_00"
    scene.mkdir(parents=True)
    (scene / "scene_43dof.xml").touch()
    profile = dict(prompt=prompt, camera_file="camera.json", source_collection="sonic_0", source_task="task22")
    (tmp_path / "task_profiles.json").write_text(json.dumps({task: profile}))
    (tmp_path / "task_language_annotations.txt").write_text(f"{task}: {prompt}\n")
    (tmp_path / "camera.json").write_text("{}")
    config = dict(format_version=1, unit="simulation_seconds", sonic_1_1={task: baseline})
    (tmp_path / "eval_timeouts.json").write_text(json.dumps(config))
    return task


@pytest.mark.parametrize("single", [groot_args_for_run, wbwam_args_for_run], ids=["gr00t", "wbwam"])
@pytest.mark.parametrize("baseline,limit", [(22, 44), (40, 80)])
def test_per_attempt_timeout_and_debug_override(single, baseline, limit, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCOMAN_GS_ROOT", raising=False)
    task = write_hourglass_dataset(tmp_path, baseline, "test")

    options = ["--smoke-test", "--eval-root", str(tmp_path), "--task", task]
    args = single(options)
    assert args.language == "test"
    assert args.timeout == args.training_profile["timeout_seconds"] == limit
    assert single([*options, "--timeout", "0.4"]).timeout == .4


def test_hourglass_eval_instruction_for_both_policies(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCOMAN_GS_ROOT", raising=False)
    original = "Pick up the hourglass from the workbench, then put it in the bottom drawer."
    task = write_hourglass_dataset(tmp_path, 22, original)
    profile = profiles(tmp_path)[task]
    assert profile["training_prompt"] == original == HOURGLASS_TRAINING_PROMPT
    assert profile["prompt"] == HOURGLASS_EVAL_PROMPT
    assert profile["prompt"].endswith("then close the drawer.")
    assert evaluation_profile(task, profile) == profile
    assert evaluation_profile("task22", {"prompt": original})["prompt"] == original
    assert (tmp_path / "task_language_annotations.txt").read_text() == f"{task}: {original}\n"
    options = ["--eval-root", str(tmp_path), "--num-scenes", "1"]
    for single in (groot_args_for_run, wbwam_args_for_run):
        args = single([*options, "--smoke-test", "--task", task])
        assert args.language == args.training_profile["prompt"] == HOURGLASS_EVAL_PROMPT
    plan = [*options, "--dry-run", "--tasks", task]
    assert groot_plan(plan)[1][0]["profile"]["prompt"] == HOURGLASS_EVAL_PROMPT
    assert wbwam_plan(plan)[1][0][0].language == HOURGLASS_EVAL_PROMPT
    assert text_cache_path(TEXT_CACHE, HOURGLASS_EVAL_PROMPT).is_file()


def test_hourglass_correction_still_checks_source_annotations(tmp_path):
    task = write_hourglass_dataset(tmp_path, 22, HOURGLASS_TRAINING_PROMPT)
    (tmp_path / "task_language_annotations.txt").write_text(f"{task}: {HOURGLASS_EVAL_PROMPT}\n")
    with pytest.raises(ValueError, match="prompt differs"):
        profiles(tmp_path)


def test_dataset_stance_preserves_layout_and_warms_up_under_sonic():
    import mujoco
    from scipy.spatial.transform import Rotation
    from eval.sync_eval_mujoco.paths import dataset_standing_pose
    from eval.sync_eval_mujoco.run import episode_physics, warmup
    from eval.sync_eval_mujoco.sonic import BODY_JOINTS, SonicController

    args = groot_args_for_run(["--smoke-test"])
    scene = task_directory(DEFAULT_EVAL_ROOT, args.task) / "scene_00/scene_43dof.xml"
    sonic = SonicController.for_evaluation(args)
    physics = episode_physics(scene, sonic, args)
    original = mujoco.MjData(physics.model).qpos.copy()
    root = physics.root_q
    changed = np.r_[physics.qadr, root+2:root+7]
    np.testing.assert_array_equal(np.delete(physics.data.qpos, changed), np.delete(original, changed))
    def yaw(qpos):
        return Rotation.from_quat(qpos[root+3:root+7], scalar_first=True).as_euler("xyz")[2]
    assert yaw(original) == pytest.approx(yaw(physics.data.qpos))
    pose = dataset_standing_pose()["settled"]
    np.testing.assert_allclose(physics.state()["body_q"], [pose["joints"][n] for n in BODY_JOINTS])
    result = warmup(physics, sonic, args, 20)
    assert result["feet_on_floor_after_warmup"] == [True, True]
    assert physics.control_steps == 20 and physics.data.time == pytest.approx(.4)
    assert np.linalg.norm(physics.state()["body_dq"]) > 0


def test_both_plans_use_all_annotated_scenes_and_deadlines():
    root = DEFAULT_EVAL_ROOT
    assert root == ROOT / "data/eval_tasks_six_categories"
    deadlines = json.loads((root / "eval_timeouts.json").read_text())["sonic_1_1"]
    groot_args, groot = groot_plan(["--dry-run"])
    wbwam_args, wbwam = wbwam_plan(["--dry-run"])
    assert (groot_args.exec_steps, wbwam_args.exec_steps) == (5, 10)
    assert groot_args.gpus == [int(g) for g in wbwam_args.gpus.split(",") if g] == visible_gpus()
    assert wbwam_args.server_port == 0
    assert len(groot) == len(wbwam) == len(deadlines) == 36
    assert [entry["task"] for entry in groot] == sorted(deadlines)
    groups = json.loads((root / "task_manifest.json").read_text())["categories"]
    assert set(groups) == {p.name for p in root.iterdir() if p.is_dir()} == {
        "Upper-Body-Manipulation", "Lower-Body-Control", "Long-Horizon-Execution",
        "Bimanual-Coordination", "Whole-Body-Coordination", "Postural-Adaptation",
    }
    leaves = {f"task{i}" for i in range(1, 7)}
    assert all(set(group) == leaves for group in groups.values())
    assert {f"{category}/{task}" for category in groups for task in leaves} == set(deadlines)
    for category, group in groups.items():
        for dataset in (root, ROOT / "data/raw_trajectories"):
            assert {p.name for p in (dataset / category).iterdir() if p.is_dir()} == leaves
        for local, entry in group.items():
            name = f"{category}/{local}"
            assert resolve_task(entry["original_task"], deadlines) == name
            assert task_index(name) == task_index(entry["original_task"])
    assert len({task_index(name) for name in deadlines}) == 36
    assert normalize_task("sonic_0_task3") == "sonic_0_task03"
    for gr, (wb, scenes) in zip(groot, wbwam):
        assert gr["task"] == wb.task_name
        assert gr["profile"]["prompt"] == wb.language
        assert gr["timeout_seconds"] == wb.timeout == 2 * deadlines[wb.task_name]
        directory = root / gr["task"]
        assert directory.parent.name == gr["profile"]["category"]
        assert directory.is_dir() and not directory.is_symlink()
        assert all(p.resolve().parent.parent == directory.resolve() for p in scenes)
        assert gr["scenes"] == [str(path) for path in scenes]
        assert [p.parent.name for p in scenes] == [f"scene_{i:02d}" for i in range(20)]


def test_sonic0_steps_match_between_policies_with_sonic11_controller():
    import mujoco
    from eval.sync_eval_mujoco_gr00t.scoring import validate_progress
    from eval.sync_eval_mujoco_gr00t.task_goals import checker_for as groot_checker
    from eval.sync_eval_mujoco_wbwam.progress import checker_for as wbwam_checker

    name = "Upper-Body-Manipulation/task1"
    model = mujoco.MjModel.from_xml_path(str(task_directory(DEFAULT_EVAL_ROOT, name) / "scene_00/scene_43dof.xml"))
    data = mujoco.MjData(model)
    groot = groot_checker(name)(model)
    wbwam = wbwam_checker("sonic_1_1", name)(model)
    joint = model.jnt_qposadr[model.joint("microwave006_door_hinge").id]
    for elapsed, angle, steps in ((0., 0., 0), (1., -1., 1), (2., 0., 2)):
        data.qpos[joint] = angle
        mujoco.mj_forward(model, data)
        gr, wb = groot.evaluate(data, elapsed), wbwam.evaluate(data, elapsed)
        assert validate_progress(gr) == wb["completed_atomic_steps"] == steps
        assert gr["normalized_score"] == wb["score"] == steps / 2
        assert gr["success"] == wb["success"] == (steps == 2)


def test_batch_reports_average_trial_fractions_and_exclude_errors(tmp_path):
    from types import SimpleNamespace
    from eval.sync_eval_mujoco_gr00t.parallel_eval import save_report
    from eval.sync_eval_mujoco_wbwam.metrics import parallel_report

    groot, wbwam = tmp_path / "groot", tmp_path / "wbwam"
    groot.mkdir()
    args = SimpleNamespace(smoke_test=False, checkpoint="test", eval_root=DEFAULT_EVAL_ROOT,
                           inference_hz=5., initial_pose="dataset", settle_seconds=.4)
    tasks, wb_tasks, results = [], [], {}
    for task, total, counts in [("Long-Horizon-Execution/task6", 2, [1, 0, None]),
                                ("Long-Horizon-Execution/task5", 3, [3])]:
        scenes = []
        for i, count in enumerate(counts):
            scene_id = f"scene_{i:02}"
            scenes.append(Path(task) / scene_id / "scene.xml")
            record = dict(status="error", valid_trial=False)
            if count is not None:
                steps = [dict(step=j+1, completed=j < count, elapsed=j+1 if j < count else None)
                         for j in range(total)]
                record = dict(status="success" if count == total else "fail", valid_trial=True,
                              control_steps=200, sim_seconds=4., score=count/total,
                              criteria=dict(score=count, max_score=total, completed_steps=count, total_steps=total,
                                            normalized_score=count/total, step_results=steps))
            results[task, scene_id] = record
            directory = wbwam / task / scene_id
            directory.mkdir(parents=True)
            (directory / "result.json").write_text(json.dumps(record))
        tasks.append(dict(task=task, scenes=scenes, timeout_seconds=10, profile=dict(prompt=task)))
        wb_tasks.append((SimpleNamespace(**vars(args), task_name=task, timeout=10, language=task,
                                         variant="sonic_1_1"), scenes))
    save_report(groot, tasks, results, args=args, finished=True)
    parallel_report(wbwam, wb_tasks, finished=True)
    tables = []
    for directory in (groot, wbwam):
        total = json.loads((directory / "summary.json").read_text())["total"]
        assert total["mean_score"] == .5 and total["partial_trials"] == 1
        assert total["valid_trials"] == 3 and total["infrastructure_errors"] == 1
        assert total["success_rate"] == 1/3
        tables.append([line for line in (directory / "report.md").read_text().splitlines() if line.startswith("|")])
    assert tables[0] == tables[1]


@pytest.mark.parametrize(("mask", "expected"), [
    (None, list(range(8))), ("6,2", [6, 2]), ("GPU-test7,GPU-test4", [7, 4]), ("", []),
])
def test_batch_plans_follow_gpu_visibility(monkeypatch, mask, expected):
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    inventory = "".join(f"{i}, GPU-test{i}\n" for i in range(8))
    monkeypatch.setattr("eval.sync_eval_mujoco.gpus.subprocess.run",
                        lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout=inventory))
    opts = ["--dry-run", "--tasks", "task12"]
    assert groot_plan(opts)[0].gpus == expected
    assert wbwam_plan(opts)[0].gpus == ",".join(map(str, expected))


def test_sonic_0_catalog_preserves_variant_specific_prompts_and_deadlines():
    root = DEFAULT_EVAL_ROOT
    annotations = dict(line.split(": ", 1) for line in (root / "task_language_annotations.txt").read_text().splitlines())
    deadlines = json.loads((root / "eval_timeouts.json").read_text())["sonic_1_1"]
    assert len(scene_list(root)) == 200
    assert len(annotations) == 36
    assert annotations["Lower-Body-Control/task1"] == "Push the door open."
    assert annotations["Upper-Body-Manipulation/task1"] != annotations["Postural-Adaptation/task3"]
    assert deadlines["Upper-Body-Manipulation/task1"] == 20 and deadlines["Postural-Adaptation/task3"] == 18
    # The published dataset uses 22 seconds and build_six_categories uses 40.
    assert deadlines["Whole-Body-Coordination/task2"] in (22, 40)


@pytest.mark.parametrize("plan", [groot_plan, wbwam_plan])
def test_category_required_for_repeated_task_number(plan, capsys):
    with pytest.raises(SystemExit):
        plan(["--dry-run", "--tasks", "task1"])
    error = capsys.readouterr().err
    assert "Bimanual-Coordination/task1" in error and "Upper-Body-Manipulation/task1" in error


def test_lerobot_catalog_matches_evaluation_tasks_and_local_recordings():
    meta = ROOT / "data/sonic_six_mujoco_left/meta"
    raw = ROOT / "data/raw_trajectories"
    profiles = json.loads((DEFAULT_EVAL_ROOT / "task_profiles.json").read_text())
    catalog = json.loads((meta / "source_tasks.json").read_text())
    cameras = json.loads((meta / "cameras.json").read_text())
    assert catalog["annotations"] == {
        key: spec.get("training_prompt", spec["prompt"]) for key, spec in profiles.items()
    }
    assert cameras["camera_config_by_task"].keys() == profiles.keys()
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    recordings = set()
    for ep, src in zip(episodes, catalog["episodes"], strict=True):
        name = ep["task_id"]
        assert (ep["episode_index"], name) == (src["episode_index"], src["task_id"])
        assert name == f"{ep['category']}/{ep['source_task']}"
        assert ep["tasks"] == [catalog["annotations"][name]]
        recorded_path = Path(ep["source_recording"])
        assert recorded_path == Path(src["recording"])
        assert recorded_path.parts[-5:-1] == ("data", "raw_trajectories", *Path(name).parts)
        assert Path(src["csv_identity"]["path"]) == recorded_path / "data.csv"
        scene_in_recording = Path(src["source_scene"]).relative_to(recorded_path)
        local_recording = raw / name / recorded_path.name
        assert (local_recording / scene_in_recording).is_file()
        recordings.add(local_recording)
    assert len(recordings) == len(episodes)
    assert recordings == {csv.parent for csv in raw.glob("*/*/*/data.csv")}


@pytest.mark.parametrize("plan", [groot_plan, wbwam_plan])
def test_sonic_1_1_policy_entry_points_reject_sonic_0_task_ids(plan, capsys, tmp_path):
    root = tmp_path / "sonic_0"
    root.mkdir()
    (root / "task_profiles.json").write_text(json.dumps({"task3": {"prompt": "test", "camera_file": "camera.json"}}))
    (root / "task_language_annotations.txt").write_text("task3: test\n")
    (root / "camera.json").write_text("{}")
    with pytest.raises(SystemExit):
        plan(["--dry-run", "--tasks", "3", "--eval-root", str(root)])
    assert "This policy entry point uses SONIC 1.1" in capsys.readouterr().err


def test_groot_left_hand_coupling():
    measured = dict(
        body_q=np.arange(29),
        left_hand_q=np.arange(7) + 100,
        right_hand_q=np.arange(7) + 200,
        gravity=[0, 0, -1],
        base_quat=[1, 0, 0, 0],
    )
    obs = GrootObservation("test").build(
        np.zeros((376, 672, 3), np.uint8), measured, 0.0
    )
    np.testing.assert_array_equal(
        obs["state"]["left_hand"].ravel(), [103, 104, 103, 104, 100, 101, 102]
    )
    np.testing.assert_array_equal(
        obs["state"]["right_hand"].ravel(), [203, 204, 205, 206, 200, 201, 202]
    )


def test_state_and_hand_order_from_controller():
    measured = dict(
        body_q=np.arange(29),
        left_hand_q=np.arange(7) + 100,
        right_hand_q=np.arange(7) + 200,
        gravity=np.array([0.1, 0.2, -0.9]),
    )
    obs = ObservationBuilder("test").build(
        np.zeros((376, 672, 3), np.uint8), measured, 0.0
    )
    wire = wire_observation(obs)
    np.testing.assert_array_equal(wire["state"][:29], measured["body_q"])
    np.testing.assert_array_equal(
        wire["state"][29:36], [103, 104, 105, 106, 100, 101, 102]
    )
    np.testing.assert_array_equal(
        wire["state"][36:43], [203, 204, 205, 206, 200, 201, 202]
    )


def test_reject_fractional_hands_and_nonfinite_tokens():
    action = dict(
        motion_token=np.zeros((40, 64)),
        left_hand_close=np.zeros((40, 1)),
        right_hand_close=np.ones((40, 1)),
    )
    validate_action(action, 40)
    action["left_hand_close"][0] = 0.3
    with pytest.raises(ValueError, match="binary"):
        validate_action(action, 40)
    action["left_hand_close"][0] = 0
    action["motion_token"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_action(action, 40)
