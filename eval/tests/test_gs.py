"""Renderer selection, training bindings and MuJoCo transfer without an Isaac installation."""
from collections import Counter
from functools import partial
import json
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco import gs_bindings
from eval.sync_eval_mujoco.dataset import configure_training_camera, profiles, resolve_scenes
from eval.sync_eval_mujoco.gs_camera import GSCamera
from eval.sync_eval_mujoco.paths import ROOT
from eval.sync_eval_mujoco.task_ids import SOURCE_TASKS
from eval.sync_eval_mujoco_gr00t.run import parse_args
from eval.sync_eval_mujoco_wbwam.checkpoint import ISAACSIM_LEFT_QUANTILES, quantile_fingerprint
from scripts.prepare_isaacsim_data import read_episodes
from scripts.prepare_isaacsim_gs import export_config, read_campaign


TASK = "Upper-Body-Manipulation/task1"
WASHROOM = "Long-Horizon-Execution/task1"


def test_training_release_matches_mujoco_task_ids_and_features():
    meta = ROOT / "data/sonic_six_isaacsim_left/meta"
    reference = ROOT / "data/sonic_six_mujoco_left/meta"
    if not meta.parent.exists() or not reference.parent.exists():
        pytest.skip("Requires both LeRobot training datasets")
    for name in ("modality.json", "tasks.jsonl"):
        assert (meta / name).read_bytes() == (reference / name).read_bytes()
    info = json.loads((meta / "info.json").read_text())
    assert info["features"] == json.loads((reference / "info.json").read_text())["features"]
    assert quantile_fingerprint(json.loads((meta / "stats.json").read_text())) == ISAACSIM_LEFT_QUANTILES
    recordings = {ep["source_episode_index"]: ep for ep in read_episodes(reference)}
    counts, frames = Counter(), 0
    for i, episode in enumerate(read_episodes(meta)):
        assert episode["episode_index"] == i
        assert not os.path.isabs(episode["source_recording"])
        original = recordings[episode["source_episode_index"]]
        for key in ("category", "task_id", "tasks", "length", "camera_downward_pitch_deg"):
            assert episode[key] == original[key]
        counts[episode["task_id"]] += 1
        frames += episode["length"]
    assert counts == {task: 500 for task in SOURCE_TASKS}
    assert sum(counts.values()) == info["total_episodes"] == info["total_videos"]
    assert frames == info["total_frames"] == 10860688


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCOMAN_GS_ROOT", str(tmp_path / "assets"))
    monkeypatch.setenv("LOCOMAN_GS_CONFIG", str(tmp_path / "gs_scenes.json"))
    monkeypatch.delenv("LOCOMAN_GS_SCENE", raising=False)
    camera = profiles()[TASK]["camera"]["camera_config"]
    rows = ["task\tscene_id\tgs_yaw_deg\tgs_position_xyz_m\tcamera_pitch_deg\tgs_exposure_ev\tdome_intensity"]
    for group, task, ids in (("main", "上肢任务/sonic_0_task16", ["kitchen_B", "kitchen_A"]),
                             ("washroom", "长程任务/task13", ["washroom_C"])):
        folder = tmp_path / group / "shared_gs"
        folder.mkdir(parents=True)
        batches = []
        for i, name in enumerate(ids):
            rows.append(f"{task}\t{name}\t{-90+i}\t1,2,0\t40\t-0.25\t1234")
            hdr = folder / f"{name}.hdr"
            asset = folder / f"{name}.usdz"
            asset.touch()
            hdr.touch()
            fixed = dict(task_id=task, scene_id=name, position_m=[1., 2., 0.], gs_yaw_deg=-90+i,
                         gs_exposure_ev=-.25)
            batches.append(dict(fixed_appearance=fixed, gs_index=i, ambient_intensity=1234, environment_hdr=str(hdr),
                                gs_exposure=-.25, gs_asset=str(asset),
                                gs_base_transform=dict(position=[1, 2, 0], rotation_xyz_deg=[0, 0, -90+i])))
        settings = dict(disable_randomization=True, camera_config=camera, image_randomization="off",
                        backend="standard", first_pose_preroll=True, source_hz=50, fps=50,
                        assets=[dict(path=b["gs_asset"], bytes=0) for b in batches],
                        hdrs=[dict(path=b["environment_hdr"], bytes=0) for b in batches])
        plan = dict(plan_id=group, batches=batches[::-1], settings=settings)
        (folder / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "task_scene_bindings.tsv").write_text("\n".join(rows))
    robot = tmp_path / "robot.usd"
    robot.touch()
    config = export_config(tmp_path, robot, tmp_path / "assets")
    (tmp_path / "gs_scenes.json").write_text(json.dumps(config))
    return tmp_path


def test_release_config_is_portable_and_complete():
    pools = gs_bindings.load_bindings(gs_bindings.CONFIG)
    assert pools.keys() == SOURCE_TASKS.keys()
    assert sum(map(len, pools.values())) == 283
    assert len({entry["scene_id"] for pool in pools.values() for entry in pool}) == 65
    for task, pool in pools.items():
        assert pool
        for entry in pool:
            assert entry["camera_pitch_deg"] == profiles()[task]["camera"]["camera_config"]["pitch_degrees"]
            assert entry["rotation_xyz_deg"] == [0, 0, entry["gs_yaw_deg"]]
            for key in ("gs_asset", "environment_hdr", "robot"):
                assert not os.path.isabs(entry[key]) and ".." not in entry[key].split("/")


def test_invalid_release_config_rejected(campaign):
    path = campaign / "gs_scenes.json"
    config = json.loads(path.read_text())
    config["tasks"][TASK]["scenes"] *= 2
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        gs_bindings.load_bindings(path)


@pytest.mark.parametrize("model", ["gr00t", "wbwam"])
def test_gs_launchers_share_numeric_assignments(campaign, model):
    launcher = ROOT / f"eval/sync_eval_mujoco_{model}/run_gs.sh"
    preview = subprocess.check_output(
        ["bash", str(launcher), "all", "--dry-run", "--tasks", TASK, WASHROOM,
         "--num-scenes", "3", "--start-index", "2"],
        env={**os.environ, "SYNC_EVAL_PYTHON": sys.executable}, text=True)
    if model == "gr00t":
        tasks = {row["task"]: row["gs_scenes"] for row in json.loads(preview)["tasks"]}
        assert tasks[TASK] == {"scene_01": "kitchen_A", "scene_02": "kitchen_B", "scene_03": "kitchen_A"}
        assert set(tasks[WASHROOM].values()) == {"washroom_C"}
    else:
        assert "scene_01=kitchen_A, scene_02=kitchen_B, scene_03=kitchen_A" in preview
        assert "scene_01=washroom_C" in preview


def test_wbwam_gs_default_checkpoint_and_overrides(campaign):
    # Isolate checkpoint discovery from any models downloaded in the real checkout.
    package = ROOT / "eval/sync_eval_mujoco_wbwam"
    launcher = campaign / "eval/sync_eval_mujoco_wbwam/run_gs.sh"
    launcher.parent.mkdir(parents=True)
    launcher.symlink_to(package / "run_gs.sh")
    launcher.with_name("run.sh").write_text('exec bash "$TEST_RUN_SH" "$@"\n')
    weights = "checkpoints/state/step_015000/step_015000.pt"
    default = campaign / "models/wbwam/wbwam_sonic_six_isaacsim_left" / weights
    legacy = campaign / "models/wbwam/wbwam_sonic_fpv_task_bound_20261210" / weights
    env = {**os.environ, "SYNC_EVAL_PYTHON": sys.executable, "TEST_RUN_SH": str(package / "run.sh")}
    env.pop("WBWAM_CHECKPOINT", None)
    command = ["bash", str(launcher), "all", "--dry-run", "--tasks", TASK]

    def check(expected, *options):
        preview = subprocess.check_output([*command, *options], cwd=campaign, env=env, text=True)
        assert f"Checkpoint: {expected}" in preview.splitlines()

    check(default)
    for path in (legacy, default):
        path.parent.mkdir(parents=True)
        path.touch()
        check(path)
    env["WBWAM_CHECKPOINT"] = "env.pt"
    check(ROOT / "env.pt")
    check(ROOT / "cli.pt", "--checkpoint", "cli.pt")


@pytest.mark.parametrize("policy", ["wbwam", "gr00t"])
def test_batch_launcher_selects_renderer_and_checkpoint(campaign, policy):
    env = {**os.environ, "SYNC_EVAL_PYTHON": sys.executable}
    for key in ("WBWAM_CHECKPOINT", "GROOT_CHECKPOINT"):
        env.pop(key, None)
    launcher = ROOT / "eval/run.sh"
    options = ["--dry-run", "--tasks", TASK, "--num-scenes", "1"]
    if policy == "gr00t":
        options.insert(0, policy)

    def preview(*flags):
        return subprocess.check_output(["bash", str(launcher), *flags, *options],
                                       cwd=campaign, env=env, text=True)

    isaac, mujoco = preview(), preview("--mujoco")
    assert "kitchen_B" in isaac and "kitchen_B" not in mujoco
    if policy == "wbwam":
        assert "wbwam_sonic_six_isaacsim_left" in isaac or "wbwam_sonic_fpv_task_bound_20261210" in isaac
        assert "wbwam_sonic_six_mujoco_left" in mujoco
    else:
        assert "gr00t_n17_g1_sonic_six_isaacsim_left/checkpoint-70000" in isaac
        assert "models/gr00t/checkpoint-70000" in mujoco
    options.extend(["--checkpoint", "custom.pt"])
    assert str(ROOT / "custom.pt") in preview("--mujoco")


def test_single_scene_and_replay_are_pinned(campaign, monkeypatch, tmp_path):
    args = parse_args(["--smoke-test", "--task", TASK, "--scene", "scene_01"])
    _, [xml] = resolve_scenes(args)
    binding = args.training_profile["gs_scenes"]["scene_01"]
    assert (binding["scene_id"], binding["gs_yaw_deg"], binding["gs_exposure_ev"]) == ("kitchen_A", -89, -.25)
    assert binding["position_m"] == [1., 2., 0.] and binding["dome_intensity"] == 1234
    monkeypatch.setenv("LOCOMAN_GS_SCENE", "kitchen_B")
    (tmp_path / "result.json").write_text(json.dumps(dict(scene=str(xml), gs=binding, camera={})))
    assert gs_bindings.replay_spec(tmp_path)[1] == binding
    assert gs_bindings.assignments(TASK, [xml], profiles()[TASK]["camera"])["scene_01"]["scene_id"] == "kitchen_B"
    with pytest.raises(ValueError, match="no training GS binding"):
        gs_bindings.assignments(WASHROOM, [xml], profiles()[WASHROOM]["camera"])


def test_legacy_replay_relocates_assets_and_keeps_recorded_appearance(campaign, monkeypatch):
    xml = gs_bindings.DEFAULT_EVAL_ROOT / TASK / "scene_01/scene_43dof.xml"
    entry = gs_bindings.assignments(TASK, [xml], profiles()[TASK]["camera"])["scene_01"]
    saved = dict(entry, gs_asset="/old/gs/kitchen_A.usdz", environment_hdr="/old/hdr/kitchen_A.hdr",
                 dome_intensity=900, gs_yaw_deg=15, position_m=[2., 3., 0.])
    del saved["rotation_xyz_deg"]
    record = dict(scene=f"/old/{gs_bindings.DEFAULT_EVAL_ROOT.name}/{TASK}/scene_01/{xml.name}", gs=saved, camera={})
    path = campaign / "result.json"
    path.write_text(json.dumps(record))
    monkeypatch.setenv("LOCOMAN_GS_SCENE", "kitchen_B")
    scene, binding, _ = gs_bindings.replay_spec(campaign)
    assert scene == xml
    assert binding == dict(saved, gs_asset=entry["gs_asset"], environment_hdr=entry["environment_hdr"])
    assert json.loads(path.read_text()) == record
    (campaign / "assets" / entry["gs_asset"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="size differs"):
        gs_bindings.replay_spec(campaign)


def test_conflicting_training_metadata_rejected(campaign):
    path = campaign / "task_scene_bindings.tsv"
    path.write_text(path.read_text().replace("-0.25", "0.25"))
    with pytest.raises(ValueError, match="inconsistent GS binding"):
        read_campaign(campaign)


def test_wrong_export_plan_rejected(campaign):
    path = campaign / "lerobot/meta/render_config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"render_plans": {"main": "other"}}))
    with pytest.raises(ValueError, match="GS plan differs"):
        read_campaign(campaign)


def test_changed_hdr_rejected_before_rendering(campaign):
    hdr = campaign / "assets/scenes/kitchen_B.hdr"
    hdr.write_bytes(b"changed")
    with pytest.raises(ValueError, match="size differs"):
        gs_bindings.assignments(TASK, [campaign / "scene_00/scene.xml"], profiles()[TASK]["camera"])


def test_gs_renderer_follows_live_mujoco_poses_without_stepping(campaign):
    args = parse_args(["--smoke-test", "--task", TASK, "--scene", "scene_00"])
    _, [xml] = resolve_scenes(args)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    calls = []

    class FakeRenderer:
        process = True

        def request(self, command, payload=None, **kwargs):
            calls.append((command, payload))
            if command == "open":
                return {"renderer": "test"}
            if command == "render":
                return bytes([17, 23, 47]) * 672 * 376

    camera = GSCamera(FakeRenderer(), model, xml, {}, {})
    before = data.qpos.copy()
    frame = camera.render(data)
    assert frame.shape == (376, 672, 3) and frame.dtype == np.uint8
    np.testing.assert_array_equal(frame[0, 0], [17, 23, 47])
    np.testing.assert_array_equal(before, data.qpos)
    door = "microwave006_door"
    names = calls[0][1][0]["body_names"]
    assert "pelvis" not in names and "torso_link" not in names
    idx = names.index(door)
    data.qpos[model.jnt_qposadr[model.joint("microwave006_door_hinge").id]] += .5
    mujoco.mj_forward(model, data)
    camera.advance(data)
    camera.close()
    assert [c for c, _ in calls] == ["open", "render", "advance", "release"]
    assert data.time == 0
    assert calls[1][1][2][idx] != calls[2][1][2][idx]
    np.testing.assert_allclose(calls[2][1][2][idx], np.r_[data.body(door).xpos, data.body(door).xquat])


def test_gs_policy_reads_only_chunk_boundaries_and_renders_every_tick(campaign, monkeypatch):
    from eval.sync_eval_mujoco import recording
    from eval.sync_eval_mujoco.run import episode
    from eval.sync_eval_mujoco.sonic import SonicController
    from eval.sync_eval_mujoco_gr00t.policy import ObservationBuilder, StandingPolicy
    from eval.sync_eval_mujoco_gr00t.scoring import checker_for

    args = parse_args(["--smoke-test", "--task", TASK, "--scene", "scene_00", "--timeout", ".24",
                       "--record-chunks"])
    _, [xml] = resolve_scenes(args)
    monkeypatch.setattr(recording, "save_model", lambda *args: None)
    sonic = SonicController.for_evaluation(args)
    ticks = []

    class Renderer:
        process = True

        def request(self, command, payload=None, **kwargs):
            if command == "open":
                return {"renderer": "test"}
            if command in {"advance", "observe"}:
                ticks.append(command)
            if command == "observe":
                assert payload[3].shape == (3, 4) and payload[3].dtype == np.float32
                return (bytes([len(ticks)]) * 672 * 376 * 3, bytes([len(ticks)+1]) * 672 * 376 * 3,
                        np.full((376, 672), len(ticks) / 2, np.float32).tobytes())

    output = campaign / "trial"
    result = episode(xml, output, args, sonic, StandingPolicy(sonic.initial_token, 40),
                     ObservationBuilder(args.language), checker_for(TASK), gs_renderer=Renderer(),
                     camera_setup=partial(configure_training_camera, profile=args.training_profile))
    assert result["reason"] == "timeout" and result["gs"]["renderer"] == "test"
    assert ticks == ["observe" if i % 5 == 0 else "advance" for i in range(12)]
    for chunk in range(3):
        with np.load(output / "chunks" / f"{chunk:06d}_observation.npz") as obs:
            assert obs["control_step"] == 5 * chunk
            assert (obs["video_head_camera_left"] == 1 + 5 * chunk).all()
            assert obs["video_head_camera_right"].shape == (1, 1, 376, 672, 3)
            assert (obs["video_head_camera_right"] == 2 + 5 * chunk).all()
            depth = obs["depth_head_camera_left"]
            assert depth.shape == (1, 1, 376, 672) and depth.dtype == np.float32
            assert (depth == (1 + 5 * chunk)/2).all()


def test_gr00t_sends_only_training_view():
    from types import SimpleNamespace
    from eval.sync_eval_mujoco_gr00t.policy import RemotePolicy, StandingPolicy

    policy = RemotePolicy.__new__(RemotePolicy)
    policy.execute_steps, policy.request_index, policy.episode_seed = 5, 0, None
    observation = {"video": {"head_camera_left": "left", "head_camera_right": "right"},
                   "depth": {"head_camera_left": "depth"}, "state": "state"}

    def get_action(message):
        assert message == {"video": {"head_camera_left": "left"}, "state": "state"}
        return StandingPolicy(np.zeros(64), 40).infer(message), None

    policy.client = SimpleNamespace(get_action=get_action)
    policy.infer(observation)
    assert "head_camera_right" in observation["video"] and "depth" in observation
