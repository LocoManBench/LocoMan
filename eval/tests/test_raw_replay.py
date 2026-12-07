import csv
import sys
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco import replay_raw
from eval.sync_eval_mujoco.replay_raw import recorded_frames, scene_for


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="arm"><joint name="elbow"/><geom size=".1"/></body>
          <body name="drawer"><joint type="slide" name="rail" axis="1 0 0"/><geom size=".1"/></body>
        </worldbody></mujoco>""")


def write_csv(tmp_path, header, rows):
    path = tmp_path / "data.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_raw_replay_applies_only_indexed_positions_and_sim_time(tmp_path, model):
    path = write_csv(tmp_path,
                     ["old.drawer[qpos1]", "qvel:any[qvel0]", "mujoco_time_s", "renamed[qpos0]", "[qpos90]"],
                     [[.4, 80, 9, .1, 3], ["", -30, 0, .2], [.3]])
    data = mujoco.MjData(model)
    data.qvel[:] = [1., 2.]
    frames = [(d.time, d.qpos.copy(), d.qvel.copy(), d.body("drawer").xpos[0])
              for d in recorded_frames(path, model, data)]
    assert [f[0] for f in frames] == [9., 0., 0.]
    np.testing.assert_allclose([f[1] for f in frames], [[.1, .4], [.2, .4], [.2, .3]])
    np.testing.assert_array_equal([f[2] for f in frames], [[1., 2.]] * 3)
    np.testing.assert_allclose([f[3] for f in frames], [.4, .4, .3])


def test_video_uses_control_clock_and_applies_only_emitted_rows(tmp_path, model):
    path = write_csv(tmp_path, ["control_time_s", "mujoco_time_s", "[qpos0]", "[qpos1]"],
                     [[8, 4, 0, .1], [8.005, 9, 1, .9], [8.02, 0, 2, ""],
                      [8.071, .001, 3, .3], [8.08, .002, 4, .4]])
    frames = [(d.time, *d.qpos) for d in recorded_frames(path, model, mujoco.MjData(model), output_step=.02)]
    np.testing.assert_allclose(frames, [[4, 0, .1], [0, 2, .1], [.001, 3, .3], [.001, 3, .3], [.002, 4, .4]])


@pytest.mark.parametrize(("clock", "rows"), [
    ([], [[i] for i in range(5)]),
    (["mujoco_time_s"], [[i, t] for i, t in enumerate([10, 10, 9, 20, 10.01])]),
    (["control_time_s", "mujoco_time_s"], [[i, "", 5 + i * .0025] for i in range(5)]),
])
def test_video_fallback_clock(tmp_path, model, clock, rows):
    path = write_csv(tmp_path, ["[qpos0]", *clock], rows)
    values = [d.qpos[0] for d in recorded_frames(path, model, mujoco.MjData(model), output_step=.005)]
    assert values == [0, 2, 4]


def test_first_row_selects_the_scene_inside_this_recording(tmp_path):
    snapshot = tmp_path / "model_snapshot/model/g1"
    snapshot.mkdir(parents=True)
    for name in ("robot.xml", "scene_a.xml", "scene_b.xml"):
        (snapshot / name).touch()
    write_csv(tmp_path, ["scene_path", "[qpos0]"], [["/old/run/model_snapshot/model/g1/scene_b.xml", 0]])
    assert scene_for(tmp_path) == snapshot / "scene_b.xml"
    write_csv(tmp_path, ["[qpos0]"], [[0]])
    assert scene_for(tmp_path) == snapshot / "scene_a.xml"


@pytest.mark.parametrize(("directory", "selected"), [("task12", "01"), ("task12/02", "02")])
def test_directory_is_the_only_required_argument(tmp_path, monkeypatch, directory, selected):
    project = tmp_path / "project"
    project.mkdir()
    caller = tmp_path / "input recordings"
    for name in ("02", "01"):
        recording = caller / "task12" / name
        recording.mkdir(parents=True)
        (recording / "data.csv").touch()
    monkeypatch.chdir(project)
    monkeypatch.setenv("LOCOMAN_REPLAY_CWD", str(caller))
    monkeypatch.setattr(replay_raw, "ROOT", project)
    monkeypatch.setattr(sys, "argv", ["replay_raw.sh", directory])
    render = Mock(return_value=2)
    monkeypatch.setattr(replay_raw, "replay", render)
    replay_raw.main()
    render.assert_called_once_with(caller / "task12" / selected,
                                   project / "results/raw_replay/task12" / selected / "first_person.mp4",
                                   None, fps=50, speed=1.0)


def test_same_task_number_and_recording_name_in_two_categories(tmp_path, monkeypatch):
    raw = tmp_path / "data/raw_trajectories"
    monkeypatch.setattr(replay_raw, "ROOT", tmp_path)
    monkeypatch.setattr(replay_raw, "RAW_ROOT", raw)
    render = Mock(return_value=2)
    monkeypatch.setattr(replay_raw, "replay", render)
    for category in ("Bimanual-Coordination", "Upper-Body-Manipulation"):
        name = f"{category}/task1"
        recording = raw / name / "recording"
        recording.mkdir(parents=True)
        (recording / "data.csv").touch()
        monkeypatch.setattr(sys, "argv", ["replay_raw.sh", "--task", name])
        replay_raw.main()
        render.assert_called_with(recording, tmp_path / "results/raw_replay" / name / "recording/first_person.mp4",
                                  None, fps=50, speed=1.0)


def test_view_browses_all_task_recordings_in_order(tmp_path, monkeypatch):
    from eval.sync_eval_mujoco import replay_viewer

    task = tmp_path / "task3"
    for name in ("02", "01"):
        recording = task / name
        recording.mkdir(parents=True)
        (recording / "data.csv").touch()
    view, export = Mock(), Mock()
    monkeypatch.setattr(replay_viewer, "view_recordings", view)
    monkeypatch.setattr(replay_raw, "replay", export)
    monkeypatch.setenv("LOCOMAN_REPLAY_CWD", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["replay_raw.sh", "task3", "--view", "--speed", "2"])
    replay_raw.main()
    view.assert_called_once_with([task / "01", task / "02"], replay_raw.load_recording, speed=2.0)
    export.assert_not_called()


def test_live_clock_applies_every_pose_before_the_next_video_tick(tmp_path, model):
    path = write_csv(tmp_path, ["control_time_s", "mujoco_time_s", "[qpos0]", "[qpos1]"],
                     [[8, 2, 0, .1], [8.005, 3, .2, .9], [8.02, 0, .3, ""], ["", "", .4, ""],
                      [8.025, 1, .5, ""]])
    frames = [(elapsed, state.time, *state.qpos) for elapsed, state in
              replay_raw.timed_frames(path, model, mujoco.MjData(model))]
    np.testing.assert_allclose(frames, [[0, 2, 0, .1], [.005, 3, .2, .9], [.02, 0, .3, .9],
                                        [.0225, 0, .4, .9], [.025, 1, .5, .9]])
