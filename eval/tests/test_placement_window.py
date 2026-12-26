"""Deadline scoring in the live loop and saved-state replay, without the asset download."""
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco.loop import run_loop
from eval.sync_eval_mujoco.policy import StandingPolicy
from eval.sync_eval_mujoco.recording import Trajectory
from eval.sync_eval_mujoco_gr00t.rescore import rescore_episode
from eval.sync_eval_mujoco_gr00t.scoring import checker_for


TASK = "Bimanual-Coordination/task3"


class ShelfScene:
    """Move the task18 box to scripted positions at the benchmark control rate."""
    control_dt = dt = .02
    substeps = 1
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, placements):
        self.model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body name="pelvis" pos="2 0 1">
                <body name="left_wrist_yaw_link"/><body name="right_wrist_yaw_link"/>
                <body name="left_ankle_pitch_link"/><body name="right_ankle_pitch_link"/>
              </body>
              <geom name="supplied_shelf_rack_collision_shelf_1" type="box" size=".5 .5 .05"/>
              <body name="green_box_2real_05pct_on_third_shelf_mount" pos="0 0 .3">
                <freejoint/><geom type="box" size=".05 .05 .05"/>
              </body>
            </worldbody></mujoco>""")
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.physics_steps = 0
        self.targets = np.zeros(43)
        self.placements = iter(placements)

    def integration_state(self):
        state = np.empty(mujoco.mj_stateSize(self.model, self.state_spec))
        mujoco.mj_getState(self.model, self.data, state, self.state_spec)
        return state

    def state(self):
        return dict(body_q=[], body_dq=[], angular_velocity=[], gravity=[])

    def step(self, target, hands):
        self.data.qpos[2] = .1 if next(self.placements) else .3
        self.physics_steps += 1
        self.data.time = self.physics_steps * self.control_dt
        mujoco.mj_forward(self.model, self.data)


@pytest.mark.parametrize("continue_after_success", [False, True])
@pytest.mark.parametrize("tail,expected", [
    ([False, True, True] * 5, "success"),       # ten non-consecutive hits
    ([False] * 6 + [True] * 9, "fail"),         # nine hits
    ([True] * 14 + [False], "fail"),            # missing at the deadline
    ([False] * 14 + [True], "fail"),            # only the last tick matches
])
def test_placement_deadline_live_and_replay(tmp_path, tail, expected, continue_after_success):
    # Qualify early, leave the shelf for a whole window, then try again.
    placements = [True] * 10 + [False] * 15 + tail
    physics = ShelfScene(placements)
    (tmp_path / "chunks").mkdir()
    trajectory = Trajectory(physics, tmp_path, warmup_steps=0)
    result = run_loop(
        physics, SimpleNamespace(action=lambda *_: (None, np.zeros(29), np.zeros(994))),
        StandingPolicy(np.zeros(64), 8),
        SimpleNamespace(build=lambda *_: dict(q=[], timestamps=[], state={}, video={})),
        SimpleNamespace(render=lambda _: None), checker_for(TASK)(physics.model), trajectory,
        execute_steps=8, timeout_steps=len(placements), fall_height=0., fall_hold_steps=1,
        record_chunks=False, continue_after_success=continue_after_success)
    assert result["control_steps"] == len(placements)
    assert result["status"] == expected
    if continue_after_success:
        assert result["first_success_seconds"] == .2
    assert result["criteria"]["success_frame_seconds"] == .2
    assert result["criteria"]["placement_matches"] == sum(tail)
    trajectory.save()
    path = tmp_path / "result.json"
    result.update(valid_trial=True, task=TASK, scene_id="scene_00", language="Place the box.",
                  attempt_directory=".", timeout_seconds=result["sim_seconds"])
    path.write_text(json.dumps(result))
    replay = rescore_episode(tmp_path, path)
    assert replay["status"] == expected and replay["valid_trial"]
    assert replay["criteria"] == result["criteria"]

    # Frames recorded after the deadline must not change the outcome.
    result["timeout_seconds"] = .2
    path.write_text(json.dumps(result))
    replay = rescore_episode(tmp_path, path)
    assert replay["status"] == "success" and replay["sim_seconds"] == .2

    # A truncated recording cannot stand in for a complete episode.
    result["timeout_seconds"] = result["sim_seconds"] + .02
    path.write_text(json.dumps(result))
    replay = rescore_episode(tmp_path, path)
    assert replay["status"] == "incomplete" and not replay["valid_trial"]
    assert replay["score"] is None
