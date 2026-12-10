"""Check ordered SONIC 0 goals and placement on the supplied MuJoCo scenes."""
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco.dataset import task_directory
from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT
from eval.sync_eval_mujoco.tasks.sonic_0 import InsertionEvent, JointTarget, NotYet, checker_for
from eval.sync_eval_mujoco_gr00t.scoring import checker_for as gr00t_checker, validate_progress
from eval.sync_eval_mujoco_wbwam.progress import checker_for as wbwam_checker, scoring_revision
from eval.tests.test_tasks import relocate


HOURGLASS_TASK = "Whole-Body-Coordination/task2"


def load(task, scene=0, hold=.1):
    directory = task_directory(DEFAULT_EVAL_ROOT, f"sonic_0_task{task:02d}")
    model = mujoco.MjModel.from_xml_path(str(directory / f"scene_{scene:02}/scene_43dof.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, checker_for(task)(model, hold_seconds=hold)


def test_microwave_must_open_before_closing():
    m, d, c = load(16)
    assert not c.evaluate(d, 0)["success"]
    assert not c.evaluate(d, 20)["success"]
    q = m.jnt_qposadr[m.joint("microwave006_door_hinge").id]
    d.qpos[q] = -1.
    mujoco.mj_forward(m, d)
    c.evaluate(d, 21)
    assert c.evaluate(d, 21.2)["completed_stages"] == 1
    assert not c.evaluate(d, 21.4)["success"]
    d.qpos[q] = 0.
    mujoco.mj_forward(m, d)
    c.evaluate(d, 22)
    assert c.evaluate(d, 22.2)["success"]


def test_laptop_closed_joint_is_authored_endpoint_not_zero():
    m, d, c = load(17)
    assert not c.evaluate(d, 0)["success"]
    q = m.jnt_qposadr[m.joint("laptop001_display_hinge").id]
    d.qpos[q] = -1.25
    mujoco.mj_forward(m, d)
    c.evaluate(d, 1)
    assert c.evaluate(d, 1.2)["success"]


def test_closed_joint_and_not_yet_details_are_json_serializable():
    m, d, _ = load(16)
    goal = JointTarget(SimpleNamespace(model=m), "microwave006_door_hinge", 0., np.deg2rad(5))
    for value in (0., -1.):
        d.qpos[m.jnt_qposadr[m.joint("microwave006_door_hinge").id]] = value
        mujoco.mj_forward(m, d)
        valid, details = NotYet(goal).evaluate(d, 0.)
        json.dumps(dict(valid=valid, details=details), allow_nan=False)


def place_hourglass(m, d, insertion):
    region = insertion.region
    points = region.local(d, insertion.object)
    center = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
    shift = np.r_[region.center - center, region.height - points[:, 2].min() - .0003]
    relocate(m, d, insertion.object, region.frame(d)[1] @ shift)


def move_drawer(m, d, insertion, gap):
    d.qpos[m.jnt_qposadr[m.joint("workbench07_lower_drawer_slide").id]] = -gap
    mujoco.mj_forward(m, d)
    place_hourglass(m, d, insertion)


def test_storage_placement_counts_entry_but_rejects_above_or_beside_rotated_target():
    m, d, c = load(22, scene=19)
    p = c.final[0]
    assert isinstance(p, InsertionEvent)
    place_hourglass(m, d, p)
    # Outcome scoring also works when contact occurred between scoring frames.
    # Deliberate synthetic positioning is not included in policy success rates.
    d.qvel[:] = 2.
    assert p.evaluate(d, 0)[0], p.evaluate(d, 0)[1]
    relocate(m, d, p.object, [0., 0., 1.])
    assert not p.evaluate(d, 1)[0]  # Hovering over the box is not placement.
    relocate(m, d, p.object, [.5, 0., -1.])
    assert not p.evaluate(d, 2)[0]  # On the adjacent table is not inside the box.


@pytest.mark.parametrize("policy", ["gr00t", "wbwam"])
def test_hourglass_and_drawer_position_score_without_robot_contact(policy):
    m, d, _ = load(22, scene=19)
    factory = gr00t_checker(HOURGLASS_TASK) if policy == "gr00t" else wbwam_checker("sonic_1_1", HOURGLASS_TASK)
    c = factory(m)
    inside = c.final[0]
    assert c.evaluate(d, 0.)["score"] == 0
    place_hourglass(m, d, inside)
    partial = c.evaluate(d, 22.)
    assert partial.get("normalized_score", partial["score"]) == .5
    assert partial["completed_atomic_steps"] == 1 and not partial["success"]

    move_drawer(m, d, inside, .100001)
    assert not c.evaluate(d, 39.98)["success"]
    move_drawer(m, d, inside, .10)
    result = c.evaluate(d, 40.)
    assert result["success"] and result["completed_atomic_steps"] == result["total_atomic_steps"] == 2
    assert result.get("normalized_score", result["score"]) == 1.
    assert result["scoring_revision"] == scoring_revision(HOURGLASS_TASK)
    assert result["stage_history"][0]["elapsed"] == 22. and result["completion_elapsed"] == 40.
    if policy == "gr00t":
        assert validate_progress(result) == 2


def test_closing_an_empty_drawer_only_retains_earned_placement_credit():
    m, d, c = load(22)
    inside = c.final[0]
    q = m.jnt_qposadr[m.joint("workbench07_lower_drawer_slide").id]
    d.qpos[q] = 0.
    mujoco.mj_forward(m, d)
    assert c.evaluate(d, 1.)["score"] == 0

    move_drawer(m, d, inside, .32)
    assert c.evaluate(d, 2.)["score"] == .5
    relocate(m, d, inside.object, [0., 0., 1.])
    d.qpos[q] = -.05
    mujoco.mj_forward(m, d)
    result = c.evaluate(d, 3.)
    assert result["score"] == .5 and not result["success"]
