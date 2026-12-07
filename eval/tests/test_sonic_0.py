"""Check ordered SONIC 0 goals and placement on the supplied MuJoCo scenes."""
import json
from types import SimpleNamespace

import mujoco
import numpy as np

from eval.sync_eval_mujoco.dataset import task_directory
from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT
from eval.sync_eval_mujoco.tasks.sonic_0 import InsertionEvent, JointTarget, NotYet, checker_for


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


def test_storage_placement_counts_entry_but_rejects_above_or_beside_rotated_target():
    m, d, c = load(22, scene=19)
    p = c.final[0]
    assert isinstance(p, InsertionEvent)
    region = p.region
    body = p.object.body
    joint = m.body_jntadr[body]
    q = m.jnt_qposadr[joint]
    points = p.object.world(d)
    origin, rotation = region.frame(d)
    target = origin + rotation @ np.r_[region.center, region.height]
    shift = np.r_[target[:2] - (points[:, :2].min(0) + points[:, :2].max(0)) / 2,
                  target[2] - points[:, 2].min() - .0003]
    d.qpos[q:q + 3] += shift
    mujoco.mj_forward(m, d)
    # Outcome scoring also works when contact occurred between scoring frames.
    # Deliberate synthetic positioning is not included in policy success rates.
    d.qvel[:] = 2.
    assert p.evaluate(d, 0)[0], p.evaluate(d, 0)[1]
    d.qpos[q + 2] += 1.
    mujoco.mj_forward(m, d)
    assert not p.evaluate(d, 1)[0]  # Hovering over the box is not placement.
    d.qpos[q + 2] -= 1.
    d.qpos[q] += .5
    mujoco.mj_forward(m, d)
    assert not p.evaluate(d, 2)[0]  # On the adjacent table is not inside the box.
