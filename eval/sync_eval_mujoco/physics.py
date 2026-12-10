"""MuJoCo physics advanced only by explicit SONIC control ticks."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .paths import dataset_standing_pose
from .sonic import BODY_JOINTS, HAND_JOINTS, HAND_CLOSED


def integer_steps(seconds, dt, label):
    value = seconds / dt
    steps = round(value)
    if steps < 0 or abs(steps * dt - seconds) > 1e-9:
        raise ValueError(f"{label}={seconds} must be an integer multiple of dt={dt}")
    return steps


class Physics:
    def __init__(self, scene, parameters, control_dt=.02, physics_dt=None,
                 hand_update_dt=.002, hand_kp=1.5, hand_kd=.1, hand_delta=.25,
                 max_close_ratio=1.0, initial_pose="standing"):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        if physics_dt is not None:
            self.model.opt.timestep = physics_dt
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.substeps = integer_steps(control_dt, self.dt, "control-dt")
        self.hand_substeps = integer_steps(hand_update_dt, self.dt, "hand-update-dt")
        if min(self.substeps, self.hand_substeps) < 1:
            raise ValueError("Control and hand periods must be at least one physics timestep")
        self.control_dt = control_dt
        self.physics_steps = 0
        self.control_steps = 0
        self.parameters = parameters
        self.hand_delta = hand_delta
        self.max_close_ratio = max_close_ratio
        joints = [self.model.joint(name).id for name in BODY_JOINTS + HAND_JOINTS]
        self.qadr = self.model.jnt_qposadr[joints]
        self.vadr = self.model.jnt_dofadr[joints]
        actuator_ids = []
        for joint in joints:
            ids = np.flatnonzero((self.model.actuator_trnid[:, 0] == joint)
                                & (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
            if len(ids) != 1 or not np.allclose(self.model.actuator_gear[ids[0]], [1, 0, 0, 0, 0, 0]):
                raise ValueError("Each G1 joint needs exactly one unit-gear torque motor")
            aid = ids[0]
            if (self.model.actuator_gaintype[aid] != mujoco.mjtGain.mjGAIN_FIXED
                    or self.model.actuator_biastype[aid] != mujoco.mjtBias.mjBIAS_NONE
                    or self.model.actuator_gainprm[aid, 0] != 1):
                raise ValueError("Sync controller requires torque motors, not position actuators")
            actuator_ids.append(aid)
        self.actuators = np.array(actuator_ids)
        self.kp = np.r_[parameters["kps"], np.full(14, hand_kp)]
        self.kd = np.r_[parameters["kds"], np.full(14, hand_kd)]
        self.targets = self.data.qpos[self.qadr].copy()
        self.hand_desired = np.zeros(14)
        pelvis = self.model.body("pelvis").id
        root_joint = self.model.body_jntadr[pelvis]
        if self.model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("G1 pelvis must have a free root joint")
        self.pelvis = pelvis
        self.root_q = self.model.jnt_qposadr[root_joint]
        self.root_v = self.model.jnt_dofadr[root_joint]
        if initial_pose == "standing":
            self.data.qpos[self.qadr[:29]] = parameters["default_angles"]
        mujoco.mj_forward(self.model, self.data)
        if initial_pose == "dataset":
            self.set_standing_pose(dataset_standing_pose()["settled"])
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(self.model, self.state_spec)

    def set_standing_pose(self, pose):
        root = self.data.qpos[self.root_q:self.root_q+7]
        yaw = Rotation.from_quat(root[3:], scalar_first=True).as_euler("xyz")[2]
        root[2] = self.data.geom("floor").xpos[2] + pose["height_m"]
        root[3:] = Rotation.from_euler("xyz", [*pose["roll_pitch_rad"], yaw]).as_quat(scalar_first=True)
        self.data.qpos[self.qadr] = [pose["joints"][name] for name in BODY_JOINTS + HAND_JOINTS]
        mujoco.mj_forward(self.model, self.data)

    def feet_on_floor(self):
        floor = self.model.geom("floor").id
        feet = [self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        supported = set()
        for c in self.data.contact:
            if c.efc_address >= 0 and floor in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == floor else c.geom1
                supported.add(self.model.geom_bodyid[other])
        return [foot in supported for foot in feet]

    def standing_step(self, sonic):
        state = self.state()
        target, raw, obs = sonic.action(sonic.initial_token, state["body_q"], state["body_dq"],
                                        state["angular_velocity"], state["gravity"])
        self.step(target, sonic.initial_hands)
        return raw, obs

    def state(self):
        d = self.data
        q, dq = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
        rotation = d.xmat[self.pelvis].reshape(3, 3)
        return {"body_q": q[:29], "body_dq": dq[:29], "left_hand_q": q[29:36],
                "right_hand_q": q[36:], "base_quat": d.qpos[self.root_q+3:self.root_q+7].copy(),
                "angular_velocity": d.qvel[self.root_v+3:self.root_v+6].copy(),
                "gravity": rotation.T @ np.array([0., 0., -1.])}

    def integration_state(self):
        state = np.empty(self.state_size)
        mujoco.mj_getState(self.model, self.data, state, self.state_spec)
        return state

    def step(self, body_target, hands):
        """One control tick: set targets, update PD, call mj_step once per substep."""
        self.targets[:29] = body_target
        self.hand_desired = HAND_CLOSED * np.repeat(np.asarray(hands), 7) * self.max_close_ratio
        start = self.data.time
        for _ in range(self.substeps):
            if self.physics_steps % self.hand_substeps == 0:
                current = self.data.qpos[self.qadr[29:]]
                self.targets[29:] = current + np.clip(self.hand_desired-current, -self.hand_delta, self.hand_delta)
            torque = self.kp*(self.targets-self.data.qpos[self.qadr]) - self.kd*self.data.qvel[self.vadr]
            self.data.ctrl[self.actuators] = torque
            mujoco.mj_step(self.model, self.data)
            self.physics_steps += 1
            if any(self.data.warning[w].number for w in (
                    mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL)):
                raise RuntimeError("MuJoCo reported an invalid state/control; trial is not valid")
        self.control_steps += 1
        if abs(self.data.time-start-self.control_dt) > 1e-8 or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Unexpected physics clock advance or non-finite state")
        # mj_step's kinematics are from before integration. Refresh at the exact
        # new qpos so camera, contacts and VLA state all describe the SAME instant.
        mujoco.mj_forward(self.model, self.data)

    def fallen(self, height):
        return bool(self.data.xpos[self.pelvis, 2] < height
                    or self.data.xmat[self.pelvis].reshape(3, 3)[2, 2] < .25)
