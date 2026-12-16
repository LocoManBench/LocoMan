"""Replayable integration states plus every executed low-level action."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import mujoco
import numpy as np


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def save_model(model, path):
    cache = os.environ.get("LOCOMAN_MJB_CACHE")
    if not cache:
        mujoco.mj_saveModel(model, str(path), None)
        return
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if cache.stat().st_dev != path.parent.stat().st_dev:
        mujoco.mj_saveModel(model, str(path), None)
        return

    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, binary)
    shared = cache / (hashlib.sha256(binary).hexdigest() + ".mjb")
    if not shared.exists():
        # Publish only complete snapshots, including when both policies finish
        # compiling the same calibrated scene at the same time.
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp") as temporary:
            temporary.write(binary)
            temporary.flush()
            os.fchmod(temporary.fileno(), 0o444)
            try:
                os.link(temporary.name, shared)
            except FileExistsError:
                pass
    os.link(shared, path)


class Trajectory:
    def __init__(self, physics, output, warmup_steps):
        self.physics, self.output = physics, output
        self.warmup_steps = warmup_steps
        self.states, self.qpos, self.qvel, self.ctrl, self.times = [], [], [], [], []
        self.actions, self.observations, self.targets = [], [], []
        self.tokens, self.hands, self.chunk_ids, self.chunk_steps = [], [], [], []
        save_model(physics.model, output / "model.mjb")
        self.capture()

    def capture(self):
        p, d = self.physics, self.physics.data
        self.states.append(p.integration_state())
        self.qpos.append(d.qpos.copy())
        self.qvel.append(d.qvel.copy())
        self.ctrl.append(d.ctrl.copy())
        self.times.append(float(d.time))

    def append(self, token, hands, raw, observation, chunk_id, chunk_step):
        self.actions.append(raw.copy())
        self.observations.append(observation.copy())
        self.targets.append(self.physics.targets.copy())
        self.tokens.append(token.copy())
        self.hands.append(np.array(hands))
        self.chunk_ids.append(chunk_id)
        self.chunk_steps.append(chunk_step)
        self.capture()

    def save(self):
        p = self.physics
        # State i -- action i --> state i+1. Warmup actions have chunk_id=-1.
        arrays = dict(
            integration_state=np.asarray(self.states), qpos=np.asarray(self.qpos), qvel=np.asarray(self.qvel),
            ctrl=np.asarray(self.ctrl), sim_time=np.asarray(self.times),
            eval_time=np.asarray(self.times)-self.warmup_steps*p.control_dt,
            raw_action=np.asarray(self.actions).reshape(-1, 29),
            decoder_observation=np.asarray(self.observations).reshape(-1, 994),
            joint_target=np.asarray(self.targets).reshape(-1, 43),
            motion_token=np.asarray(self.tokens).reshape(-1, 64),
            hand_close=np.asarray(self.hands, dtype=np.int32).reshape(-1, 2),
            chunk_id=np.asarray(self.chunk_ids, dtype=np.int64),
            chunk_step=np.asarray(self.chunk_steps, dtype=np.int64),
            state_spec=np.array(int(p.state_spec)), control_dt=np.array(p.control_dt),
            physics_dt=np.array(p.dt), physics_substeps=np.array(p.substeps),
            warmup_steps=np.array(self.warmup_steps), mujoco_version=np.array(mujoco.__version__),
        )
        write_npz(self.output / "trajectory.npz", **arrays)
        # Also keep the terminal state if an error interrupted a physics tick.
        write_npz(self.output / "terminal_state.npz", integration_state=p.integration_state())


def observation_arrays(observation):
    arrays = {"q": observation["q"], "timestamps": observation["timestamps"]}
    arrays.update({"state_"+k: v for k, v in observation["state"].items()})
    arrays.update({"video_"+k: v for k, v in observation["video"].items()})
    arrays.update({"depth_"+k: v for k, v in observation.get("depth", {}).items()})
    return arrays
