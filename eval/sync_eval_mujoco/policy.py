"""Blocking GR00T calls and observation conversion; never advances physics."""
from dataclasses import dataclass

import numpy as np

@dataclass
class Chunk:
    tokens: np.ndarray
    hand_scores: np.ndarray

    @classmethod
    def from_action(cls, action, execute_steps):
        def field(name, width):
            key = name if name in action else "action." + name
            value = np.asarray(action[key], dtype=np.float32)
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if width == 1 and value.ndim == 1:
                value = value[:, None]
            if value.ndim != 2 or value.shape[1] != width or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}: expected finite [1,H,{width}] or [H,{width}], got {value.shape}")
            return value

        tokens = field("motion_token", 64)
        left, right = field("left_hand_close", 1), field("right_hand_close", 1)
        if len(left) != len(tokens) or len(right) != len(tokens):
            raise ValueError("Motion token and hand horizons differ")
        if not 1 <= execute_steps <= len(tokens):
            raise ValueError(f"--exec-steps={execute_steps} exceeds returned horizon H={len(tokens)}; no actions executed")
        if np.abs(tokens).max() > 1.25:
            raise ValueError("VLA motion token exceeds the existing deployment's 1.25 bound")
        return cls(tokens, np.concatenate([left, right], axis=1))

    def at(self, index):
        return self.tokens[index], (self.hand_scores[index] >= .5).astype(np.int32)


class ObservationBuilder:
    couple_left_hand = False

    def __init__(self, prompt, camera_key="head_camera_left"):
        self.prompt, self.camera_key = prompt, camera_key

    def build(self, rgb, measured, sim_time):
        # Controller hands are thumb/index/middle. Training state is index/middle/thumb.
        order = [3, 4, 5, 6, 0, 1, 2]
        left = np.asarray(measured["left_hand_q"])[order]
        right = np.asarray(measured["right_hand_q"])[order]
        gravity = measured["gravity"]
        if self.couple_left_hand:
            left[2:4] = left[:2]
            from scipy.spatial.transform import Rotation
            gravity = Rotation.from_quat(measured["base_quat"], scalar_first=True).inv().apply([0., 0., -1.])
        q = measured["body_q"]
        values = dict(left_leg=q[:6], right_leg=q[6:12], waist=q[12:15],
                      left_arm=q[15:22], right_arm=q[22:29],
                      left_hand=left, right_hand=right,
                      projected_gravity=gravity)
        # LeRobot source order: legs, waist, left arm, left hand, right arm, right hand.
        raw_q = np.concatenate([q[:22], left, q[22:], right])
        return {"video": {self.camera_key: rgb[None, None]},
                "state": {k: np.asarray(v, np.float32)[None, None] for k, v in values.items()},
                "language": {"annotation.human.task_description": [[self.prompt]]},
                "q": raw_q.astype(np.float32)[None, None],
                "timestamps": np.array([round(sim_time * 1e9)], dtype=np.int64)}


class StandingPolicy:
    """Explicit smoke-test policy. Results must NEVER count as a VLA evaluation."""
    def __init__(self, token, horizon):
        self.token, self.horizon = token, horizon

    def reset(self):
        pass

    def infer(self, observation):
        return {"motion_token": np.tile(self.token, (1, self.horizon, 1)),
                "left_hand_close": np.zeros((1, self.horizon, 1), np.float32),
                "right_hand_close": np.zeros((1, self.horizon, 1), np.float32)}

    def close(self):
        pass
