"""ScaleBFM mode-4 wire format around the native GR00T N1.7 policy."""

import time

from g1_scalebfm_config import (
    ACTION_KEYS,
    ANCHOR_KEY,
    BODY_NAMES,
    EMBODIMENT,
    HAND_NAMES,
    HORIZON,
    MODALITIES,
)
from gr00t.data.state_action.pose import EndEffectorPose
from gr00t.data.state_action.reference import action_reference_pose
from gr00t.data.types import ActionFormat
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np


JOINT_SLICES = {
    "left_leg": slice(0, 6),
    "right_leg": slice(6, 12),
    "waist": slice(12, 15),
    "left_arm": slice(15, 22),
    "right_arm": slice(29, 36),
    "left_hand": slice(22, 29),
    "right_hand": slice(36, 43),
}


def root_pose9(root_pose_world):
    """Accept the pi05 API's world pose9 or already captured [x,y,yaw] anchor."""
    root = np.asarray(root_pose_world, dtype=np.float32)
    if root.shape == (3,) and np.isfinite(root).all():
        x, y, yaw = root
        c, s = np.cos(yaw), np.sin(yaw)
        root = np.array([x, y, 0, c, -s, 0, s, c, 0], dtype=np.float32)
    action_reference_pose(root, ActionFormat.XYZ_ROT6D, "xy_heading")
    return root


def heading_anchor(root_pose_world):
    pose = action_reference_pose(root_pose9(root_pose_world), ActionFormat.XYZ_ROT6D, "xy_heading")
    rotation = pose.rotation_matrix
    return np.array(
        [*pose.translation[:2], np.arctan2(rotation[1, 0], rotation[0, 0])], dtype=np.float32
    )


def make_observation(left_rgb, joint_positions, projected_gravity, instruction, root_pose_world):
    image = np.asarray(left_rgb)
    joints = np.asarray(joint_positions, dtype=np.float32)
    gravity = np.asarray(projected_gravity, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("left_rgb must be an H x W x 3 uint8 RGB image")
    if min(image.shape[:2]) < 1:
        raise ValueError("Empty RGB image")
    if joints.shape != (43,) or gravity.shape != (3,):
        raise ValueError("Expected 43 joint positions and 3D projected gravity")
    if not np.isfinite(joints).all() or not np.isfinite(gravity).all():
        raise ValueError("State must contain finite values")
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")
    states = {key: joints[region][None, None] for key, region in JOINT_SLICES.items()}
    states["projected_gravity"] = gravity[None, None]
    observation = {
        "video": {"head_camera_left": image[None, None]},
        "state": states,
        "language": {"annotation.human.task_description": [[instruction]]},
    }
    # Auxiliary frame information; excluded from MODALITIES['state'] and model input.
    observation["state"][ANCHOR_KEY] = root_pose9(root_pose_world)[None, None]
    return observation


def binary_hand_actions(decoded):
    result = {}
    batch = None
    for key in ACTION_KEYS:
        width = 9 if key in BODY_NAMES else 1
        value = np.asarray(decoded[key], dtype=np.float32)
        if value.ndim != 3 or value.shape[1:] != (HORIZON, width):
            raise ValueError(f"{key} must be (batch, {HORIZON}, {width})")
        if not np.isfinite(value).all() or (batch is not None and batch != value.shape[0]):
            raise ValueError("Non-finite predictions or inconsistent batch sizes")
        batch = value.shape[0]
        result[key] = (value >= 0.5).astype(np.float32) if key in HAND_NAMES else value
    return result


def pack_action(decoded):
    """Return (B,40,47) WORLD poses: five interleaved xyz/row-rot6d, left/right 0/1."""
    actions = binary_hand_actions(decoded)
    return np.concatenate([actions[key] for key in ACTION_KEYS], axis=-1)


def bfm_chunk_targets(actions_world):
    """Convert any nonempty mode-4 world chunk/window to ScaleBridge xyz + wxyz."""
    actions = np.asarray(actions_world, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 47 or len(actions) == 0:
        raise ValueError("Expected a nonempty (H,47) world action chunk")
    if not np.isfinite(actions).all():
        raise ValueError("World actions must be finite")
    bodies = actions[:, :45].reshape(-1, 5, 9)
    rotations = bodies[..., 3:].reshape(-1, 2, 3)
    if np.any(np.linalg.norm(rotations[:, 0], axis=-1) < 1e-8) or np.any(
        np.linalg.norm(np.cross(rotations[:, 0], rotations[:, 1]), axis=-1) < 1e-8
    ):
        raise ValueError("Degenerate predicted body rot6d")
    quaternions = np.array(
        [
            EndEffectorPose.from_action_format(pose, ActionFormat.XYZ_ROT6D).quat_wxyz
            for pose in bodies.reshape(-1, 9)
        ],
        dtype=np.float32,
    ).reshape(-1, 5, 4)
    return {
        "control_mode": 4,
        "body_names": list(BODY_NAMES),
        "body_positions": bodies[..., :3].copy(),
        "body_quaternions_wxyz": quaternions,
        "left_hand_close": (actions[:, 45:46] >= 0.5).astype(np.float32),
        "right_hand_close": (actions[:, 46:47] >= 0.5).astype(np.float32),
    }


class G1ScaleBFMPolicy(Gr00tPolicy):
    def __init__(self, model_path, *, device="cuda:0", strict=True):
        super().__init__(EMBODIMENT.value, model_path, device=device, strict=strict)
        for modality in ("video", "state", "action"):
            if self.modality_configs[modality] != MODALITIES[modality]:
                raise ValueError("Use a checkpoint trained with g1_scalebfm_config.py (mode 4)")
        processor = self.processor.state_action_processor
        if not processor.use_relative_action or not processor.use_percentiles:
            raise ValueError("Mode 4 requires relative actions and percentile normalization")

    def _get_action(self, observation, options=None):
        actions, info = super()._get_action(observation, options)
        return binary_hand_actions(actions), info

    def predict(self, left_rgb, joint_positions, projected_gravity, instruction, root_pose_world):
        observation = make_observation(
            left_rgb, joint_positions, projected_gravity, instruction, root_pose_world
        )
        actions, _ = self.get_action(observation)
        return pack_action(actions)[0]

    def infer(self, observation):
        """Same single-image/state46/root/prompt -> actions_world interface as pi05."""
        started = time.monotonic()
        if any(
            key in observation
            for key in (
                "image_history",
                "image_query_frames",
                "previous_actions_world",
                "previous_query_frame",
                "rtc_prefix",
                "rtc_prefix_mask",
            )
        ):
            raise ValueError("Mode 4 H40 expects one current image and no RTC inputs")
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (46,) or not np.isfinite(state).all():
            raise ValueError("Expected finite unnormalized state46 in pi05 field order")
        prompt = observation["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        # pi05 state46 is grouped: legs, waist, arms, hands, projected gravity.
        joints = np.empty(43, dtype=np.float32)
        offset = 0
        for region in JOINT_SLICES.values():
            width = region.stop - region.start
            joints[region] = state[offset : offset + width]
            offset += width
        root = root_pose9(observation["root_pose_world"]).copy()
        actions = self.predict(observation["image"], joints, state[-3:], prompt, root)
        return {
            "actions_world": actions,
            "query_heading_anchor": heading_anchor(root),
            **(
                {"query_frame": int(observation["query_frame"])}
                if "query_frame" in observation
                else {}
            ),
            "policy_timing": {"infer_ms": (time.monotonic() - started) * 1000},
        }
