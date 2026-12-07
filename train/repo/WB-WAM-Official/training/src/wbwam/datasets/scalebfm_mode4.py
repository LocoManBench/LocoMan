"""Native 50 Hz mode-4 data: left RGB + 46D state -> H40 five-body poses/hands.

The stored body target already describes t+1. All targets in a chunk use ONE
observation-time pelvis XY/heading anchor, with z=0. The anchor is not model state.
Geometry and per-horizon quantiles match the workspace GR00T/pi05 mode-4 contract.
"""

import json
from pathlib import Path

import numpy as np

from wbwam.datasets.sonic_mujoco import CAMERA, STATE_ORDER, SonicMujocoDataset, SonicNormalizer

BODY_NAMES = (
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
ACTION_DIM = 47
BODY_DIM = 45
HORIZON = 40
ANCHOR_KEY = "observation.root_pose_world"
OUTPUT_FRAME = "pelvis_at_observation_time_xy_heading"
PROMPT_TEMPLATE = (
    "The task is: {task}\n"
    "The video is recorded from the left head camera of a Unitree G1 robot in MuJoCo.\n"
    "The proprioceptive input contains 43 joint positions and projected gravity. "
    "The predicted action controls the pelvis, left and right ankles, and left and right wrists "
    "through ScaleBFM mode 4 positions and rotations relative to the current pelvis XY and heading, "
    "and one binary close command for each hand (0=open, 1=closed)."
)
COMMON_CONTRACT = {
    "control_mode": 4,
    "link_names": list(BODY_NAMES),
    "action_horizon": HORIZON,
    "model_output_frame": OUTPUT_FRAME,
    "shared_chunk_anchor": ANCHOR_KEY,
}


def require_fields(source, expected, label):
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"Invalid {label} {key}: expected {value!r}")


def rot6d_to_matrix(rotation):
    """Reconstruct link-to-world rotation from its first two ROWS."""
    rotation = np.asarray(rotation, dtype=np.float32)
    if rotation.shape[-1:] != (6,) or not np.isfinite(rotation).all():
        raise ValueError("Expected finite rot6d rows")
    first, second = rotation[..., :3], rotation[..., 3:]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate first rot6d row")
    first = first / norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Collinear rot6d rows")
    second = second / norm
    return np.stack((first, second, np.cross(first, second)), axis=-2)


def transform_actions(actions, root_pose_world, *, to_world=False):
    actions = np.asarray(actions, dtype=np.float32)
    root = np.asarray(root_pose_world, dtype=np.float32)
    if actions.shape != (HORIZON, ACTION_DIM) or not np.isfinite(actions).all():
        raise ValueError("Expected finite [40,47] actions")
    if root.shape != (9,) or not np.isfinite(root).all():
        raise ValueError("Expected one finite observation.root_pose_world[9] anchor")
    forward = rot6d_to_matrix(root[3:])[:2, 0]
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("Pelvis heading is undefined for a vertical forward axis")
    heading = np.arctan2(forward[1], forward[0])
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.asarray([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], np.float32)
    origin = np.asarray([root[0], root[1], 0], np.float32)
    poses = actions[:, :BODY_DIM].reshape(HORIZON, len(BODY_NAMES), 9)
    body_rotation = rot6d_to_matrix(poses[..., 3:])
    if to_world:
        positions = poses[..., :3] @ rotation.T + origin
    else:
        positions = (poses[..., :3] - origin) @ rotation
        rotation = rotation.T
    rotations = rotation @ body_rotation
    result = actions.copy()
    result[:, :BODY_DIM] = np.concatenate(
        [positions, rotations[..., :2, :].reshape(HORIZON, len(BODY_NAMES), 6)], axis=-1
    ).reshape(HORIZON, BODY_DIM)
    return result


class ScaleBFMMode4Normalizer(SonicNormalizer):
    """46D state q01/q99; H40x45 relative-pose q01/q99; unchanged binary hands."""

    def __init__(self, stats):
        if isinstance(stats, (str, Path)):
            stats = json.loads(Path(stats).read_text())
        self.source_stats = stats
        require_fields(stats["scalebfm"], COMMON_CONTRACT, "ScaleBFM schema")
        relative = stats["relative"]
        require_fields(
            relative,
            {
                **COMMON_CONTRACT,
                "anchor_z": 0,
                "heading": "atan2(R10,R00), radians, world z up",
            },
            "relative statistics",
        )
        require_fields(relative.get("sampling", {}), {"query_stride_frames": 1}, "statistics sampling")
        state = stats["state"]
        bounds = {}
        for key in ("q01", "q99"):
            bounds[key] = np.concatenate(
                [
                    np.asarray(state["observation.state"][key], np.float32)[STATE_ORDER],
                    np.asarray(state["observation.projected_gravity"][key], np.float32),
                ]
            )
        self.state_low, self.state_high = bounds["q01"], bounds["q99"]
        bounds = {}
        for key in ("mean", "std", "q01", "q99"):
            bodies = [np.asarray(relative["stats"][body][key], np.float32) for body in BODY_NAMES]
            if any(v.shape != (HORIZON, 9) or not np.isfinite(v).all() for v in bodies):
                raise ValueError(f"Invalid H40 relative statistics: {key}")
            bounds[key] = np.concatenate(bodies, axis=-1)
        if (bounds["std"] < 0).any():
            raise ValueError("Negative relative standard deviation")
        self.action_low, self.action_high = bounds["q01"], bounds["q99"]
        for low, high, shape in (
            (self.state_low, self.state_high, (46,)),
            (self.action_low, self.action_high, (HORIZON, BODY_DIM)),
        ):
            if low.shape != shape or high.shape != shape:
                raise ValueError(f"Expected normalization shape {shape}")
            if not np.isfinite(low).all() or not np.isfinite(high).all() or (high < low).any():
                raise ValueError("Invalid mode-4 quantiles")

    def _action_array(self, action):
        result = np.asarray(action, dtype=np.float32).copy()
        if result.shape != (HORIZON, ACTION_DIM) or not np.isfinite(result).all():
            raise ValueError("Expected finite [40,47] action chunk")
        return result

    def normalize_action(self, action):
        result = self._action_array(action)
        if not np.isin(result[:, -2:], [0, 1]).all():
            raise ValueError("Training hand labels must be 0 or 1")
        result[:, :BODY_DIM] = self._normalize(result[:, :BODY_DIM], self.action_low, self.action_high)
        return result

    def denormalize_action(self, action):
        result = self._action_array(action)
        result[:, :BODY_DIM] = (np.clip(result[:, :BODY_DIM], -1, 1) + 1) / 2 * (
            self.action_high - self.action_low
        ) + self.action_low
        return result

    def to_commands(self, normalized_action, root_pose_world, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("Hand threshold must be in (0, 1)")
        world = transform_actions(self.denormalize_action(normalized_action), root_pose_world, to_world=True)
        world[:, -2:] = (world[:, -2:] >= threshold).astype(np.float32)
        return {"actions_world": world, "left_hand_close": world[:, -2:-1], "right_hand_close": world[:, -1:]}


class ScaleBFMMode4Dataset(SonicMujocoDataset):
    action_dim = ACTION_DIM
    action_columns = ("action.scalebfm",)
    extra_columns = (ANCHOR_KEY,)
    prompt_template = PROMPT_TEMPLATE
    expected_features = {
        "observation.state": 43,
        "observation.projected_gravity": 3,
        ANCHOR_KEY: 9,
        "action.scalebfm": ACTION_DIM,
    }

    def __init__(self, root, **kwargs):
        meta = Path(root) / "meta"
        if (meta / "scalebfm_prepared.json").exists():
            raise ValueError("Use the original H40 mode-4 dataset, not an H50/RTC20 prepared view")
        self.schema = json.loads((meta / "scalebfm.json").read_text())
        require_fields(
            self.schema,
            {
                **COMMON_CONTRACT,
                "action_dim": ACTION_DIM,
                "storage_frame": "world",
                "fps": 50,
                "body_target_offset_frames": 1,
                "rotation_6d": "first_two_rows_of_link_to_world_rotation_matrix_row_major",
            },
            "ScaleBFM schema",
        )
        modality = json.loads((meta / "modality.json").read_text())
        for index, name in enumerate((*BODY_NAMES, "left_hand_close", "right_hand_close")):
            start, width = (index * 9, 9) if index < 5 else (45 + index - 5, 1)
            require_fields(
                modality["action"][name],
                {
                    "original_key": "action.scalebfm",
                    "start": start,
                    "end": start + width,
                },
                f"action binding {name}",
            )
        for name, start, end in (
            ("left_leg", 0, 6),
            ("right_leg", 6, 12),
            ("waist", 12, 15),
            ("left_arm", 15, 22),
            ("left_hand", 22, 29),
            ("right_arm", 29, 36),
            ("right_hand", 36, 43),
        ):
            field = {"original_key": "observation.state", **modality["state"][name]}
            require_fields(field, {"original_key": "observation.state", "start": start, "end": end}, name)
        for name, width in (("projected_gravity", 3), ("root_pose_world", 9)):
            require_fields(
                modality["state"][name],
                {
                    "original_key": f"observation.{name}",
                    "start": 0,
                    "end": width,
                },
                name,
            )
        require_fields(modality["video"]["head_camera_left"], {"original_key": CAMERA}, "camera")
        super().__init__(root, **kwargs)
        if self.num_frames != 9 or self.ratio != 5:
            raise ValueError("ScaleBFM mode 4 requires 9 video frames, stride 5 and H40 statistics")

    def _make_normalizer(self, pretrained_norm_stats):
        if pretrained_norm_stats:
            return ScaleBFMMode4Normalizer(pretrained_norm_stats)
        meta = self.root / "meta"
        state = json.loads((meta / "stats.json").read_text())
        return ScaleBFMMode4Normalizer(
            {
                "state": {key: state[key] for key in ("observation.state", "observation.projected_gravity")},
                "relative": json.loads((meta / "relative_stats_heading_h40.json").read_text()),
                "scalebfm": self.schema,
            }
        )

    def raw_sample(self, index, images=True):
        raw = super().raw_sample(index, images=images)
        raw["root_pose_world"] = raw.pop(ANCHOR_KEY)
        raw["actions_world"] = raw["action"]
        # Row t already stores the achieved body pose at t+1. Do not shift again.
        raw["action"] = transform_actions(raw["actions_world"], raw["root_pose_world"])
        return raw
