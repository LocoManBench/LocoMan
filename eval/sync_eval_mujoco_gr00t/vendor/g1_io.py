"""G1 wire format around the unmodified official GR00T policy.

Images, states and continuous action predictions are processed by Gr00tPolicy.
Only decoded hand commands are thresholded for the external binary interface.
"""

from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np


# Slices in the dataset's original observation.state (43 joint positions).
JOINT_SLICES = {
    "left_leg": slice(0, 6),
    "right_leg": slice(6, 12),
    "waist": slice(12, 15),
    "left_arm": slice(15, 22),
    "right_arm": slice(29, 36),
    "left_hand": slice(22, 29),
    "right_hand": slice(36, 43),
}
ACTION_WIDTHS = {"motion_token": 64, "left_hand_close": 1, "right_hand_close": 1}


def make_observation(left_rgb, joint_positions, projected_gravity, instruction):
    """Build one official batched observation from raw RGB + 43 DOF + gravity.

    No resize, normalization, state tokenization or augmentation is done here.
    Joint order is the original observation.state order in meta/modality.json.
    """
    image = np.asarray(left_rgb)
    joints = np.asarray(joint_positions, dtype=np.float32)
    gravity = np.asarray(projected_gravity, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("left_rgb must be an H x W x 3 uint8 RGB image")
    if joints.shape != (43,) or gravity.shape != (3,):
        raise ValueError("Expected 43 joint positions and a 3D projected gravity vector")
    if not np.isfinite(joints).all() or not np.isfinite(gravity).all():
        raise ValueError("State must contain finite values")
    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string")
    states = {key: joints[index][None, None] for key, index in JOINT_SLICES.items()}
    states["projected_gravity"] = gravity[None, None]
    return {
        "video": {"head_camera_left": image[None, None]},
        "state": states,
        "language": {"annotation.human.task_description": [[instruction]]},
    }


def binary_hand_actions(decoded_actions):
    """Apply 0.5 threshold AFTER official action denormalization (0=open, 1=close)."""
    result = {}
    batch_size = None
    for key, width in ACTION_WIDTHS.items():
        value = np.asarray(decoded_actions[key], dtype=np.float32)
        if value.ndim != 3 or value.shape[1:] != (40, width):
            raise ValueError(f"{key} must have shape (batch, 40, {width}), got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{key} contains non-finite predictions")
        if batch_size is not None and value.shape[0] != batch_size:
            raise ValueError("Action fields must have the same batch size")
        batch_size = value.shape[0]
        result[key] = value if key == "motion_token" else (value >= 0.5).astype(np.float32)
    return result


def pack_action(decoded_actions):
    """Return (batch, 40, 66): 64 SONIC values, left 0/1, right 0/1."""
    actions = binary_hand_actions(decoded_actions)
    return np.concatenate([actions[key] for key in ACTION_WIDTHS], axis=-1)


class G1SonicPolicy(Gr00tPolicy):
    """Official policy with binary hand commands at its external output boundary."""

    def __init__(self, model_path, *, device="cuda:0", strict=True):
        super().__init__("unitree_g1_sonic", model_path, device=device, strict=strict)
        if self.modality_configs["video"].modality_keys != ["head_camera_left"]:
            raise ValueError("Use a checkpoint finetuned with g1_sonic_config.py")
        if self.modality_configs["action"].modality_keys != list(ACTION_WIDTHS):
            raise ValueError("Checkpoint must predict motion_token and two hand close values")
        expected_states = [*JOINT_SLICES, "projected_gravity"]
        if self.modality_configs["state"].modality_keys != expected_states:
            raise ValueError("Checkpoint must use the 43-DOF + projected-gravity state")
        if self.modality_configs["action"].delta_indices != list(range(40)):
            raise ValueError("Checkpoint must predict 40 consecutive action steps")

    def _get_action(self, observation, options=None):
        decoded, info = super()._get_action(observation, options)
        return binary_hand_actions(decoded), info

    def predict(self, left_rgb, joint_positions, projected_gravity, instruction):
        observation = make_observation(left_rgb, joint_positions, projected_gravity, instruction)
        actions, _ = self.get_action(observation)
        return pack_action(actions)[0]
