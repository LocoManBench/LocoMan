"""Reference pose selection around the native end-effector pose implementation."""

from gr00t.data.state_action.pose import EndEffectorPose
from gr00t.data.types import ActionFormat
import numpy as np


def action_reference_pose(state, action_format: ActionFormat, reference_frame="full"):
    if reference_frame == "full":
        return EndEffectorPose.from_action_format(state, action_format)
    if reference_frame != "xy_heading" or action_format != ActionFormat.XYZ_ROT6D:
        raise ValueError("xy_heading reference requires xyz+rot6d")
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (9,) or not np.isfinite(state).all():
        raise ValueError("Heading reference must be a finite 9D world pose")
    rows = state[3:].reshape(2, 3)
    if np.linalg.norm(rows[0]) < 1e-8 or np.linalg.norm(np.cross(*rows)) < 1e-8:
        raise ValueError("Degenerate rot6d heading reference")
    pose = EndEffectorPose.from_action_format(state, action_format)
    forward = pose.rotation_matrix[:2, 0]
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("Heading is undefined for a vertical pelvis forward axis")
    yaw = np.arctan2(forward[1], forward[0])
    c, s = np.cos(yaw), np.sin(yaw)
    # World z up; keep xy, discard pelvis height/roll/pitch. One anchor per chunk.
    heading = np.array([state[0], state[1], 0.0, c, -s, 0.0, s, c, 0.0])
    return EndEffectorPose.from_action_format(heading, action_format)
