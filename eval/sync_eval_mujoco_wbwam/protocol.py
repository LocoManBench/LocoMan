"""Validate the trained RGB/state/action contract without loading PyTorch."""
import numpy as np

STATE_FIELDS = ["left_leg", "right_leg", "waist", "left_arm", "right_arm",
                "left_hand", "right_hand", "projected_gravity"]
STATE_WIDTHS = [6, 6, 3, 7, 7, 7, 7, 3]
ACTION_FIELDS = ["motion_token", "left_hand_close", "right_hand_close"]
POLICY_NAME = "wbwam_g1_sonic"


def validate_observation(observation):
    image = np.asarray(observation["image"])
    state = np.asarray(observation["state"], dtype=np.float32)
    prompt = observation["prompt"]
    if image.shape != (376, 672, 3) or image.dtype != np.uint8:
        raise ValueError("WBWAM requires 376x672 RGB uint8 from head_camera_left")
    if state.shape != (46,) or not np.isfinite(state).all():
        raise ValueError("WBWAM requires 46 finite, unnormalized state values")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Task instruction must be nonempty")
    return {"image": image, "state": state, "prompt": prompt}


def wire_observation(observation):
    state = []
    for name, width in zip(STATE_FIELDS, STATE_WIDTHS):
        value = np.asarray(observation["state"][name])
        if value.shape != (1, 1, width):
            raise ValueError(f"Invalid state field {name}: {value.shape}")
        state.append(value[0, 0])
    return validate_observation({
        "image": np.asarray(observation["video"]["head_camera_left"])[0, 0],
        "state": np.concatenate(state),
        "prompt": observation["language"]["annotation.human.task_description"][0][0],
    })


def validate_metadata(metadata):
    expected = {
        "policy": POLICY_NAME, "state_dim": 46, "action_dim": 66, "fps": 50,
        "state_fields": STATE_FIELDS, "action_fields": ACTION_FIELDS,
        "camera_fields": ["head_camera_left"], "binary_hands": True, "rtc_enabled": False,
        "action_infer_mode": "first_frame", "image_size": [224, 224],
    }
    for name, value in expected.items():
        if metadata.get(name) != value:
            raise ValueError(f"Incompatible WBWAM server metadata {name}: {metadata.get(name)!r}")
    horizon = metadata.get("action_horizon")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Invalid server action_horizon")
    if not isinstance(metadata.get("checkpoint"), str) or not metadata["checkpoint"]:
        raise ValueError("Server must identify its checkpoint")
    return horizon


def validate_action(action, horizon):
    for name, width in zip(ACTION_FIELDS, (64, 1, 1)):
        values = np.asarray(action[name], dtype=np.float32)
        if values.shape != (horizon, width) or not np.isfinite(values).all():
            raise ValueError(f"Invalid action {name}: {values.shape}")
        if name == "motion_token":
            if np.abs(values).max() > 1.25:
                raise ValueError("Motion token exceeds the existing SONIC bound of 1.25")
        elif not np.isin(values, (0, 1)).all():
            raise ValueError("Hand commands must be binary 0/1")
    return action
