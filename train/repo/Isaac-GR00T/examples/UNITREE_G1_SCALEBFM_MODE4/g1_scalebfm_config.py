"""G1 ScaleBFM mode 4: left RGB + 46D state -> H40 five-body poses + two hands."""

from copy import deepcopy

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


EMBODIMENT = EmbodimentTag.NEW_EMBODIMENT
BODY_NAMES = (
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
HAND_NAMES = ("left_hand_close", "right_hand_close")
ACTION_KEYS = [*BODY_NAMES, *HAND_NAMES]
HORIZON = 40
ANCHOR_KEY = "root_pose_world"
OUTPUT_FRAME = "pelvis_at_observation_time_xy_heading"
MODALITIES = deepcopy(MODALITY_CONFIGS[EmbodimentTag.UNITREE_G1_SONIC.value])
MODALITIES["video"].modality_keys = ["head_camera_left"]
MODALITIES["action"] = ModalityConfig(
    delta_indices=list(range(HORIZON)),
    modality_keys=ACTION_KEYS,
    action_configs=[
        ActionConfig(
            rep=ActionRepresentation.RELATIVE,
            type=ActionType.EEF,
            format=ActionFormat.XYZ_ROT6D,
            state_key=ANCHOR_KEY,
            reference_frame="xy_heading",
        )
        for _ in BODY_NAMES
    ]
    + [
        ActionConfig(ActionRepresentation.ABSOLUTE, ActionType.NON_EEF, ActionFormat.DEFAULT)
        for _ in HAND_NAMES
    ],
)
MODALITY_CONFIGS[EMBODIMENT.value] = MODALITIES
