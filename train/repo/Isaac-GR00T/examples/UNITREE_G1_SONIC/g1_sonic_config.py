"""Bind the official G1 SONIC embodiment to this LeRobot dataset's fields.

All temporal sampling, action representations and model processing remain the
official UNITREE_G1_SONIC configuration. Import via --modality-config-path.
"""

from copy import deepcopy

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag


EMBODIMENT = EmbodimentTag.UNITREE_G1_SONIC
MODALITIES = deepcopy(MODALITY_CONFIGS[EMBODIMENT.value])
MODALITIES["video"].modality_keys = ["head_camera_left"]
MODALITIES["action"].modality_keys = ["motion_token", "left_hand_close", "right_hand_close"]
# This embodiment is already registered upstream; replace its field binding.
MODALITY_CONFIGS[EMBODIMENT.value] = MODALITIES
