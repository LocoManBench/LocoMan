"""SONIC preprocessing, normalization and cached text used during inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

STATE_ORDER = list(range(22)) + list(range(29, 36)) + list(range(22, 29)) + list(range(36, 43))
STATE_DIM = 46
ACTION_DIM = 66
CAMERA = "observation.images.head_camera_left"
PROMPT_TEMPLATE = (
    "The task is: {task}\n"
    "The video is recorded from the left head camera of a Unitree G1 robot in MuJoCo.\n"
    "The proprioceptive input contains 43 joint positions and projected gravity. "
    "The predicted action controls the body through a 64-dimensional SONIC motion token "
    "and one binary close command for each hand (0=open, 1=closed)."
)


def text_cache_path(root, prompt, context_len=192):
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return Path(root) / f"{digest}.t5_len{context_len}.sonic_mujoco_v1.pt"


def load_text_context(root, prompt, context_len=192):
    path = text_cache_path(root, prompt, context_len)
    if not path.is_file():
        raise FileNotFoundError(f"Missing text cache: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    context, mask = payload["context"], payload["mask"].bool()
    if context.shape != (context_len, 4096) or mask.shape != (context_len,):
        raise ValueError(f"Invalid text cache shape in {path}")
    if not torch.isfinite(context).all() or not mask.any():
        raise ValueError(f"Invalid text embedding in {path}")
    # Follow upstream WB text conditioning: zero padding, then attend to all slots.
    context = context.clone().masked_fill(~mask[:, None], 0)
    return context, torch.ones_like(mask)


class SonicNormalizer:
    """Same q01/q99 normalization and binary hand interface as MotionWAM."""

    def __init__(self, stats):
        if isinstance(stats, (str, Path)):
            stats = json.loads(Path(stats).read_text())
        self.source_stats = stats
        self.state_low = np.concatenate(
            [
                np.asarray(stats["observation.state"]["q01"])[STATE_ORDER],
                stats["observation.projected_gravity"]["q01"],
            ]
        ).astype(np.float32)
        self.state_high = np.concatenate(
            [
                np.asarray(stats["observation.state"]["q99"])[STATE_ORDER],
                stats["observation.projected_gravity"]["q99"],
            ]
        ).astype(np.float32)
        self.action_low = np.asarray(stats["action.motion_token"]["q01"], dtype=np.float32)
        self.action_high = np.asarray(stats["action.motion_token"]["q99"], dtype=np.float32)
        for low, high, dim in [
            (self.state_low, self.state_high, STATE_DIM),
            (self.action_low, self.action_high, 64),
        ]:
            if low.shape != (dim,) or high.shape != (dim,):
                raise ValueError("Normalization statistics have incorrect dimensions")
            if not np.isfinite(low).all() or not np.isfinite(high).all() or (high < low).any():
                raise ValueError("Invalid normalization quantiles")

    @staticmethod
    def _normalize(value, low, high):
        span = high - low
        result = 2 * (value - low) / np.maximum(span, 1e-6) - 1
        return np.where(span > 1e-6, np.clip(result, -1, 1), 0).astype(np.float32)

    def normalize_state(self, state):
        state = np.asarray(state, dtype=np.float32)
        if state.shape[-1] != STATE_DIM or not np.isfinite(state).all():
            raise ValueError("Expected finite 46-channel state")
        return self._normalize(state, self.state_low, self.state_high)

    def normalize_action(self, action):
        result = np.asarray(action, dtype=np.float32).copy()
        if result.shape[-1] != ACTION_DIM or not np.isfinite(result).all():
            raise ValueError("Expected finite 66-channel action")
        if not np.isin(result[..., 64:], [0, 1]).all():
            raise ValueError("Training hand labels must be 0 or 1")
        result[..., :64] = self._normalize(result[..., :64], self.action_low, self.action_high)
        return result

    def denormalize_action(self, action):
        result = np.asarray(action, dtype=np.float32).copy()
        if result.shape[-1] != ACTION_DIM or not np.isfinite(result).all():
            raise ValueError("Expected finite 66-channel action prediction")
        result[..., :64] = (np.clip(result[..., :64], -1, 1) + 1) / 2 * (
            self.action_high - self.action_low
        ) + self.action_low
        return result

    def to_commands(self, normalized_action, threshold=0.5):
        if not 0 < threshold < 1:
            raise ValueError("Hand threshold must be in (0, 1)")
        raw = self.denormalize_action(normalized_action)
        return {
            "motion_token": raw[..., :64],
            "left_hand_close": (raw[..., 64:65] >= threshold).astype(np.float32),
            "right_hand_close": (raw[..., 65:66] >= threshold).astype(np.float32),
        }


def preprocess_images(frames, video_size=(224, 224)):
    """Aspect-preserving resize with black padding, shared by train and inference."""
    height, width = map(int, video_size)
    result = []
    for frame in frames:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
        scale = min(width / image.width, height / image.height)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BILINEAR
        )
        canvas = Image.new("RGB", (width, height))
        canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
        result.append(np.asarray(canvas))
    return torch.from_numpy(np.stack(result).copy()).permute(3, 0, 1, 2).float() / 127.5 - 1
