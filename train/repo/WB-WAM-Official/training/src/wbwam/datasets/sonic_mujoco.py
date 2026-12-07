"""Read the workspace's SONIC LeRobot v2.1 episodes without rewriting them."""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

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


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def text_cache_path(root, prompt, context_len=192):
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return Path(root) / f"{digest}.t5_len{context_len}.sonic_mujoco_v1.pt"


def load_text_context(root, prompt, context_len=192):
    path = text_cache_path(root, prompt, context_len)
    if not path.is_file():
        raise FileNotFoundError(f"Missing text cache: {path}; run your WB-WAM launcher with --prepare-text")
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


def decode_frames(path, timestamps, fps):
    """Seek and decode actual RGB frames, refusing missing/misaligned video."""
    targets, inverse = np.unique(np.asarray(timestamps, dtype=np.float64), return_inverse=True)
    decoded = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        targets = targets + (stream.start_time or 0) * float(stream.time_base)
        container.seek(max(0, int(targets[0] / float(stream.time_base))), stream=stream)
        frames = (frame for frame in container.decode(stream) if frame.pts is not None)
        previous, current = None, next(frames, None)
        for target in targets:
            while current is not None and float(current.pts * stream.time_base) < target:
                previous, current = current, next(frames, None)
            candidates = [frame for frame in (previous, current) if frame is not None]
            best = min(candidates, key=lambda f: abs(float(f.pts * stream.time_base) - target), default=None)
            if best is None or abs(float(best.pts * stream.time_base) - target) > 0.5 / fps + 1e-3:
                raise ValueError(f"Video timestamp mismatch: {path}, target={target}")
            decoded.append(best.to_ndarray(format="rgb24"))
    return np.stack(decoded)[inverse]


class SonicMujocoDataset(Dataset):
    """50 Hz, 46 state channels, 66 action channels; windows never cross episodes.

    Only windows with all future video frames are sampled: upstream video loss
    has no per-frame padding mask. Proprio contains the current observation only.
    """

    action_dim = ACTION_DIM
    action_columns = ("action.motion_token", "action.left_hand_close", "action.right_hand_close")
    extra_columns = ()
    prompt_template = PROMPT_TEMPLATE
    expected_features = {
        "observation.state": 43,
        "observation.projected_gravity": 3,
        "action.motion_token": 64,
        "action.left_hand_close": 1,
        "action.right_hand_close": 1,
    }

    def __init__(
        self,
        root,
        text_embedding_cache_dir=None,
        num_frames=9,
        action_video_freq_ratio=5,
        video_size=(224, 224),
        context_len=192,
        use_text_embed_cache=True,
        is_training_set=True,
        val_set_proportion=0.0,
        pretrained_norm_stats=None,
    ):
        self.root = Path(root).resolve()
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.num_frames = int(num_frames)
        self.ratio = int(action_video_freq_ratio)
        if self.num_frames < 5 or (self.num_frames - 1) % 4 or self.ratio < 1:
            raise ValueError("Wan requires num_frames=4k+1 >=5 and a positive video stride")
        self.action_horizon = (self.num_frames - 1) * self.ratio
        if self.action_horizon > 1024:
            raise ValueError("Action horizon exceeds the ActionDiT RoPE table (1024)")
        self.video_size = tuple(map(int, video_size))
        if len(self.video_size) != 2 or any(x < 32 or x % 32 for x in self.video_size):
            raise ValueError("Image height and width must be positive multiples of 32")
        self.fps = self.info["fps"]
        if self.info["codebase_version"] != "v2.1" or self.fps != 50:
            raise ValueError("Expected a native 50 Hz G1 LeRobot v2.1 dataset")
        for name, dim in self.expected_features.items():
            if self.info["features"][name]["shape"] != [dim]:
                raise ValueError(f"Unexpected feature dimensions for {name}")
        if self.info["features"][CAMERA]["dtype"] != "video":
            raise ValueError(f"Missing video feature: {CAMERA}")
        if val_set_proportion != 0 or not is_training_set:
            raise ValueError("This recipe uses all episodes for training and disables in-training evaluation")
        self.val_set_proportion = 0.0
        self.tasks = {int(x["task_index"]): x["task"] for x in read_jsonl(self.root / "meta/tasks.jsonl")}
        discarded = set(self.info.get("discarded_episode_indices", []))
        all_episodes = read_jsonl(self.root / "meta/episodes.jsonl")
        self.episodes = [
            e for e in all_episodes if e["episode_index"] not in discarded and e["length"] > self.action_horizon
        ]
        ids = [e["episode_index"] for e in self.episodes]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("No valid training windows or duplicate episode indices")
        self.ends = np.cumsum([e["length"] - self.action_horizon for e in self.episodes])
        self.context_len = int(context_len)
        self.text_cache = text_embedding_cache_dir
        self.use_text_embed_cache = use_text_embed_cache
        self.normalizer = self._make_normalizer(pretrained_norm_stats)
        self._episode_cache = OrderedDict()
        self._text_cache = OrderedDict()

    def unique_prompts(self):
        return sorted({self.prompt_template.format(task=task) for task in self.tasks.values()})

    def _make_normalizer(self, pretrained_norm_stats):
        return SonicNormalizer(pretrained_norm_stats or self.root / "meta/stats.json")

    def path(self, kind, episode_id):
        return self.root / self.info[f"{kind}_path"].format(
            episode_chunk=episode_id // self.info["chunks_size"], episode_index=episode_id, video_key=CAMERA
        )

    def _read_episode(self, episode):
        eid = episode["episode_index"]
        if eid in self._episode_cache:
            self._episode_cache.move_to_end(eid)
            return self._episode_cache[eid]
        columns = [
            "observation.state",
            "observation.projected_gravity",
            *self.action_columns,
            *self.extra_columns,
            "timestamp",
            "task_index",
        ]
        table = pq.read_table(self.path("data", eid), columns=columns)
        if len(table) != episode["length"]:
            raise ValueError(f"Episode {eid}: parquet length differs from metadata")
        values = {k: np.asarray(table[k].to_pylist()).reshape(len(table), -1) for k in columns}
        state = np.concatenate(
            [values["observation.state"][:, STATE_ORDER], values["observation.projected_gravity"]], axis=-1
        ).astype(np.float32)
        action = np.concatenate([values[k] for k in self.action_columns], axis=-1).astype(np.float32)
        times = values["timestamp"].ravel()
        tasks = values["task_index"].ravel().astype(np.int64)
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Nonfinite numerical data in episode {eid}")
        for key, width in self.expected_features.items():
            if values[key].shape != (len(table), width) or not np.isfinite(values[key]).all():
                raise ValueError(f"Invalid {key} in episode {eid}")
        if not np.isin(action[:, -2:], [0, 1]).all():
            raise ValueError(f"Nonbinary hand labels in episode {eid}")
        if (
            not np.isfinite(times).all()
            or (times < 0).any()
            or not np.allclose(np.diff(times), 1 / self.fps, atol=1e-4, rtol=0)
        ):
            raise ValueError(f"Incorrect timestamps in episode {eid}")
        if any(int(t) not in self.tasks for t in np.unique(tasks)):
            raise ValueError(f"Unknown task in episode {eid}")
        result = {"state": state, "action": action, "times": times, "tasks": tasks}
        result.update({key: values[key].astype(np.float32) for key in self.extra_columns})
        self._episode_cache[eid] = result
        if len(self._episode_cache) > 2:
            self._episode_cache.popitem(last=False)
        return result

    def __len__(self):
        return int(self.ends[-1])

    def raw_sample(self, index, images=True):
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = int(np.searchsorted(self.ends, index, side="right"))
        start = int(index - (self.ends[pos - 1] if pos else 0))
        episode = self.episodes[pos]
        values = self._read_episode(episode)
        state, action, times, tasks = (values[key] for key in ("state", "action", "times", "tasks"))
        result = {
            "state": state[start].copy(),
            "action": action[start : start + self.action_horizon].copy(),
            "episode_index": episode["episode_index"],
            "frame_index": start,
            "prompt": self.prompt_template.format(task=self.tasks[int(tasks[start])]),
        }
        result.update({key: values[key][start].copy() for key in self.extra_columns})
        if images:
            indices = start + np.arange(self.num_frames) * self.ratio
            result["frames"] = decode_frames(
                self.path("video", episode["episode_index"]), times[indices], self.fps
            )
            result["video_frame_indices"] = indices
        return result

    def __getitem__(self, index):
        raw = self.raw_sample(index)
        sample = {
            "video": preprocess_images(raw["frames"], self.video_size),
            "proprio": torch.from_numpy(self.normalizer.normalize_state(raw["state"]))[None],
            "action": torch.from_numpy(self.normalizer.normalize_action(raw["action"])),
            "image_is_pad": torch.zeros(self.num_frames, dtype=torch.bool),
            "action_is_pad": torch.zeros(self.action_horizon, dtype=torch.bool),
            "action_dim_is_pad": torch.zeros(self.action_horizon, self.action_dim, dtype=torch.bool),
            "has_video": torch.tensor(True),
            **{k: raw[k] for k in ["episode_index", "frame_index", "prompt"]},
        }
        if self.use_text_embed_cache:
            if raw["prompt"] not in self._text_cache:
                self._text_cache[raw["prompt"]] = load_text_context(
                    self.text_cache, raw["prompt"], self.context_len
                )
                if len(self._text_cache) > 8:
                    self._text_cache.popitem(last=False)
            sample["context"], sample["context_mask"] = self._text_cache[raw["prompt"]]
        return sample
