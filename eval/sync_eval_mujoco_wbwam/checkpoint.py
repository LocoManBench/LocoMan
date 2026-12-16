"""Resolve SONIC training states and standalone inference exports with their training statistics."""
import hashlib
import json
from pathlib import Path
import re
from typing import NamedTuple
import zipfile

import numpy as np
import yaml

from .paths import PACKAGE, TEXT_CACHE

PROMPT_TEMPLATE = (
    "The task is: {task}\n"
    "The video is recorded from the left head camera of a Unitree G1 robot in MuJoCo.\n"
    "The proprioceptive input contains 43 joint positions and projected gravity. "
    "The predicted action controls the body through a 64-dimensional SONIC motion token "
    "and one binary close command for each hand (0=open, 1=closed)."
)

# Fingerprint of the evaluated q01/q99 channels in the six-category LeRobot release's meta/stats.json.
SIX_CATEGORY_QUANTILES = "702472dbf1ee499c475182d5fb2b4f39e34769e4284cdef493d98f32791dc753"
# Same channels in data/sonic_six_mujoco_left/meta/stats.json.
MUJOCO_LEFT_QUANTILES = "df27c3f21799f883d4a821bbc5e19e64b6a847b11ca4580ae608a6db20ff003b"
# Same channels in data/sonic_six_isaacsim_left/meta/stats.json.
ISAACSIM_LEFT_QUANTILES = "e1b9ba2d154352e295ed085cd24692276d9d8890916a1b4fd3a686db0049781c"


class Checkpoint(NamedTuple):
    path: Path
    weights: Path
    step: int

    @property
    def run_dir(self):
        return self.path.parent if self.path == self.weights else self.path.parents[2]


def resolve(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    standalone = checkpoint.suffix == ".pt"
    match = re.fullmatch(r"step_(\d{6})", checkpoint.stem if standalone else checkpoint.name)
    if match is None or (not standalone and checkpoint.parent.name != "state"):
        raise ValueError("Expected checkpoints/state/step_XXXXXX or a standalone step_XXXXXX.pt")
    step = int(match[1])
    weights = checkpoint
    if not standalone:
        complete = json.loads((checkpoint / "complete.json").read_text())
        progress = json.loads((checkpoint / "trainer_state.json").read_text())
        if complete.get("step") != step or progress.get("global_step") != step:
            raise ValueError("Checkpoint completion marker and training step disagree")
        weights = checkpoint.parent.parent / "weights" / f"step_{step:06d}.pt"
    if not weights.is_file() or weights.stat().st_size < 1024**3:
        raise ValueError(f"Missing/incomplete paired inference weights: {weights}")
    return Checkpoint(checkpoint, weights, step)


def tensor_header(path):
    """Fingerprint PyTorch ZIP structure without materializing model tensors."""
    with zipfile.ZipFile(path) as archive:
        entries = [(v.filename, v.file_size, v.CRC) for v in archive.infolist()]
        if not any(name.endswith("/data.pkl") for name, _, _ in entries):
            raise ValueError("Expected a torch.save ZIP checkpoint")
    return entries, hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def metadata_paths(checkpoint):
    files = resolve(checkpoint)
    markers = [] if files.path == files.weights else [files.path / "complete.json", files.path / "trainer_state.json"]
    return [*markers, files.run_dir / "config.yaml", files.run_dir / "dataset_stats.json"]


def quantile_fingerprint(stats):
    digest = hashlib.sha256()
    for key, width in (("observation.state", 43), ("observation.projected_gravity", 3), ("action.motion_token", 64)):
        q = np.asarray([stats[key]["q01"], stats[key]["q99"]], dtype="<f4")
        if q.shape != (2, width) or not np.isfinite(q).all() or (q[0] > q[1]).any():
            raise ValueError(f"Invalid normalization quantiles for {key}")
        digest.update(q.tobytes())
    return digest.hexdigest()


def text_cache_path(root, instruction):
    digest = hashlib.sha256(PROMPT_TEMPLATE.format(task=instruction).encode()).hexdigest()
    return Path(root) / f"{digest}.t5_len192.sonic_mujoco_v1.pt"


def validate(checkpoint, variant=None, *, prompts=None):
    from eval.sync_eval_mujoco.dataset import profiles
    from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT
    files = resolve(checkpoint)
    run = files.run_dir
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if variant not in (None, "sonic_1_1"):
        raise ValueError(f"Unsupported WBWAM variant: {variant}")
    variant = "sonic_1_1"
    training_source = Path(cfg["data"]["root"])
    if training_source.parts[-2:] == (variant, "lerobot_mujoco"):
        dataset = variant
        expected_quantiles = quantile_fingerprint(json.loads((PACKAGE / "normalization.json").read_text()))
    elif training_source.parts[-2:] == ("sonic_six_categories_500_20261204", "lerobot"):
        dataset = training_source.parent.name
        expected_quantiles = SIX_CATEGORY_QUANTILES
    elif (training_source.name in {"sonic_six_isaacsim_left", "sonic_fpv_task_bound_20261210"}
          or training_source.parts[-2:] == ("sonic_fpv_task_bound_20261210", "lerobot")):
        dataset = "sonic_six_isaacsim_left"
        expected_quantiles = ISAACSIM_LEFT_QUANTILES
    elif (training_source.name == "sonic_six_mujoco_left"
          or training_source.parts[-2:] == ("sonic_six_mujoco_left", "lerobot")):
        dataset = "sonic_six_mujoco_left"
        expected_quantiles = MUJOCO_LEFT_QUANTILES
    else:
        raise ValueError(f"WBWAM checkpoint training data differs from {variant}: {training_source}")
    for key, expected in dict(num_frames=9, action_video_freq_ratio=5,
                              video_size=[224, 224], context_len=192).items():
        if cfg["data"].get(key) != expected:
            raise ValueError(f"Unsupported WBWAM training data setting {key}")
    model = cfg["model"]
    if (model["_target_"] != "wbwam.sonic_initialization.create_sonic_model"
            or model["proprio_dim"] != 46 or model["action_dit_config"]["action_dim"] != 66
            or model["video_dit_config"]["video_attention_mask_mode"] != "first_frame_causal"
            or cfg["mixed_precision"] != "bf16" or model["load_text_encoder"]
            or not model["skip_dit_load_from_pretrain"]):
        raise ValueError("Expected the trained 46D/66D BF16 SONIC WBWAM architecture")
    saved = json.loads((run / "dataset_stats.json").read_text())
    if quantile_fingerprint(saved) != expected_quantiles:
        raise ValueError(f"Saved normalization differs from training dataset {dataset}")
    if prompts is None:
        prompts = {p["prompt"] for p in profiles(DEFAULT_EVAL_ROOT).values()}
    for prompt in prompts:
        path = text_cache_path(TEXT_CACHE, prompt)
        if not path.is_file():
            raise ValueError(f"Missing WBWAM text embedding: {path}")
    _, header_hash = tensor_header(files.weights)
    stat = files.weights.stat()
    return dict(variant=variant, checkpoint=str(files.path), weights=str(files.weights), run_dir=str(run),
                training_dataset=dataset, step=files.step, action_horizon=40, action_dim=66,
                state_dim=46, model_state_dim=46, fps=50, num_steps=int(cfg["eval_num_inference_steps"]),
                action_infer_mode="first_frame", weights_size=stat.st_size,
                weights_mtime_ns=stat.st_mtime_ns, weights_header_sha256=header_hash)


def prepare(checkpoint, unused=None, *, prompts=None):
    from .weight_cache import ensure_cached
    contract = validate(checkpoint, prompts=prompts)
    ensure_cached(contract["weights"])
    return contract
