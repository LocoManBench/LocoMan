"""Load a trained SONIC weight checkpoint and return the existing 66-channel commands."""

import os
from pathlib import Path

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

from wbwam.datasets.sonic_mujoco import (
    PROMPT_TEMPLATE,
    STATE_ORDER,
    SonicNormalizer,
    load_text_context,
    preprocess_images,
)


class SonicPolicy:
    def __init__(self, run_dir, checkpoint, device="cuda:0"):
        run_dir = Path(run_dir)
        cfg = OmegaConf.load(run_dir / "config.yaml")
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(cfg.base_model_path)
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        cfg.model.initialization_report = None
        self.model = instantiate(cfg.model, device=device, model_dtype=torch.bfloat16)
        self.model.load_checkpoint(checkpoint, strict=True)
        self.model.eval()
        self.normalizer = SonicNormalizer(run_dir / "dataset_stats.json")
        self.text_cache = cfg.data.text_embedding_cache_dir
        self.video_size = cfg.data.video_size
        self.num_frames = int(cfg.data.num_frames)
        self.horizon = (self.num_frames - 1) * int(cfg.data.action_video_freq_ratio)

    @torch.inference_mode()
    def predict(self, image, joint_positions, projected_gravity, instruction, num_steps=10, seed=42):
        joints = np.asarray(joint_positions, dtype=np.float32)
        gravity = np.asarray(projected_gravity, dtype=np.float32)
        if joints.shape != (43,) or gravity.shape != (3,):
            raise ValueError(
                "Expected 43 joint positions in observation.state order and 3 projected-gravity values"
            )
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected the current left RGB image as HxWx3 uint8")
        state = np.concatenate([joints[STATE_ORDER], gravity])
        prompt = PROMPT_TEMPLATE.format(task=instruction)
        context, mask = load_text_context(self.text_cache, prompt)
        result = self.model.infer_action(
            prompt=None,
            input_image=preprocess_images([image], self.video_size)[:, 0].unsqueeze(0),
            proprio=torch.from_numpy(self.normalizer.normalize_state(state)),
            context=context,
            context_mask=mask,
            action_horizon=self.horizon,
            num_video_frames=self.num_frames,
            num_inference_steps=num_steps,
            seed=seed,
            action_infer_mode="first_frame",
        )
        return self.normalizer.to_commands(result["action"].float().cpu().numpy())
