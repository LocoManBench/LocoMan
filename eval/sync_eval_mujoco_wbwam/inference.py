"""Use the training model, preprocessing, text embeddings and action decoder."""
import json
import os
from pathlib import Path

import torch
import yaml

from .paths import BASE_MODELS, TEXT_CACHE, WBWAM
import sys
from .checkpoint import validate, metadata_paths, text_cache_path
from .deployment import hashes, model_sources
from .protocol import (POLICY_NAME, STATE_FIELDS, ACTION_FIELDS,
                       validate_action, validate_observation)
from .weight_cache import ensure_cached


class WBWAMPolicy:
    def __init__(self, checkpoint, prompts, *, device="cuda:0", num_steps=10, variant=None):
        sys.path.insert(0, str(WBWAM))
        from wbwam.datasets.sonic_mujoco import SonicNormalizer, load_text_context, preprocess_images, PROMPT_TEMPLATE
        from wbwam.sonic_initialization import SonicWBWAM
        from wbwam.runtime import _create_wbwam_idm_from_cls
        contract = validate(checkpoint, variant, prompts=prompts)
        run = Path(contract["run_dir"])
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(BASE_MODELS)
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        kwargs = dict(cfg["model"])
        for name in ("_target_", "initial_checkpoint", "initialization_report"):
            kwargs.pop(name, None)
        self.device = torch.device(device)
        self.horizon, self.num_steps = 40, int(num_steps)
        self.preprocess_images = preprocess_images
        self.normalizer = SonicNormalizer(run / "dataset_stats.json")
        self.prompts = {prompt: load_text_context(TEXT_CACHE,
                                                PROMPT_TEMPLATE.format(task=prompt))
                        for prompt in prompts}
        weights, cache_manifest = ensure_cached(contract["weights"])
        # Same factory/class as training. Skip the obsolete warm-start copy;
        # every trained MoT/proprio tensor is replaced with strict=True below.
        self.model = _create_wbwam_idm_from_cls(SonicWBWAM, **kwargs,
                                               device=device, model_dtype=torch.bfloat16)
        payload = self.model.load_checkpoint(str(weights), strict=True)
        if payload.get("step") != contract["step"]:
            raise ValueError(f"Wrong inference checkpoint step: {payload.get('step')}")
        del payload
        self.model.eval()
        self.metadata = dict(
            policy=POLICY_NAME, sonic_variant=contract["variant"], checkpoint=str(Path(checkpoint).resolve()),
            weights=contract["weights"], step=contract["step"], training_dataset=contract["training_dataset"],
            state_dim=46, action_dim=66, action_horizon=40,
            fps=50, state_fields=STATE_FIELDS, action_fields=ACTION_FIELDS, camera_fields=["head_camera_left"],
            binary_hands=True, rtc_enabled=False, request_seed_supported=True, num_steps=self.num_steps,
            denoise_mode="sync", inference_mode="sync", action_infer_mode="first_frame", image_size=[224, 224],
            model_source_sha256=hashes(model_sources()), checkpoint_metadata_sha256=hashes(metadata_paths(checkpoint)),
            text_cache_sha256=hashes([text_cache_path(TEXT_CACHE, p) for p in prompts]),
            weights_cache_sha256=json.loads(cache_manifest.read_text())["sha256"],
        )
        self.metadata["model_source_sha256"].update(hashes([cache_manifest]))

    @torch.inference_mode()
    def infer(self, observation):
        seed = observation.get("_request_seed")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Each query requires an independent nonnegative 63-bit seed")
        obs = validate_observation(observation)
        if obs["prompt"] not in self.prompts:
            raise ValueError("Instruction differs from prepared evaluation prompts")
        context, mask = self.prompts[obs["prompt"]]
        # ObservationBuilder already emits the training STATE_ORDER. Reordering
        # this canonical state a second time would exchange right arm/left hand.
        result = self.model.infer_action(
            prompt=None, input_image=self.preprocess_images([obs["image"]], (224, 224))[:, 0].unsqueeze(0),
            proprio=torch.from_numpy(self.normalizer.normalize_state(obs["state"])),
            context=context, context_mask=mask, action_horizon=40, num_video_frames=9,
            num_inference_steps=self.num_steps, seed=seed, action_infer_mode="first_frame",
        )
        actions = self.normalizer.to_commands(result["action"].float().cpu().numpy())
        return validate_action(actions, self.horizon)
