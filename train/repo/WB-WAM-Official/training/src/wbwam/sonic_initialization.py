"""Strictly reuse WB-WAM's two pretrained experts across the SONIC I/O change."""

import json
import os
from pathlib import Path

import torch

from wbwam.models.wan22.wbwam_optional_idm import WBWAMOptionalIDM
from wbwam.runtime import _create_wbwam_idm_from_cls

RESET_MOT_KEYS = frozenset(
    {
        "mixtures.action.action_encoder.weight",
        "mixtures.action.action_encoder.bias",
        "mixtures.action.head.weight",
        "mixtures.action.head.bias",
    }
)


def compatible_backbone(source, target):
    """Fail closed on any missing, extra or incompatible backbone parameter."""
    missing, extra = set(target) - set(source), set(source) - set(target)
    if missing or extra:
        raise ValueError(f"Checkpoint key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    mismatch = {
        k: (tuple(source[k].shape), tuple(target[k].shape))
        for k in target
        if k not in RESET_MOT_KEYS and source[k].shape != target[k].shape
    }
    if mismatch:
        raise ValueError(f"Unexpected backbone shape mismatch: {mismatch}")
    if not RESET_MOT_KEYS <= set(source):
        raise ValueError("Checkpoint does not contain the expected WB-WAM action interfaces")
    return {k: v for k, v in source.items() if k not in RESET_MOT_KEYS}


def load_official_pretrain(model, path):
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not {"mot", "proprio_encoder"} <= payload.keys():
        raise ValueError("Expected an official WB-WAM checkpoint with both experts and proprio encoder")
    source = payload["mot"]
    if source["mixtures.action.action_encoder.weight"].shape[1] != 96:
        raise ValueError(
            "Warm start expects the official 96-dimensional action space; use --resume for a local run"
        )
    if tuple(payload["proprio_encoder"]["weight"].shape) != (4096, 96):
        raise ValueError("Unexpected official proprio encoder shape")
    compatible = compatible_backbone(source, model.mot.state_dict())
    result = model.mot.load_state_dict(compatible, strict=False)
    if set(result.missing_keys) != RESET_MOT_KEYS or result.unexpected_keys:
        raise RuntimeError(f"Unplanned initialization: {result}")
    # Proprio and action semantics both change. Keep all six fresh interface tensors,
    # including biases whose shapes happen to remain compatible.
    report = {
        "checkpoint": str(Path(path).resolve()),
        "source_step": payload.get("step"),
        "loaded_backbone_tensors": len(compatible),
        "loaded_backbone_parameters": sum(v.numel() for v in compatible.values()),
        "reinitialized": sorted(RESET_MOT_KEYS) + ["proprio_encoder.weight", "proprio_encoder.bias"],
        "state_dim": model.proprio_encoder.in_features,
        "action_dim": model.action_expert.action_dim,
    }
    return report


class SonicWBWAM(WBWAMOptionalIDM):
    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, **kwargs):
        if tiled:
            raise NotImplementedError("Batched SONIC training does not use tiled VAE encoding")
        # Upstream always compiles the VAE even with compile_training_denoise=false.
        # Eager VAE avoids compile workspaces and graph caches on DLC workers.
        return self.vae.model.encode(video_tensor.to(device=self.device, dtype=self.torch_dtype), self.vae.scale)

    def load_checkpoint(self, path, optimizer=None, strict=True):
        """Local weight-only checkpoints must match exactly; no silent partial load."""
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        self.mot.load_state_dict(payload["mot"], strict=True)
        self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload


def create_sonic_model(initial_checkpoint, initialization_report=None, **kwargs):
    return _create_g1_model(initial_checkpoint, initialization_report, action_dim=66, **kwargs)


def create_scalebfm_mode4_model(initial_checkpoint, initialization_report=None, **kwargs):
    return _create_g1_model(initial_checkpoint, initialization_report, action_dim=47, **kwargs)


def _create_g1_model(initial_checkpoint, initialization_report, *, action_dim, **kwargs):
    if not Path(initial_checkpoint).is_file():
        raise FileNotFoundError(f"Missing WB-WAM pretraining checkpoint: {initial_checkpoint}")
    if not kwargs.get("skip_dit_load_from_pretrain"):
        raise ValueError("G1 warm start must load both experts directly from the WB-WAM checkpoint")
    if (kwargs.get("proprio_dim") != 46
            or kwargs["action_dit_config"]["action_dim"] != action_dim
            or kwargs["video_dit_config"]["action_dim"] != action_dim):
        raise ValueError(f"G1 model requires 46 state and {action_dim} action channels")
    model = _create_wbwam_idm_from_cls(SonicWBWAM, **kwargs)
    # The release accepts mot_checkpoint_mixed_attn but does not wire it into
    # MoT.forward_joint_core. Enable the actual per-layer checkpoint path here.
    model.mot.checkpoint_joint_blocks = bool(kwargs.get("mot_checkpoint_mixed_attn", True))
    report = load_official_pretrain(model, initial_checkpoint)
    if int(os.environ.get("RANK", "0")) == 0:
        print("WB-WAM initialization: " + json.dumps(report), flush=True)
        if initialization_report:
            Path(initialization_report).write_text(json.dumps(report, indent=2) + "\n")
    return model
