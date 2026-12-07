"""Bounded real-checkpoint forward/inference check, without an optimizer or gradients.

Load training/.env first. This is distinct from the two-step full training smoke.
"""

import argparse
import json
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch
from torch.utils.data import default_collate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--profile", choices=["sonic", "scalebfm_mode4"], default="sonic")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if bool(args.run_dir) != bool(args.checkpoint):
        parser.error("--run-dir and --checkpoint must be supplied together")
    if not torch.cuda.is_available():
        raise RuntimeError("This bounded full-model check requires a GPU")
    free, total = torch.cuda.mem_get_info()
    if free < 18 * 1024**3:
        raise RuntimeError("Need at least 18 GiB free for the full model forward check")
    # Keep the diagnostic within a fixed allocation while other training jobs run.
    torch.cuda.set_per_process_memory_fraction(17.5 * 1024**3 / total)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    if args.run_dir:
        cfg = OmegaConf.load(args.run_dir / "config.yaml")
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(cfg.base_model_path)
    else:
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
        ):
            task = "sonic_mujoco" if args.profile == "sonic" else "scalebfm_mode4_mujoco"
            cfg = compose(config_name="train", overrides=[f"wb_task=posttrain/{task}"])
    cfg.model.initialization_report = None
    dataset = instantiate(cfg.data)
    sample = dataset[0]
    print("Loading the actual pretrained WB-WAM experts and VAE", flush=True)
    model = instantiate(cfg.model, device="cuda:0", model_dtype=torch.bfloat16).eval()
    if args.checkpoint:
        model.load_checkpoint(str(args.checkpoint), strict=True)
    with torch.inference_mode():
        loss, metrics = model(default_collate([sample]))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite full-model loss")
        print("Real video/action forward:", metrics, flush=True)
        result = model.infer_action(
            prompt=None,
            input_image=sample["video"][:, 0].unsqueeze(0),
            proprio=sample["proprio"][0],
            context=sample["context"],
            context_mask=sample["context_mask"],
            action_horizon=dataset.action_horizon,
            num_video_frames=dataset.num_frames,
            num_inference_steps=2,
            seed=42,
            action_infer_mode="first_frame",
        )
    action = result["action"].float().cpu()
    if action.shape != (dataset.action_horizon, dataset.action_dim) or not torch.isfinite(action).all():
        raise ValueError(f"Bad action output: {tuple(action.shape)}")
    extra = {}
    if dataset.action_dim == 47:
        extra["root_pose_world"] = dataset.raw_sample(0, images=False)["root_pose_world"]
    commands = dataset.normalizer.to_commands(action.numpy(), **extra)
    report = {
        "full_pretrained_model_forward": True,
        "optimizer_or_backward_tested": False,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "loss": float(loss),
        "loss_components": metrics,
        "action_shape": list(action.shape),
        "command_shapes": {k: list(v.shape) for k, v in commands.items()},
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
