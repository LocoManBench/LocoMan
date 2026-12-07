"""CPU data checks, asset preflight, and task text precomputation for SONIC."""

import argparse
import json
import os
from pathlib import Path

import torch
from wbwam.datasets.sonic_mujoco import SonicMujocoDataset, load_text_context, text_cache_path


def dataset_from_args(args, use_cache=False):
    return SonicMujocoDataset(
        args.dataset,
        text_embedding_cache_dir=args.text_cache,
        num_frames=args.num_frames,
        action_video_freq_ratio=args.video_stride,
        use_text_embed_cache=use_cache,
    )


def check_assets(args, require_text=True):
    base = Path(args.base_models)
    files = []
    if args.command == "prepare-text":
        files.extend(
            [
                base / "Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
                base / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json",
            ]
        )
    else:
        files.extend([Path(args.checkpoint), base / "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"])
    for path in files:
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(f"Missing or incomplete asset: {path}")
    dataset = dataset_from_args(args)
    if require_text:
        for prompt in dataset.unique_prompts():
            load_text_context(args.text_cache, prompt)
    print(
        json.dumps(
            {
                "assets_ready": True,
                "text_cache_checked": require_text,
                "episodes": len(dataset.episodes),
                "training_windows": len(dataset),
            }
        )
    )
    return dataset


def check_data(args):
    dataset = dataset_from_args(args)
    samples = []
    for index in [0, len(dataset) // 2, len(dataset) - 1]:
        sample = dataset[index]
        samples.append(
            {
                "index": index,
                "episode": sample["episode_index"],
                "frame": sample["frame_index"],
                "video": list(sample["video"].shape),
                "state": list(sample["proprio"].shape),
                "action": list(sample["action"].shape),
                "prompt": sample["prompt"],
            }
        )
        for key in ["video", "proprio", "action"]:
            if not torch.isfinite(sample[key]).all():
                raise ValueError(f"Nonfinite {key} in sample {index}")
    print(
        json.dumps(
            {
                "dataset": str(dataset.root),
                "episodes": len(dataset.episodes),
                "training_windows": len(dataset),
                "fps": dataset.fps,
                "samples": samples,
            },
            indent=2,
        )
    )


def prepare_text(args):
    dataset = check_assets(args, require_text=False)
    pending = [p for p in dataset.unique_prompts() if not text_cache_path(args.text_cache, p).exists()]
    if not pending:
        check_assets(args)
        return
    from wbwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from wbwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(torch.device(device))
        if free < 14 * 1024**3:
            raise RuntimeError("T5 text preparation needs about 14 GiB free; choose another GPU or --device cpu")
    _, text_cfg, _, tokenizer_cfg = _resolve_configs(
        "Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B", redirect_common_files=False
    )
    text_cfg.download_if_necessary()
    tokenizer_cfg.download_if_necessary()
    # Load on CPU first so the weight dictionary and module do not coexist on
    # CUDA (two copies of the 11 GB encoder would exhaust a busy worker).
    encoder = _load_registered_model(text_cfg.path, "wan_video_text_encoder", torch.bfloat16, "cpu")
    encoder.to(device)
    encoder.eval().requires_grad_(False)
    tokenizer = HuggingfaceTokenizer(name=tokenizer_cfg.path, seq_len=192, clean="whitespace")
    Path(args.text_cache).mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i, prompt in enumerate(pending):
            ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
            mask = mask.to(device=device, dtype=torch.bool)
            context = encoder(ids.to(device), mask)[0].detach().to("cpu", dtype=torch.bfloat16)
            path = text_cache_path(args.text_cache, prompt)
            temporary = path.with_suffix(f".tmp.{os.getpid()}")
            torch.save({"context": context.contiguous(), "mask": mask[0].cpu().contiguous()}, temporary)
            temporary.replace(path)
            print(f"Encoded prompt {i + 1}/{len(pending)}", flush=True)
    check_assets(args)


def inspect_checkpoint(args):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torch._subclasses.fake_tensor import FakeTensorMode
    from wbwam.models.wan22.action_dit import ActionDiT
    from wbwam.models.wan22.mot import MoT
    from wbwam.models.wan22.wan_video_dit import WanVideoDiT
    from wbwam.sonic_initialization import RESET_MOT_KEYS, compatible_backbone

    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"
    ):
        cfg = compose(config_name="train", overrides=["wb_task=posttrain/sonic_mujoco"])
    with torch.device("meta"):
        video = WanVideoDiT(**OmegaConf.to_container(cfg.model.video_dit_config, resolve=True))
        action = ActionDiT(**OmegaConf.to_container(cfg.model.action_dit_config, resolve=True))
        mot = MoT({"video": video, "action": action})
    with FakeTensorMode():
        payload = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    compatible = compatible_backbone(payload["mot"], mot.state_dict())
    print(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "backbone_tensors": len(compatible),
                "backbone_parameters": sum(x.numel() for x in compatible.values()),
                "reset_tensors": sorted(RESET_MOT_KEYS) + ["proprio_encoder.weight", "proprio_encoder.bias"],
                "source_proprio_shape": list(payload["proprio_encoder"]["weight"].shape),
                "target_state_dim": cfg.model.proprio_dim,
                "target_action_dim": cfg.model.action_dit_config.action_dim,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check-data", "check-assets", "prepare-text", "inspect-checkpoint"])
    parser.add_argument("--dataset", default=os.environ.get("WBWAM_SONIC_DATASET"), required=False)
    parser.add_argument("--base-models", default=os.environ.get("DIFFSYNTH_MODEL_BASE_PATH"))
    parser.add_argument("--checkpoint", default=os.environ.get("WBWAM_PRETRAIN_CHECKPOINT"))
    parser.add_argument(
        "--text-cache",
        default=str(Path(os.environ.get("WBWAM_TEXT_CACHE_ROOT", "text_embeds_cache")) / "sonic_mujoco"),
    )
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--video-stride", type=int, default=5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.base_models)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    {
        "check-data": check_data,
        "check-assets": check_assets,
        "prepare-text": prepare_text,
        "inspect-checkpoint": inspect_checkpoint,
    }[args.command](args)


if __name__ == "__main__":
    main()
