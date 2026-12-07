"""Two CPU ranks: real tiny MoT optimizer steps, save/reload, gradient synchronization.

Run with CUDA_VISIBLE_DEVICES='' ACCELERATE_USE_CPU=true python -m torch.distributed.run
--standalone --nproc_per_node=2 training/tests/distributed_sonic_smoke.py OUTPUT_DIR.
Uses a synthetic VAE fixture, not the pretrained 6B model.
"""

import json
import math
import os
from pathlib import Path
import sys

from omegaconf import OmegaConf
from test_sonic_mujoco import tiny_model, tiny_sample
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from wbwam.sonic_training import SonicTrainer


class Samples(Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, index):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(index + 500)
            return {k: v[0] for k, v in tiny_sample().items()}


def main():
    torch.set_num_threads(1)
    use_deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED") == "true"
    device = "cuda:0" if use_deepspeed else "cpu"
    if use_deepspeed:
        torch.cuda.set_device(0)
    dist.init_process_group("nccl" if use_deepspeed else "gloo")
    output = Path(sys.argv[1]).resolve()
    cfg = OmegaConf.create(
        {
            "output_dir": str(output),
            "learning_rate": 1e-3,
            "weight_decay": 0.01,
            "batch_size": 1,
            "num_workers": 0,
            "num_epochs": 1,
            "max_steps": 2,
            "log_every": 1,
            "save_every": 2,
            "save_final": False,
            "save_total_limit": 2,
            "eval_every": 0,
            "eval_at_start": False,
            "eval_num_inference_steps": 1,
            "gradient_accumulation_steps": 2,
            "max_grad_norm": 1.0,
            "seed": 42,
            "resume": None,
            "mixed_precision": "bf16" if use_deepspeed else "no",
            "wandb": {"enabled": False},
            "lr_scheduler_type": "cosine",
        }
    )
    torch.manual_seed(7)

    def build_model():
        model = tiny_model(checkpointing=True)
        dtype = torch.bfloat16 if use_deepspeed else torch.float32
        model.to(device=device, dtype=dtype)
        # Production constructs WBWAM on its final device/dtype. This fixture
        # starts on CPU, so update the upstream model's explicit metadata too.
        model.device = torch.device(device)
        model.torch_dtype = dtype
        return model

    model = build_model()
    before = model.action_expert.head.weight.detach().clone()
    trainer = SonicTrainer(model, Samples(), cfg=cfg)
    trainer.train()
    after = trainer.accelerator.unwrap_model(trainer.model).action_expert.head.weight.detach().clone()
    assert trainer.global_step == 2 and not torch.equal(before, after)
    gathered = [torch.empty_like(after) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, after)
    for value in gathered:
        torch.testing.assert_close(value, after, rtol=0, atol=0)
    checkpoint = output / "checkpoints/state/step_000002"
    assert (checkpoint / "complete.json").is_file()
    cfg.resume = str(checkpoint)
    del trainer
    restored = SonicTrainer(build_model(), Samples(), cfg=cfg)
    loaded = restored.accelerator.unwrap_model(restored.model).action_expert.head.weight.detach()
    torch.testing.assert_close(loaded, after, rtol=0, atol=0)
    assert restored.global_step == 2 and restored.batch_in_epoch == 4
    if dist.get_rank() == 0:
        metrics = json.loads((output / "metrics.jsonl").read_text().splitlines()[-1])
        effective_batch = cfg.batch_size * dist.get_world_size() * cfg.gradient_accumulation_steps
        assert math.isclose(
            metrics["performance/samples_per_sec"], metrics["performance/steps_per_sec"] * effective_batch
        )
        print(
            json.dumps(
                {
                    "world_size": dist.get_world_size(),
                    "optimizer_steps": 2,
                    "deepspeed": use_deepspeed,
                    "gradient_sync": True,
                    "full_state_reload": True,
                    "fixture": "tiny MoT, synthetic VAE",
                }
            ),
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
