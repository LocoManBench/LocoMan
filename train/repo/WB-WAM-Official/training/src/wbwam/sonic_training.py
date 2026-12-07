"""SONIC training entry: upstream losses/optimizer with durable run metadata."""

from contextlib import ExitStack
import json
import logging
import math
import os
from pathlib import Path
import shutil

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from wbwam.runtime import build_datasets
from wbwam.swanlab_tracking import tracking_run
from wbwam.trainer import Trainer
from wbwam.utils.logging_config import setup_logging
from wbwam.utils.pytorch_utils import ensure_distributed_initialized, resolve_distributed_topology, set_global_seed


class SonicTrainer(Trainer):
    def train(self):
        self.tracking = None
        with ExitStack() as stack:
            self._tracking_stack = stack
            try:
                return super().train()
            finally:
                self.tracking = None

    def _init_wandb(self):
        # The base trainer calls this hook after starting DataLoader workers.
        # SwanLab also starts background threads, so initialize it at this point.
        super()._init_wandb()
        self.tracking = self._tracking_stack.enter_context(
            tracking_run(
                self.cfg,
                is_main_process=self.accelerator.is_main_process,
                world_size=self.accelerator.num_processes,
                start_step=self.global_step,
                resume=self.resume,
            )
        )

    def _wandb_log(self, payload):
        if self.accelerator.is_main_process:
            if not all(math.isfinite(v) for v in payload.values() if isinstance(v, (float, int))):
                raise FloatingPointError(f"Nonfinite training metrics at step {self.global_step}")
            with (Path(self.output_dir) / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": self.global_step, **payload}) + "\n")
            if getattr(self, "tracking", None) is not None:
                self.tracking.log(payload, step=self.global_step)
        super()._wandb_log(payload)

    def save_checkpoint(self):
        if getattr(self, "_completed_checkpoint_step", None) == self.global_step:
            tag = f"step_{self.global_step:06d}"
            return {
                "weights_path": str(Path(self.weights_dir) / f"{tag}.pt"),
                "state_path": str(Path(self.state_dir) / tag),
            }
        result = super().save_checkpoint()
        if self.accelerator.is_main_process:
            state = Path(result["state_path"])
            (state / "complete.json").write_text(
                json.dumps(
                    {
                        "step": self.global_step,
                        "world_size": self.accelerator.num_processes,
                    }
                )
                + "\n"
            )
            limit = int(self.cfg.get("save_total_limit", 2))
            complete = sorted(p for p in Path(self.state_dir).glob("step_*") if (p / "complete.json").is_file())
            if limit > 0:
                for old in complete[:-limit]:
                    shutil.rmtree(old)
                    (Path(self.weights_dir) / f"{old.name}.pt").unlink(missing_ok=True)
        self.accelerator.wait_for_everyone()
        self._completed_checkpoint_step = self.global_step
        return result


def load_resume_config(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.parent.name != "state" or checkpoint.parent.parent.name != "checkpoints":
        raise ValueError("Resume requires OUTPUT_DIR/checkpoints/state/step_XXXXXX")
    if not (checkpoint / "complete.json").is_file() or not (checkpoint / "trainer_state.json").is_file():
        raise ValueError(f"Checkpoint is incomplete: {checkpoint}")
    root = checkpoint.parents[2]
    cfg = OmegaConf.load(root / "config.yaml")
    if Path(cfg.output_dir).resolve() != root:
        raise ValueError("Resume must use the original shared mount path")
    cfg.resume = str(checkpoint)
    return cfg


def run_training(cfg):
    topology = resolve_distributed_topology()
    try:
        ensure_distributed_initialized(topology)
        setup_logging(log_level=logging.INFO, is_main_process=topology.rank == 0)
        output = Path(cfg.output_dir)
        OmegaConf.resolve(cfg)
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(cfg.base_model_path)
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        if cfg.resume:
            completed = json.loads((Path(cfg.resume) / "complete.json").read_text())
            if completed["world_size"] != topology.world_size:
                raise ValueError(f"Resume requires {completed['world_size']} GPUs, got {topology.world_size}")
        elif (output / "config.yaml").exists():
            raise FileExistsError(f"Run exists: {output}; use --resume or a different OUTPUT_DIR")
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        dataset, val = build_datasets(cfg.data)
        # Resolve every prompt before allocating a 6B model, with no runtime downloads.
        from wbwam.datasets.sonic_mujoco import load_text_context

        for prompt in dataset.unique_prompts():
            load_text_context(dataset.text_cache, prompt, dataset.context_len)
        if topology.rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            if not cfg.resume:
                stats_path = output / "dataset_stats.json"
                stats_path.write_text(json.dumps(dataset.normalizer.source_stats, indent=2) + "\n")
                cfg.data.pretrained_norm_stats = str(stats_path)
                OmegaConf.save(cfg, output / "config.yaml")
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        set_global_seed(int(cfg.seed))
        device = f"cuda:{topology.local_rank}" if torch.cuda.is_available() else "cpu"
        # Optional bound for diagnostics on shared GPUs; normal DLC jobs are uncapped.
        memory_limit = os.environ.get("WBWAM_CUDA_MEMORY_LIMIT_GIB")
        if memory_limit and device != "cpu":
            total = torch.cuda.get_device_properties(device).total_memory
            fraction = float(memory_limit) * 1024**3 / total
            if not 0 < fraction <= 1:
                raise ValueError("WBWAM_CUDA_MEMORY_LIMIT_GIB must be positive and fit on the GPU")
            torch.cuda.set_per_process_memory_fraction(fraction, device=device)
        model = instantiate(cfg.model, device=device, model_dtype=torch.bfloat16)
        trainer = SonicTrainer(model, dataset, val, cfg=cfg)
        trainer.train()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
