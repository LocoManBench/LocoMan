"""Validate native GR00T resume metadata without loading model/optimizer tensors."""

import argparse
import json
from pathlib import Path
import re

import yaml


def _require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty checkpoint file: {path}")


def validate_training_output(
    *,
    output_dir: Path,
    resume_from: Path | None,
    resume_latest: bool,
    num_gpus: int,
    global_batch_size: int,
    gradient_accumulation_steps: int,
    max_steps: int,
    dataset_paths: list[Path],
    embodiment_tag: str,
) -> Path | None:
    """Reject incompatible resumes and writes into unrelated existing training output."""
    output = output_dir.resolve()
    checkpoints = sorted(
        (int(p.name.split("-")[1]), p)
        for p in output.glob("checkpoint-*")
        if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)
    )
    if resume_from is not None and resume_latest:
        raise ValueError(
            "Choose an explicit checkpoint or the latest checkpoint, not both"
        )
    if resume_from is None and not resume_latest:
        if (
            checkpoints
            or (output / "experiment_cfg").exists()
            or (output / "config.json").exists()
        ):
            raise ValueError(
                f"Existing training output: {output}; use --resume or a new --output-dir"
            )
        return None
    if resume_latest:
        if not checkpoints:
            raise ValueError(f"No checkpoint to resume in {output}")
        checkpoint = checkpoints[-1][1]
    else:
        checkpoint = resume_from.resolve()

    for filename in ("experiment_cfg/config.yaml", "config.json", "trainer_state.json"):
        _require_file(checkpoint / filename)
    config = yaml.safe_load((checkpoint / "experiment_cfg/config.yaml").read_text())
    saved = config["training"]
    model_config = json.loads((checkpoint / "config.json").read_text())
    expected_tuning = {
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
    }
    if saved["save_only_model"] or any(
        model_config.get(k) != v for k, v in expected_tuning.items()
    ):
        raise ValueError(
            "Resume requires the same frozen-backbone/projector/action-head settings and optimizer state"
        )
    for key, value in (
        ("num_gpus", num_gpus),
        ("global_batch_size", global_batch_size),
        ("gradient_accumulation_steps", gradient_accumulation_steps),
    ):
        if saved[key] != value:
            raise ValueError(
                f"Resume requires unchanged {key}={saved[key]}; got {value}"
            )

    old_datasets = [
        Path(p).resolve()
        for group in config["data"]["datasets"]
        for p in group["dataset_paths"]
    ]
    changed_data = old_datasets != [p.resolve() for p in dataset_paths]
    separate_output = output != checkpoint.parent.resolve()
    if changed_data and (resume_latest or not separate_output):
        raise ValueError(
            "A different dataset requires --resume-from and a separate --output-dir"
        )
    if separate_output and output.exists() and any(output.iterdir()):
        raise ValueError(
            f"Resume into a new output directory requires it to be empty: {output}"
        )
    if any(
        group["embodiment_tag"] != embodiment_tag.lower()
        for group in config["data"]["datasets"]
    ):
        raise ValueError("Resume requires the same embodiment/action contract")
    if config["data"]["allow_padding"]:
        raise ValueError("Resume requires unchanged episode-tail sampling")

    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = state["global_step"]
    if type(step) is not int or step < 0 or step >= max_steps:
        raise ValueError(
            f"Checkpoint already reached step {step}; increase --max-steps={max_steps}"
        )
    for path in output.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)(?:\.partial)?", path.name)
        if match and int(match[1]) > step:
            raise ValueError(
                f"Output already contains a later checkpoint: {path}; use a new --output-dir"
            )

    index = checkpoint / "model.safetensors.index.json"
    weights = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.is_file()
        else {"model.safetensors"}
    )
    for filename in weights | {
        "scheduler.pt",
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
    }:
        _require_file(checkpoint / filename)
    if num_gpus > 1:
        _require_file(checkpoint / "latest")
        tag = (checkpoint / "latest").read_text().strip()
        if tag != f"global_step{step}":
            raise ValueError(
                f"DeepSpeed latest tag {tag!r} does not match Trainer step {step}"
            )
        state_dir = checkpoint / tag
        optimizers = list(state_dir.glob("*optim_states.pt"))
        model_states = list(state_dir.glob("*model_states.pt"))
        if not model_states:
            raise ValueError(f"Missing DeepSpeed model state in {state_dir}")
        for path in model_states:
            _require_file(path)
        rng_files = [checkpoint / f"rng_state_{rank}.pth" for rank in range(num_gpus)]
    else:
        optimizers = [checkpoint / "optimizer.pt"]
        rng_files = [checkpoint / "rng_state.pth"]
    if len(optimizers) != num_gpus:
        raise ValueError(
            f"Incomplete optimizer state in {checkpoint}: expected {num_gpus} file(s), found {len(optimizers)}"
        )
    for path in optimizers + rng_files:
        _require_file(path)
    print(
        f"Resume: {checkpoint}; step={step} -> {max_steps}; dataset_changed={changed_data}"
    )
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    parser.add_argument("--gradient-accumulation-steps", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--embodiment-tag", required=True)
    args = vars(parser.parse_args())
    args["dataset_paths"] = [Path(p) for p in args.pop("dataset_path").split(":")]
    try:
        validate_training_output(**args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"GR00T resume preflight: {exc}\n")


if __name__ == "__main__":
    main()
