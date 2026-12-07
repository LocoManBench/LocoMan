"""Validate the saved SONIC contract and create an offline local-path view."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from eval.sync_eval_mujoco.paths import checkpoint_path
from .paths import CHECKPOINT, COSMOS

STATE_DIMS = {"left_leg": 6, "right_leg": 6, "waist": 3, "left_arm": 7,
              "right_arm": 7, "left_hand": 7, "right_hand": 7, "projected_gravity": 3}
ACTION_DIMS = {"motion_token": 64, "left_hand_close": 1, "right_hand_close": 1}


def read_json(path):
    return json.loads(Path(path).read_text())


def validate(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    config = read_json(checkpoint / "config.json")
    processor = read_json(checkpoint / "processor_config.json")
    kwargs = processor["processor_kwargs"]
    modality = kwargs["modality_configs"]["unitree_g1_sonic"]
    if config["model_type"] != "Gr00tN1d7" or config["action_horizon"] != 40:
        raise ValueError("Expected GR00T N1.7 with a 40-step horizon")
    expected = {"state": list(STATE_DIMS), "action": list(ACTION_DIMS),
                "video": ["head_camera_left"], "language": ["annotation.human.task_description"]}
    for group, keys in expected.items():
        if modality[group]["modality_keys"] != keys:
            raise ValueError(f"Incompatible SONIC {group} keys: {modality[group]['modality_keys']}")
        indices = list(range(40)) if group == "action" else [0]
        if modality[group]["delta_indices"] != indices:
            raise ValueError(f"Incompatible {group} history/horizon")
    for action in modality["action"]["action_configs"]:
        if action["rep"].upper() != "ABSOLUTE":
            raise ValueError("SONIC requires absolute motion tokens and hand-close actions")
    statistics = read_json(checkpoint / "statistics.json")["unitree_g1_sonic"]
    for group, dims in (("state", STATE_DIMS), ("action", ACTION_DIMS)):
        for name, dim in dims.items():
            if len(statistics[group][name]["mean"]) != dim:
                raise ValueError(f"Unexpected {group}.{name} dimension")
    if bool(config.get("strict_action_padding_mask")) != bool(kwargs.get("strict_action_padding_mask")):
        raise ValueError("Model/processor padding mask mismatch")
    index = read_json(checkpoint / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    for shard in shards:
        if Path(shard).name != shard or not (checkpoint / shard).is_file():
            raise FileNotFoundError(f"Missing checkpoint shard: {shard}; finish download first")
    return {"model_type": config["model_type"], "embodiment": "unitree_g1_sonic",
            "state_dim": sum(STATE_DIMS.values()), "action_dim": sum(ACTION_DIMS.values()),
            "action_horizon": 40, "action_publish_hz": 50, "camera": "head_camera_left",
            "shards": shards, "strict_action_padding_mask": bool(config.get("strict_action_padding_mask")),
            "strict_vl_padding_mask": bool(config.get("strict_vl_padding_mask"))}


def prepare(checkpoint=CHECKPOINT, cosmos=COSMOS):
    if checkpoint is None:
        raise ValueError("Please specify a GR00T checkpoint with --checkpoint or GROOT_CHECKPOINT")
    checkpoint, cosmos = Path(checkpoint).expanduser().resolve(), Path(cosmos).expanduser().resolve()
    contract = validate(checkpoint)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        if not (cosmos / name).is_file():
            raise FileNotFoundError(cosmos / name)
    config = read_json(checkpoint / "config.json")
    processor = read_json(checkpoint / "processor_config.json")
    config["model_name"] = str(cosmos)
    processor["processor_kwargs"]["model_name"] = str(cosmos)
    identity = json.dumps([str(checkpoint), config, processor], sort_keys=True).encode()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    runtime = cache / "locoman/gr00t" / hashlib.sha256(identity).hexdigest()[:16]
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ["statistics.json", "embodiment_id.json", "model.safetensors.index.json", *contract["shards"]]:
        target = runtime / name
        try:
            target.symlink_to(checkpoint / name)
        except FileExistsError:
            if not target.is_symlink() or target.resolve() != (checkpoint / name).resolve():
                raise
    for name, value in (("config.json", config), ("processor_config.json", processor),
                        ("deployment.json", {"checkpoint": str(checkpoint), "cosmos": str(cosmos), **contract})):
        target = runtime / name
        text = json.dumps(value, indent=2) + "\n"
        if not target.exists() or target.read_text() != text:
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(text)
            temporary.replace(target)
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=checkpoint_path, default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--cosmos", type=Path, default=COSMOS)
    args = parser.parse_args()
    print(prepare(args.checkpoint, args.cosmos))


if __name__ == "__main__":
    main()
