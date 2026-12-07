"""Check real mode-4 data through the native loader, processor and optional policy."""

import argparse
import json
from pathlib import Path

from g1_scalebfm_config import ANCHOR_KEY, BODY_NAMES, EMBODIMENT, HAND_NAMES, MODALITIES
from g1_scalebfm_io import G1ScaleBFMPolicy, bfm_chunk_targets, pack_action
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import MessageType
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
import numpy as np
import pandas as pd


def check_data(dataset_path, model_path, episode_index=0):
    loader = LeRobotEpisodeLoader(dataset_path, MODALITIES)
    episode = loader[episode_index]
    step = extract_step_data(episode, 0, MODALITIES, EMBODIMENT, allow_padding=True)
    assert list(step.images) == ["head_camera_left"]
    assert sum(step.states[key].shape[-1] for key in MODALITIES["state"].modality_keys) == 46
    assert step.states[ANCHOR_KEY].shape == (1, 9)
    assert ANCHOR_KEY not in MODALITIES["state"].modality_keys
    episode_id = loader.episodes_metadata[episode_index]["episode_index"]
    filename = loader.data_path_pattern.format(
        episode_chunk=episode_id // loader.chunk_size, episode_index=episode_id
    )
    raw = pd.read_parquet(Path(dataset_path) / filename, columns=["action.scalebfm"])
    np.testing.assert_array_equal(
        np.concatenate([step.actions[k][0] for k in MODALITIES["action"].modality_keys]),
        raw["action.scalebfm"].iloc[0],
    )
    for key in HAND_NAMES:
        assert np.isin(np.vstack(episode[f"action.{key}"]), [0, 1]).all()
    processor = Gr00tN1d7Processor.from_pretrained(
        model_path,
        modality_configs={EMBODIMENT.value: MODALITIES},
        use_relative_action=True,
        use_percentiles=True,
    )
    processor.set_statistics({EMBODIMENT.value: loader.get_dataset_statistics()}, override=True)
    processor.eval()
    checked = []
    for index in sorted({0, len(episode) // 2, len(episode) - 1}):
        sample = extract_step_data(episode, index, MODALITIES, EMBODIMENT, allow_padding=True)
        processed = processor([{"type": MessageType.EPISODE_STEP.value, "content": sample}])
        valid = min(40, len(episode) - index)
        assert processed["action"].shape == (40, 132)
        assert processed["state"].shape == (1, 132)
        assert not processed["state"][..., 46:].any()
        assert processed["action_mask"][:valid, :47].all()
        assert not processed["action_mask"][valid:].any()
        assert not processed["action_mask"][:, 47:].any()
        assert processed["embodiment_id"] == 10
        decoded = processor.decode_action(
            processed["action"][None].numpy(),
            EMBODIMENT,
            {key: value[None] for key, value in sample.states.items()},
        )
        actions = pack_action(decoded)[0]
        assert actions.shape == (40, 47) and np.isfinite(actions).all()
        for key in HAND_NAMES:
            np.testing.assert_allclose(decoded[key][0], sample.actions[key], atol=1e-5)
        targets = bfm_chunk_targets(actions)
        assert targets["body_positions"].shape == (40, 5, 3)
        np.testing.assert_allclose(
            np.linalg.norm(targets["body_quaternions_wxyz"], axis=-1), 1, atol=1e-6
        )
        checked.append({"step": index, "valid_targets": valid})
    for key in BODY_NAMES:
        stats = loader.get_dataset_statistics()["relative_action"][key]
        params = processor.state_action_processor.norm_params[EMBODIMENT.value]["action"][key]
        np.testing.assert_array_equal(params["min"], stats["q01"])
        np.testing.assert_array_equal(params["max"], stats["q99"])
    report = {
        "dataset": str(dataset_path),
        "episode_id": episode_id,
        "episode_frames": len(episode),
        "state_width": 46,
        "auxiliary_anchor": ANCHOR_KEY,
        "camera": "head_camera_left",
        "raw_image_shape": list(np.asarray(step.images["head_camera_left"][0]).shape),
        "action_width": 47,
        "action_horizon": 40,
        "control_mode": 4,
        "body_names": list(BODY_NAMES),
        "official_projector_id": 10,
        "normalization": "native q01/q99, per-horizon relative pose statistics",
        "body_target_already_shifted": True,
        "checked_samples": checked,
        "binary_hands_round_trip": True,
        "quaternion_order": "wxyz",
    }
    return report, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report, step = check_data(args.dataset_path, args.base_model_path, args.episode_index)
    if args.checkpoint_path:
        policy = G1ScaleBFMPolicy(args.checkpoint_path, device=args.device)
        result = policy.infer(
            {
                "image": np.asarray(step.images["head_camera_left"][0]),
                "state": np.concatenate(
                    [step.states[key][0] for key in MODALITIES["state"].modality_keys]
                ),
                "root_pose_world": step.states[ANCHOR_KEY][0],
                "prompt": step.text,
                "query_frame": 0,
            }
        )
        targets = bfm_chunk_targets(result["actions_world"])
        report["checkpoint_inference"] = {
            "checkpoint": str(args.checkpoint_path),
            "world_action_shape": list(result["actions_world"].shape),
            "bfm_position_shape": list(targets["body_positions"].shape),
            "bfm_quaternion_shape": list(targets["body_quaternions_wxyz"].shape),
            "binary_hand_values": np.unique(result["actions_world"][:, -2:]).tolist(),
            "query_heading_anchor": result["query_heading_anchor"].tolist(),
            "policy_timing": result["policy_timing"],
        }
    result = json.dumps(report, indent=2)
    print(result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n")


if __name__ == "__main__":
    main()
