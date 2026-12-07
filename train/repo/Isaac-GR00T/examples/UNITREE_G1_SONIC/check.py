"""Check the G1 contract using official episode loading, processing and model code."""

import argparse
import json
from pathlib import Path

from g1_io import ACTION_WIDTHS, make_observation, pack_action
from g1_sonic_config import EMBODIMENT, MODALITIES
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import MessageType
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
import numpy as np
import torch


def check_data(dataset_path, model_path, episode_index):
    loader = LeRobotEpisodeLoader(dataset_path, MODALITIES)
    episode = loader[episode_index]
    step = extract_step_data(episode, 0, MODALITIES, EMBODIMENT)
    assert list(step.images) == ["head_camera_left"]
    assert len(step.images["head_camera_left"]) == 1
    assert sum(value.shape[-1] for value in step.states.values()) == 46
    for key, width in ACTION_WIDTHS.items():
        assert step.actions[key].shape == (40, width)
        assert np.isfinite(step.actions[key]).all()
    for key in ("left_hand_close", "right_hand_close"):
        # Check every label in the loaded episode, not just the first chunk.
        values = np.vstack(episode[f"action.{key}"].to_numpy())
        assert np.isin(values, [0, 1]).all(), f"Non-binary dataset labels: {key}"

    # setup_env.sh provides the Cosmos directory under its Hub ID in the Isaac-GR00T root.
    local_backbone = Path(__file__).resolve().parents[2] / Gr00tN1d7Config.model_name
    processor = Gr00tN1d7Processor.from_pretrained(
        model_path,
        modality_configs={EMBODIMENT.value: MODALITIES},
        model_name=str(local_backbone) if local_backbone.is_dir() else None,
    )
    processor.set_statistics({EMBODIMENT.value: loader.get_dataset_statistics()}, override=True)
    processor.eval()
    processed = processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    batch = processor.collator([processed])
    assert processed["state"].shape[-1] == 132
    assert processed["action"].shape == (40, 132)
    assert processed["action_mask"][..., :66].all()
    assert not processed["action_mask"][..., 66:].any()
    assert processed["embodiment_id"] == 11
    decoded = processor.decode_action(processed["action"][None].numpy(), EMBODIMENT)
    # Quantile clipping is official behavior for the continuous motion token.
    # Binary hand values should round-trip exactly through native normalization.
    for key in ("left_hand_close", "right_hand_close"):
        np.testing.assert_allclose(decoded[key][0], step.actions[key], atol=1e-5)
    packed = pack_action(decoded)
    assert packed.shape == (1, 40, 66)
    assert np.isin(packed[..., 64:], [0, 1]).all()

    # Check that the external raw 43-DOF ordering maps to the loader's fields.
    states = step.states
    raw_joints = np.concatenate(
        [
            states[k][0]
            for k in (
                "left_leg",
                "right_leg",
                "waist",
                "left_arm",
                "left_hand",
                "right_arm",
                "right_hand",
            )
        ]
    )
    observation = make_observation(
        np.asarray(step.images["head_camera_left"][0]),
        raw_joints,
        states["projected_gravity"][0],
        step.text,
    )
    for key, value in states.items():
        np.testing.assert_array_equal(observation["state"][key][0], value)

    report = {
        "dataset": str(dataset_path),
        "episode_index": episode_index,
        "episode_frames": len(episode),
        "camera": "head_camera_left",
        "raw_image_shape": list(np.asarray(step.images["head_camera_left"][0]).shape),
        "state_width": 46,
        "state_fields": {k: v.shape[-1] for k, v in states.items()},
        "action_width": 66,
        "action_horizon": 40,
        "action_fields": ACTION_WIDTHS,
        "official_padded_state_shape": list(processed["state"].shape),
        "official_padded_action_shape": list(processed["action"].shape),
        "official_projector_id": int(processed["embodiment_id"]),
        "binary_hands_round_trip": True,
        "model_tensor_shapes": {
            k: list(v.shape) for k, v in batch["inputs"].items() if isinstance(v, torch.Tensor)
        },
    }
    return report, processor, step, batch


def check_model(model_path, processor, step, batch, device):
    from gr00t.policy.gr00t_policy import _rec_to_dtype
    from transformers import AutoModel

    # Real pretrained weights, official forward/loss/backward and action sampling.
    model, loading = AutoModel.from_pretrained(
        model_path, model_name=processor.model_name, output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not loading.get(key), (key, loading.get(key))
    model.to(device=device, dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.train()
    batch = _rec_to_dtype(batch, torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch)["loss"]
    assert torch.isfinite(loss), loss
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
    assert any(torch.count_nonzero(g).item() for g in gradients)
    del gradients
    loss_value = loss.detach().float().item()
    model.zero_grad(set_to_none=True)
    model.eval()
    step.actions = {}
    inputs = processor.collator(
        [processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])]
    )
    with torch.inference_mode():
        prediction = model.get_action(**_rec_to_dtype(inputs, torch.bfloat16))["action_pred"]
    actions = processor.decode_action(prediction.float().cpu().numpy(), EMBODIMENT)
    packed = pack_action(actions)
    assert packed.shape == (1, 40, 66)
    return {
        "pretrained_weight_loading": "no missing/unexpected/mismatched keys",
        "attention_implementation": model.backbone.model.config._attn_implementation,
        "forward_loss": loss_value,
        "backward": "finite, nonzero gradients",
        "sampled_action_shape": list(packed.shape),
        "sampled_binary_hand_values": np.unique(packed[..., 64:]).tolist(),
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report, processor, step, batch = check_data(
        args.dataset_path, args.base_model_path, args.episode_index
    )
    if args.smoke_test:
        report["model"] = check_model(args.base_model_path, processor, step, batch, args.device)
    result = json.dumps(report, indent=2)
    print(result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n")


if __name__ == "__main__":
    main()
