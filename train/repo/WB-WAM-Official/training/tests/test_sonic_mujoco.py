"""Check temporal alignment, normalization, checkpoint reuse, and real MoT gradients."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from wbwam.datasets.sonic_mujoco import ACTION_DIM, STATE_ORDER, SonicMujocoDataset, SonicNormalizer
from wbwam.models.wan22.action_dit import ActionDiT
from wbwam.models.wan22.mot import MoT
from wbwam.models.wan22.wan_video_dit import WanVideoDiT
from wbwam.sonic_initialization import RESET_MOT_KEYS, SonicWBWAM, compatible_backbone

WORKSPACE = Path(__file__).resolve().parents[5]
DATA = Path(os.environ.get("WBWAM_SONIC_DATASET", WORKSPACE / "data/sonic_six_mujoco_left"))


@pytest.fixture
def dataset():
    if not DATA.exists():
        pytest.skip("Local SONIC dataset is unavailable")
    return SonicMujocoDataset(DATA, use_text_embed_cache=False)


def test_actual_rows_match_current_state_and_unshifted_actions(dataset):
    raw = dataset.raw_sample(7, images=False)
    table = pq.read_table(dataset.path("data", raw["episode_index"]))
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    gravity = np.asarray(table["observation.projected_gravity"].to_pylist(), dtype=np.float32)
    expected = np.concatenate([state[7, STATE_ORDER], gravity[7]])
    np.testing.assert_array_equal(raw["state"], expected)
    token = np.asarray(table["action.motion_token"].to_pylist(), dtype=np.float32)
    np.testing.assert_array_equal(raw["action"][:, :64], token[7:47])
    assert raw["action"].shape == (40, 66)


def test_last_window_does_not_cross_episode(dataset):
    boundary = int(dataset.ends[0])
    last = dataset.raw_sample(boundary - 1)
    following = dataset.raw_sample(boundary, images=False)
    assert last["episode_index"] != following["episode_index"]
    assert following["frame_index"] == 0
    assert last["video_frame_indices"][-1] == dataset.episodes[0]["length"] - 1
    assert len(last["frames"]) == 9
    sample = dataset[boundary - 1]
    assert sample["video"].shape == (3, 9, 224, 224)
    assert sample["proprio"].shape == (1, 46)
    assert not sample["image_is_pad"].any()
    with pytest.raises(IndexError):
        dataset.raw_sample(len(dataset))


def test_normalization_matches_quantiles_and_binary_hands(dataset):
    n = dataset.normalizer
    raw = np.concatenate([(n.action_low + n.action_high) / 2, [0, 1]]).astype(np.float32)
    norm = n.normalize_action(raw)
    np.testing.assert_allclose(norm[:64], 0, atol=2e-5)
    np.testing.assert_array_equal(norm[64:], [0, 1])
    np.testing.assert_allclose(n.denormalize_action(norm), raw, atol=1e-5)
    commands = n.to_commands(np.concatenate([norm[:64], [0.49, 0.5]]))
    assert commands["left_hand_close"].item() == 0
    assert commands["right_hand_close"].item() == 1
    source = json.loads(json.dumps(n.source_stats))
    source["action.motion_token"]["q01"][0] = 2.0
    source["action.motion_token"]["q99"][0] = 2.0
    constant = SonicNormalizer(source)
    assert constant.normalize_action(raw)[0] == 0
    assert constant.denormalize_action(norm)[0] == 2


def test_backbone_mismatch_is_never_silently_ignored():
    keys = {k: torch.zeros(2) for k in RESET_MOT_KEYS}
    source = {**keys, "mixtures.video.backbone": torch.ones(3, 4)}
    target = {**keys, "mixtures.video.backbone": torch.zeros(3, 4)}
    filtered = compatible_backbone(source, target)
    assert set(filtered) == {"mixtures.video.backbone"}
    with pytest.raises(ValueError, match="key mismatch"):
        compatible_backbone({**source, "unexpected": torch.zeros(1)}, target)
    with pytest.raises(ValueError, match="shape mismatch"):
        compatible_backbone(source, {**target, "mixtures.video.backbone": torch.zeros(4, 4)})


class TinyVAE(torch.nn.Module):
    """Deterministic synthetic latent fixture; this is not a real-VAE smoke."""

    def __init__(self):
        super().__init__()
        self.scale = None

    @property
    def model(self):
        return self

    def encode(self, video, scale):
        return video.mean(dim=1, keepdim=True)[:, :, ::4, ::16, ::16].repeat(1, 48, 1, 1, 1)


def tiny_model(checkpointing=False, action_dim=66):
    video = WanVideoDiT(
        has_image_input=False,
        patch_size=(1, 2, 2),
        in_dim=48,
        hidden_dim=32,
        ffn_dim=64,
        freq_dim=16,
        text_dim=16,
        out_dim=48,
        num_heads=2,
        attn_head_dim=24,
        num_layers=2,
        eps=1e-6,
        seperated_timestep=True,
        fuse_vae_embedding_in_latents=True,
        video_attention_mask_mode="first_frame_causal",
        action_dim=action_dim,
    )
    action = ActionDiT(
        hidden_dim=32,
        action_dim=action_dim,
        ffn_dim=64,
        text_dim=16,
        freq_dim=16,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=24,
        num_layers=2,
    )
    mot = MoT({"video": video, "action": action})
    mot.checkpoint_joint_blocks = checkpointing
    model = SonicWBWAM(video, action, mot, TinyVAE(), text_dim=16, proprio_dim=46)
    model.action_idm_prob = 0.5
    return model


def tiny_sample():
    return {
        "video": torch.randn(1, 3, 5, 32, 32),
        "proprio": torch.randn(1, 1, 46),
        "action": torch.randn(1, 8, ACTION_DIM),
        "context": torch.randn(1, 4, 16),
        "context_mask": torch.ones(1, 4, dtype=torch.bool),
        "has_video": torch.ones(1, dtype=torch.bool),
    }


def test_joint_checkpointing_preserves_losses_and_every_parameter_gradient():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    reference = tiny_model(False)
    checkpointed = copy.deepcopy(reference)
    checkpointed.mot.checkpoint_joint_blocks = True
    sample = tiny_sample()
    results = []
    for model in [reference, checkpointed]:
        torch.manual_seed(99)
        loss, metrics = model(sample)
        loss.backward()
        assert torch.isfinite(loss)
        assert metrics["loss_video"] > 0 and metrics["loss_action"] > 0
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
        assert all(torch.isfinite(g).all() for g in grads.values())
        for prefix in ["video_expert.", "action_expert.", "proprio_encoder."]:
            assert sum(g.abs().sum() for name, g in grads.items() if name.startswith(prefix)) > 0
        results.append((loss.detach(), grads))
    torch.testing.assert_close(results[0][0], results[1][0])
    assert results[0][1].keys() == results[1][1].keys()
    for name, grad in results[0][1].items():
        torch.testing.assert_close(grad, results[1][1][name], rtol=1e-4, atol=1e-5)
