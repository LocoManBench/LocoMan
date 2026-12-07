"""Mode-4 row/geometry/normalization checks and actual tiny-MoT gradients."""

import ast
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_sonic_mujoco import tiny_model
import torch
from wbwam.datasets.scalebfm_mode4 import (
    ANCHOR_KEY,
    BODY_NAMES,
    ScaleBFMMode4Dataset,
    ScaleBFMMode4Normalizer,
    rot6d_to_matrix,
    transform_actions,
)
from wbwam.datasets.sonic_mujoco import PROMPT_TEMPLATE, STATE_ORDER, text_cache_path

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "datasets/scalebfm_0_1_1_mujoco_fixed_left_vga_all_rot6d_mode4/lerobot_scalebfm"


@pytest.fixture(scope="module")
def dataset():
    if not DATA.exists():
        pytest.skip("Local merged ScaleBFM dataset is unavailable")
    return ScaleBFMMode4Dataset(DATA, use_text_embed_cache=False)


@pytest.fixture(scope="module")
def reference_geometry():
    path = ROOT / "repo/openpi/src/openpi/training/g1_scalebfm_data.py"
    names = {
        "rot6d_to_matrix",
        "pelvis_heading_pose",
        "_transform_actions",
        "world_to_relative_actions",
        "relative_to_world_actions",
    }
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"np": np, "body_names_for_mode": lambda mode: BODY_NAMES}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def test_geometry_matches_existing_mode4_for_tilted_heading_and_roundtrip(reference_geometry):
    rng = np.random.default_rng(88)
    for _ in range(8):
        root = rng.normal(size=9).astype(np.float32)
        world = rng.normal(size=(40, 47)).astype(np.float32)
        # Stored rotations are valid SO(3) matrices, not almost-collinear random rows.
        rotations, _ = np.linalg.qr(rng.normal(size=(40, 5, 3, 3)))
        rotations[..., :, 2] *= np.linalg.det(rotations)[..., None]
        world[:, :45].reshape(40, 5, 9)[..., 3:] = rotations[..., :2, :].reshape(40, 5, 6)
        world[:, -2:] = rng.integers(0, 2, size=(40, 2))
        expected = reference_geometry["world_to_relative_actions"](world, root, control_mode=4)
        actual = transform_actions(world, root)
        np.testing.assert_allclose(actual, expected, atol=2e-6)
        restored = transform_actions(actual, root, to_world=True)
        np.testing.assert_allclose(
            restored[:, :45].reshape(40, 5, 9)[..., :3], world[:, :45].reshape(40, 5, 9)[..., :3], atol=2e-6
        )
        np.testing.assert_allclose(
            rot6d_to_matrix(restored[:, :45].reshape(40, 5, 9)[..., 3:]),
            rot6d_to_matrix(world[:, :45].reshape(40, 5, 9)[..., 3:]),
            atol=2e-6,
        )
        raised = root.copy()
        raised[2] += 100
        np.testing.assert_array_equal(transform_actions(world, raised), actual)
        np.testing.assert_array_equal(restored[:, -2:], world[:, -2:])


def test_real_rows_no_extra_shift_anchor_not_model_state(dataset, reference_geometry):
    raw = dataset.raw_sample(7, images=False)
    table = pq.read_table(dataset.path("data", raw["episode_index"]))
    values = {
        key: np.asarray(table[key].to_pylist(), np.float32)
        for key in ("observation.state", "observation.projected_gravity", ANCHOR_KEY, "action.scalebfm")
    }
    np.testing.assert_array_equal(
        raw["state"],
        np.concatenate(
            [
                values["observation.state"][7, STATE_ORDER],
                values["observation.projected_gravity"][7],
            ]
        ),
    )
    np.testing.assert_array_equal(raw["actions_world"], values["action.scalebfm"][7:47])
    np.testing.assert_array_equal(raw["root_pose_world"], values[ANCHOR_KEY][7])
    expected = reference_geometry["world_to_relative_actions"](
        values["action.scalebfm"][7:47],
        values[ANCHOR_KEY][7],
        control_mode=4,
    )
    np.testing.assert_allclose(raw["action"], expected, atol=2e-6)
    assert raw["state"].shape == (46,)
    assert raw["action"].shape == (40, 47)


def test_real_episode_boundary_video_alignment_and_masks(dataset):
    boundary = int(dataset.ends[0])
    raw = dataset.raw_sample(boundary - 1)
    following = dataset.raw_sample(boundary, images=False)
    assert raw["video_frame_indices"][-1] == dataset.episodes[0]["length"] - 1
    np.testing.assert_array_equal(np.diff(raw["video_frame_indices"]), 5)
    assert following["episode_index"] != raw["episode_index"] and following["frame_index"] == 0
    sample = dataset[boundary - 1]
    assert sample["video"].shape == (3, 9, 224, 224)
    assert sample["proprio"].shape == (1, 46)
    assert sample["action"].shape == sample["action_dim_is_pad"].shape == (40, 47)
    assert not sample["action_is_pad"].any() and not sample["image_is_pad"].any()
    assert ANCHOR_KEY not in sample and "root_pose_world" not in sample
    assert torch.isin(sample["action"][:, -2:], torch.tensor([0.0, 1.0])).all()
    with pytest.raises(IndexError):
        dataset.raw_sample(len(dataset))


def test_horizon_quantiles_binary_hands_and_checkpoint_stats_roundtrip(dataset, tmp_path):
    normalizer = dataset.normalizer
    source = normalizer.source_stats["relative"]["stats"]
    np.testing.assert_array_equal(
        normalizer.action_low,
        np.concatenate([np.asarray(source[body]["q01"], np.float32) for body in BODY_NAMES], axis=-1),
    )
    raw = dataset.raw_sample(3, images=False)["action"]
    normalized = normalizer.normalize_action(raw)
    span = normalizer.action_high - normalizer.action_low
    expected = np.where(
        span > 1e-6, np.clip(2 * (raw[:, :45] - normalizer.action_low) / np.maximum(span, 1e-6) - 1, -1, 1), 0
    )
    np.testing.assert_allclose(normalized[:, :45], expected)
    np.testing.assert_array_equal(normalized[:, -2:], raw[:, -2:])
    path = tmp_path / "dataset_stats.json"
    path.write_text(json.dumps(normalizer.source_stats))
    restored = ScaleBFMMode4Normalizer(path)
    np.testing.assert_array_equal(restored.normalize_action(raw), normalized)
    invalid = raw.copy()
    invalid[0, -1] = 0.5
    with pytest.raises(ValueError, match="hand labels"):
        restored.normalize_action(invalid)
    invalid_stats = copy.deepcopy(normalizer.source_stats)
    invalid_stats["relative"]["stats"][BODY_NAMES[0]]["q99"][0][0] = -1e9
    with pytest.raises(ValueError, match="quantiles"):
        ScaleBFMMode4Normalizer(invalid_stats)


@pytest.mark.parametrize(
    "field,value",
    [
        ("control_mode", 0),
        ("body_target_offset_frames", 0),
        ("storage_frame", "relative"),
        ("link_names", list(reversed(BODY_NAMES))),
        ("action_horizon", 50),
    ],
)
def test_reject_wrong_mode_schema_before_loading_data(dataset, tmp_path, field, value):
    meta = tmp_path / "meta"
    meta.mkdir()
    schema = dict(dataset.schema)
    schema[field] = value
    (meta / "scalebfm.json").write_text(json.dumps(schema))
    with pytest.raises(ValueError, match=field):
        ScaleBFMMode4Dataset(tmp_path)


@pytest.mark.parametrize(
    "kwargs", [{"num_frames": 33, "action_video_freq_ratio": 4}, {"num_frames": 5, "action_video_freq_ratio": 10}]
)
def test_reject_other_temporal_recipes(dataset, kwargs):
    with pytest.raises(ValueError, match="9 video frames"):
        ScaleBFMMode4Dataset(DATA, use_text_embed_cache=False, **kwargs)


def test_mode4_prompts_do_not_reuse_sonic_embeddings(dataset):
    assert len(dataset.unique_prompts()) == len(set(dataset.tasks.values()))
    task = next(iter(dataset.tasks.values()))
    assert text_cache_path("/tmp/cache", dataset.prompt_template.format(task=task)) != text_cache_path(
        "/tmp/cache", PROMPT_TEMPLATE.format(task=task)
    )


def test_mode4_real_mot_backward_and_optimizer_step():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = tiny_model(checkpointing=True, action_dim=47)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.action_expert.head.weight.detach().clone()
    loss, metrics = model(
        {
            "video": torch.randn(1, 3, 9, 32, 32),
            "proprio": torch.randn(1, 1, 46),
            "action": torch.randn(1, 40, 47),
            "context": torch.randn(1, 4, 16),
            "context_mask": torch.ones(1, 4, dtype=torch.bool),
            "has_video": torch.ones(1, dtype=torch.bool),
        }
    )
    loss.backward()
    assert torch.isfinite(loss) and metrics["loss_video"] > 0 and metrics["loss_action"] > 0
    for expert in (model.video_expert, model.action_expert, model.proprio_encoder):
        grads = [p.grad for p in expert.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    optimizer.step()
    assert not torch.equal(before, model.action_expert.head.weight)
