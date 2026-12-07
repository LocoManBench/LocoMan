import json

import pytest

from eval.sync_eval_mujoco_wbwam.checkpoint import metadata_paths, resolve


def test_standalone_weight_uses_adjacent_training_metadata(tmp_path):
    weight = tmp_path / "step_014000.pt"
    with weight.open("wb") as stream:
        stream.truncate(1024**3)
    files = resolve(weight)
    assert (files.path, files.weights, files.step) == (weight, weight, 14000)
    assert files.run_dir == tmp_path
    assert metadata_paths(weight) == [tmp_path / "config.yaml", tmp_path / "dataset_stats.json"]


def test_training_state_requires_a_matching_completion_marker(tmp_path):
    state = tmp_path / "checkpoints/state/step_015000"
    state.mkdir(parents=True)
    (state / "complete.json").write_text(json.dumps({"step": 15000}))
    (state / "trainer_state.json").write_text(json.dumps({"global_step": 14000}))
    with pytest.raises(ValueError, match="training step disagree"):
        resolve(state)
