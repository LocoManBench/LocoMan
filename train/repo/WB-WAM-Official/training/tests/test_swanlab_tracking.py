import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from omegaconf import OmegaConf
import pytest
from wbwam.sonic_training import SonicTrainer
from wbwam.swanlab_tracking import tracking_run
from wbwam.trainer import Trainer


@pytest.fixture
def tracking_setup(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("SWANLAB_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("SWANLAB_MODE", "cloud")
    cfg = OmegaConf.create({
        "output_dir": str(tmp_path / "run"), "seed": 42, "batch_size": 2,
        "gradient_accumulation_steps": 4, "max_steps": 15000, "learning_rate": 1e-4,
        "data": {"root": "/tmp/data", "num_frames": 9, "action_video_freq_ratio": 5},
    })
    run = MagicMock()
    run.id = "test-run"
    run.mode = "online"
    run.url = "https://swanlab.cn/@example/wbwam/runs/test-run"
    run.__enter__.return_value = run
    run.__exit__.return_value = False
    sdk = SimpleNamespace(init=Mock(return_value=run), Settings=Mock())
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    return cfg, sdk, run


@pytest.mark.parametrize("main,mode", [(False, "cloud"), (True, "disabled")])
def test_only_main_process_starts_tracking(tracking_setup, monkeypatch, main, mode):
    cfg, sdk, _ = tracking_setup
    monkeypatch.setenv("SWANLAB_MODE", mode)
    with tracking_run(cfg, is_main_process=main, world_size=32) as run:
        assert run is None
    sdk.init.assert_not_called()
    assert not Path(cfg.output_dir).exists()


def test_resume_uses_current_step_and_private_run_without_credentials(tracking_setup, monkeypatch):
    cfg, sdk, expected = tracking_setup
    monkeypatch.setenv("SWANLAB_API_KEY", "test-secret")
    monkeypatch.setenv("SWANLAB_PROJECT", "my-wbwam")
    monkeypatch.setenv("SWANLAB_WORKSPACE", "my-team")
    monkeypatch.setenv("SWANLAB_RUN_NAME", "continued-training")
    monkeypatch.setenv("SWANLAB_RUN_ID", "old-run")
    monkeypatch.setenv("SWANLAB_RESUME", "must")
    with tracking_run(cfg, is_main_process=True, world_size=32, start_step=1000, resume="step_001000"):
        pass
    settings = sdk.init.call_args.kwargs
    assert settings["mode"] == "online"
    assert settings["project"] == "my-wbwam"
    assert settings["workspace"] == "my-team"
    assert settings["name"] == "continued-training"
    assert settings["public"] is False
    assert settings["resume"] == "never"
    assert settings["parallel"] == "none"
    assert settings["config"]["effective_batch_size"] == 256
    assert settings["config"]["action_horizon"] == 40
    assert settings["config"]["start_step"] == 1000
    assert settings["config"]["resume_from"] == "step_001000"
    assert "test-secret" not in json.dumps(settings["config"])
    assert not {"SWANLAB_RUN_ID", "SWANLAB_RESUME", "SWANLAB_PROJECT"} & os.environ.keys()
    sdk.Settings.assert_called_once_with(interactive=False)
    info = json.loads((Path(cfg.output_dir) / "swanlab_run.json").read_text())
    assert info["url"] == expected.url
    expected.__exit__.assert_called_once_with(None, None, None)


def test_cloud_does_not_silently_fall_back_to_offline(tracking_setup):
    cfg, _, run = tracking_setup
    run.mode = "offline"
    with pytest.raises(RuntimeError, match="cloud experiment was not created"):
        with tracking_run(cfg, is_main_process=True, world_size=1):
            pytest.fail("Cloud tracking must fail before starting training")
    assert run.__exit__.call_args.args[0] is RuntimeError


@pytest.mark.parametrize("fail", [False, True])
def test_trainer_uploads_jsonl_metrics_and_flushes_on_exit(tracking_setup, monkeypatch, fail):
    cfg, sdk, run = tracking_setup
    trainer = SonicTrainer.__new__(SonicTrainer)
    trainer.cfg = cfg
    trainer.output_dir = cfg.output_dir
    trainer.global_step = 1010
    trainer.resume = "step_001000"
    trainer.wandb_enabled = False
    trainer.wandb_run = None
    trainer.accelerator = SimpleNamespace(is_main_process=True, num_processes=32)
    payload = {"train/loss": 0.5, "train/loss_video": 0.3, "train/loss_action": 0.2, "train/lr": 1e-4}

    def base_train(self):
        # The inherited train loop starts workers before calling _init_wandb.
        sdk.init.assert_not_called()
        self._init_wandb()
        self._wandb_log(payload)
        if fail:
            raise RuntimeError("training failed")

    monkeypatch.setattr(Trainer, "train", base_train)
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            trainer.train()
    else:
        trainer.train()
    record = json.loads((Path(cfg.output_dir) / "metrics.jsonl").read_text())
    step = record.pop("step")
    run.log.assert_called_once_with(record, step=step)
    assert record == payload
    assert step == 1010
    assert run.__exit__.call_args.args[0] is (RuntimeError if fail else None)
    assert trainer.tracking is None


def test_worker_does_not_write_metrics(tracking_setup):
    cfg, _, run = tracking_setup
    trainer = SonicTrainer.__new__(SonicTrainer)
    trainer.accelerator = SimpleNamespace(is_main_process=False)
    trainer.output_dir = cfg.output_dir
    trainer.tracking = run
    trainer.wandb_run = None
    trainer._wandb_log({"train/loss": 0.5})
    run.log.assert_not_called()
    assert not Path(cfg.output_dir).exists()


def test_real_sdk_accepts_launcher_environment_offline(tracking_setup, tmp_path):
    cfg, _, _ = tracking_setup
    env = {key: value for key, value in os.environ.items() if not key.startswith("SWANLAB_")}
    env.update(
        SWANLAB_MODE="offline", SWANLAB_PROJECT="wbwam-sdk-test", SWANLAB_WORKSPACE="",
        SWANLAB_RUN_ID="previous-run", SWANLAB_RESUME="must", SWANLAB_ROOT=str(tmp_path / "sdk"),
    )
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from omegaconf import OmegaConf
from wbwam.swanlab_tracking import tracking_run
cfg = OmegaConf.create(sys.argv[1])
with tracking_run(cfg, is_main_process=True, world_size=32) as run:
    run.log({"train/loss": 0.25}, step=10)
""", OmegaConf.to_yaml(cfg)],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads((Path(cfg.output_dir) / "swanlab_run.json").read_text())
    assert info["mode"] == "offline"
    assert info["project"] == "wbwam-sdk-test"
    assert info["url"] is None
    assert list((Path(cfg.output_dir) / "swanlog").iterdir())


@pytest.fixture
def sync_module():
    spec = importlib.util.spec_from_file_location(
        "metrics_sync", Path(__file__).resolve().parents[1] / "scripts/sync_swanlab_metrics.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sync_preserves_optimizer_steps_and_ignores_incomplete_tail(sync_module):
    run = Mock()
    stream = io.StringIO('{"step": 10, "train/loss": 0.5}\n{"step": 20')
    assert sync_module.sync_metrics(stream, run) == (1, 10)
    run.log.assert_called_once_with({"train/loss": 0.5}, step=10)


def test_sync_follows_partial_line_until_training_completes(sync_module, monkeypatch):
    run = Mock()
    stream = io.StringIO('{"step": 10, "train/loss": 0.5}\n{"step": 20')

    def append_tail(seconds):
        offset = stream.tell()
        stream.seek(0, io.SEEK_END)
        stream.write(', "train/loss": 0.25}\n')
        stream.seek(offset)

    monkeypatch.setattr(sync_module.time, "sleep", append_tail)
    assert sync_module.sync_metrics(stream, run, follow=True, max_steps=20) == (2, 20)
    assert run.log.call_count == 2
    run.log.assert_called_with({"train/loss": 0.25}, step=20)


def test_sync_stops_after_idle_timeout(sync_module, monkeypatch):
    monkeypatch.setattr(sync_module.time, "monotonic", Mock(side_effect=[0, 2]))
    assert sync_module.sync_metrics(io.StringIO(), Mock(), follow=True, idle_timeout=1) == (0, -1)


def test_sync_rejects_step_reset(sync_module):
    stream = io.StringIO('{"step": 20, "train/loss": 0.5}\n{"step": 10, "train/loss": 0.2}\n')
    with pytest.raises(ValueError, match="decreasing metric step"):
        sync_module.sync_metrics(stream, Mock())
