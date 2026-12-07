"""Rank-zero SwanLab tracking for the SONIC training entry point."""

from contextlib import contextmanager
import json
import os
from pathlib import Path


@contextmanager
def tracking_run(
    cfg, *, is_main_process, world_size, start_step=0, resume=None,
    metadata_filename="swanlab_run.json",
):
    """Create an experiment and flush metrics on both success and failure."""
    mode = os.environ.get("SWANLAB_MODE", "disabled")
    if not is_main_process or mode == "disabled":
        yield None
        return
    if mode not in {"cloud", "offline"}:
        raise ValueError("SWANLAB_MODE must be cloud, offline, or disabled")

    # Match the other workspace launchers: checkpoint resumes create a new run.
    os.environ.pop("SWANLAB_RUN_ID", None)
    os.environ.pop("SWANLAB_RESUME", None)
    # SDK 0.9 treats SWANLAB_PROJECT as JSON settings. Consume the launcher's
    # plain name before importing the SDK, then pass it as an explicit argument.
    project = os.environ.pop("SWANLAB_PROJECT", "wbwam-g1-sonic-mujoco")
    workspace = os.environ.pop("SWANLAB_WORKSPACE", None) or None
    import swanlab

    output = Path(cfg.output_dir)
    batch = int(cfg.batch_size)
    accumulation = int(cfg.gradient_accumulation_steps)
    # Only training fields: never serialize environment variables or credentials.
    config = {
        "model": "WB-WAM SONIC MuJoCo",
        "seed": int(cfg.seed),
        "dataset": str(cfg.data.root),
        "per_device_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "world_size": world_size,
        "effective_batch_size": batch * accumulation * world_size,
        "max_train_steps": int(cfg.max_steps),
        "learning_rate": float(cfg.learning_rate),
        "num_video_frames": int(cfg.data.num_frames),
        "video_stride": int(cfg.data.action_video_freq_ratio),
        "action_horizon": (int(cfg.data.num_frames) - 1) * int(cfg.data.action_video_freq_ratio),
        "start_step": start_step,
        "resume_from": str(resume) if resume else None,
    }
    with swanlab.init(
        project=project,
        workspace=workspace,
        name=os.environ.get("SWANLAB_RUN_NAME") or output.name,
        mode="online" if mode == "cloud" else mode,
        log_dir=str(output / "swanlog"),
        public=False,
        resume="never",
        parallel="none",
        settings=swanlab.Settings(interactive=False),
        config=config,
    ) as run:
        url = run.url if run.mode == "online" else None
        if mode == "cloud" and not url:
            raise RuntimeError("SwanLab cloud experiment was not created")
        info = {"id": run.id, "url": url, "project": project, "mode": run.mode}
        output.mkdir(parents=True, exist_ok=True)
        (output / metadata_filename).write_text(json.dumps(info, indent=2) + "\n")
        print(f"SwanLab: {url or mode}", flush=True)
        yield run
