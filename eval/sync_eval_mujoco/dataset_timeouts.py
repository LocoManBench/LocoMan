"""Compute per-attempt simulation limits from the dataset's per-task baselines."""
import hashlib
import json
import math
from pathlib import Path

from .paths import dataset_file
from .task_ids import normalize_task


TASK_TIMEOUT_MULTIPLIER = 2
TIMEOUT_HELP = (f"Simulation seconds per attempt after warmup. Defaults to {TASK_TIMEOUT_MULTIPLIER}x the task "
                "value in eval_timeouts.json. Inference and rendering time are excluded.")


def load_task_timeouts(eval_root, variant):
    path = dataset_file(Path(eval_root).expanduser().resolve(), "eval_timeouts.json")
    if not path.is_file():
        return None
    raw = path.read_bytes()
    config = json.loads(raw)
    if config.get("format_version") != 1 or config.get("unit") != "simulation_seconds":
        raise ValueError(f"{path}: expected format_version=1 and unit=simulation_seconds")
    values = config.get(variant)
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{path}: missing task deadlines for {variant}")
    seconds = {}
    for task, value in values.items():
        if (normalize_task(task) != task or type(value) not in (int, float)
                or not math.isfinite(value) or value <= 0
                or not math.isclose(value / .02, round(value / .02), abs_tol=1e-7, rel_tol=0.)):
            raise ValueError(f"{path}: {variant}/{task} timeout must be a positive multiple of 0.02 seconds")
        seconds[task] = TASK_TIMEOUT_MULTIPLIER * value
    return dict(file=str(path), sha256=hashlib.sha256(raw).hexdigest(), seconds=seconds)
