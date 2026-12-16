"""WBWAM evaluation inputs and source fingerprints."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

from eval.sync_eval_mujoco import gs_bindings
from eval.sync_eval_mujoco.dataset import configure_training_camera, resolve_scenes
from eval.sync_eval_mujoco.paths import DEFAULT_EVAL_ROOT, POLICY_DIR, ROOT, STANDING_POSE
from .paths import CHECKPOINT, PACKAGE, SERVER_PYTHON, WBWAM

VARIANTS = {"sonic_1_1": dict(checkpoint=CHECKPOINT, policy_dir=POLICY_DIR, eval_root=DEFAULT_EVAL_ROOT,
                              package=__package__, settle_seconds=.4, port=31550)}


def hashes(paths):
    def digest(path):
        return str(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(digest, paths))


def model_sources():
    return sorted(WBWAM.rglob("*.py"))


def source_paths():
    paths = [*model_sources(), *PACKAGE.glob("*.py"), PACKAGE / "run.sh", PACKAGE / "normalization.json", STANDING_POSE,
             *sorted((ROOT / "eval/sync_eval_mujoco").glob("*.py")), *sorted((ROOT / "eval/sync_eval_mujoco/tasks").glob("*.py"))]
    paths.extend(ROOT / "eval/sync_eval_mujoco_gr00t" / name for name in ("task_goals.py", "relaxed_goals.py", "asset_regions.py"))
    if gs_bindings.enabled():
        paths.extend(gs_bindings.renderer_sources())
    return sorted(set(paths))
