"""Bind benchmark scene numbers to the frozen SONIC FPV training appearances."""
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

from .paths import DEFAULT_EVAL_ROOT, ROOT
from .task_ids import SOURCE_TASKS


CONFIG = ROOT / "eval/isaacsim/gs_scenes.json"
ASSETS = ROOT / "data/isaacsim_gs"


def enabled():
    return bool(os.environ.get("LOCOMAN_GS_ROOT"))


def config_path():
    return Path(os.environ.get("LOCOMAN_GS_CONFIG", CONFIG)).expanduser().resolve()


def renderer_sources():
    """Include the appearance config and Kit implementation in evaluation fingerprints."""
    directory = CONFIG.parent
    return [config_path(), directory / "isaaclab.patch", directory / "requirements.txt",
            *sorted(directory.glob("*.py"))]


def video_comment(binding):
    # In particular, don't reuse a rerender of a MuJoCo trajectory with a
    # different pinned background when resuming render-all.
    return ("Isaac Sim RTX + NuRec head_camera_left 672x376 RGB, MuJoCo poses, "
            f"scene={binding['scene_id']}, plan={binding['plan_id']}")


@lru_cache(maxsize=2)
def load_bindings(path):
    """Read only the portable release config. The source plans are needed at export time only."""
    config = json.loads(path.read_text())
    if config["version"] != 1 or config["stereo_baseline_m"] <= 0:
        raise ValueError(f"Unsupported GS camera config in {path}")
    pools = {}
    for task, settings in config["tasks"].items():
        pool = []
        ids = set()
        for placement in settings["scenes"]:
            name = placement["scene_id"]
            rotation = placement["rotation_xyz_deg"]
            if (name in ids or len(rotation) != 3 or len(placement["position_m"]) != 3
                    or name not in config["assets"]):
                raise ValueError(f"Invalid or duplicate GS placement for {task}/{name}")
            ids.add(name)
            pool.append(dict(config["assets"][name], **placement, task_id=task, gs_yaw_deg=rotation[2],
                             plan_id=settings["plan_id"], camera_pitch_deg=settings["camera_pitch_deg"],
                             camera_config=config["camera_config"], stereo_baseline_m=config["stereo_baseline_m"],
                             robot=config["robot"], robot_bytes=config["robot_bytes"]))
        pools[task] = pool
    return pools


def asset_root():
    return Path(os.environ.get("LOCOMAN_GS_ROOT") or ASSETS).expanduser().resolve()


def _check_asset(root, entry, key, context):
    asset = root / entry[key]
    if not asset.resolve().is_relative_to(root):
        raise ValueError(f"{key} must be inside {root}: {asset}")
    if not asset.is_file():
        raise FileNotFoundError(f"{context}: missing {key} at {asset}")
    if asset.stat().st_size != entry[key + "_bytes"]:
        raise ValueError(f"{context}: {asset} size differs from training")


def assignments(task, scenes, calibration):
    root = asset_root()
    config = config_path()
    task = next((key for key, source in SOURCE_TASKS.items() if source == task), task)
    pool = load_bindings(config).get(task, [])
    override = os.environ.get("LOCOMAN_GS_SCENE")
    if override:
        pool = [entry for entry in pool if entry["scene_id"] == override]
    if not pool:
        raise ValueError(f"{task}: no training GS binding for {override or 'this task'} in {root}")
    camera = calibration["camera_config"]
    selected = {}
    for scene in scenes:
        name = Path(scene).parent.name
        # Use the physical scene ID, independent of slicing, policy RNG, retries and GPU assignment.
        entry = pool[int(name.removeprefix("scene_")) % len(pool)]
        if (entry["camera_pitch_deg"] != camera["pitch_degrees"]
                or entry["camera_config"]["intrinsics"] != camera["intrinsics"]):
            raise ValueError(f"{task}: evaluation camera differs from GS training")
        for key in ("gs_asset", "environment_hdr", "robot"):
            _check_asset(root, entry, key, f"{task}/{name}")
        selected[name] = entry
    return selected


def scene_ids(profile):
    return {name: scene["scene_id"] for name, scene in profile["gs_scenes"].items()}


def write_plan(output, tasks):
    """Human-readable mapping for comparing the same test set across policy runs."""
    fields = ("task_id", "scene_id", "gs_yaw_deg", "rotation_xyz_deg", "position_m", "gs_exposure_ev", "dome_intensity",
              "camera_pitch_deg", "gs_asset", "environment_hdr", "plan_id")
    with (output / "gs_scenes.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["eval_task", "mujoco_scene", *fields])
        for task, profile in tasks:
            for name, binding in profile["gs_scenes"].items():
                writer.writerow([task, name, *(binding[k] for k in fields)])


def _benchmark_file(saved):
    """Resolve a benchmark file after moving a recorded trajectory to another checkout."""
    path = Path(saved)
    if not path.is_file():
        for folder in path.parents:
            if folder.name == DEFAULT_EVAL_ROOT.name:
                local = DEFAULT_EVAL_ROOT / path.relative_to(folder)
                if local.is_file() and local.resolve().is_relative_to(DEFAULT_EVAL_ROOT.resolve()):
                    return local
    return path


def _replay_binding(saved):
    """Map pre-release absolute paths to the same GS and HDR without rebinding the scene."""
    keys = ("gs_asset", "environment_hdr")
    if not any(Path(saved[key]).is_absolute() for key in keys):
        return saved
    root = asset_root()
    for pool in load_bindings(config_path()).values():
        for entry in pool:
            if (entry["scene_id"] != saved["scene_id"] or entry["plan_id"] != saved.get("plan_id")
                    or any(entry[k + "_bytes"] != saved.get(k + "_bytes") for k in keys)):
                continue
            for key in keys:
                _check_asset(root, entry, key, saved["scene_id"])
            return {**saved, **{key: entry[key] for key in keys}}
    return saved


def replay_spec(output):
    """Use the saved placement, or bind an earlier MuJoCo-only evaluation by scene number."""
    path = output / "result.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    if "gs" in record:
        return _benchmark_file(record["scene"]), _replay_binding(record["gs"]), record["camera"]
    if not enabled():
        return None
    if "scene" not in record or "camera" not in record:
        raise ValueError(f"GS replay needs the original evaluation scene and camera in {path}")
    scene = _benchmark_file(record["scene"])
    task = record.get("task") or "/".join(scene.parts[-4:-2])
    camera = record["camera"]
    calibration = json.loads(_benchmark_file(camera["calibration_file"]).read_text())
    return scene, assignments(task, [scene], calibration)[scene.parent.name], camera
