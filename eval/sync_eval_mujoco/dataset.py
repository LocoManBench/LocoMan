"""Resolve the benchmark's fixed scenes, prompts, camera calibrations and deadlines."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from . import gs_bindings
from .dataset_timeouts import load_task_timeouts
from .paths import DEFAULT_EVAL_ROOT
from .task_ids import SOURCE_TASKS, resolve_task, task_source


IMAGE_WIDTH, IMAGE_HEIGHT = 672, 376
VIDEO_FPS, VIDEO_CRF = 50, 18
CAMERA_NEAR_M, CAMERA_FAR_M = 0.025, 100.0
LEFT_VIDEO_COMMENT = (f"MuJoCo head_camera_left {IMAGE_WIDTH}x{IMAGE_HEIGHT} RGB, near={CAMERA_NEAR_M:g}m, "
                      f"far={CAMERA_FAR_M:g}m, camera-aligned headlight, H.264 CRF {VIDEO_CRF}")
HOURGLASS_TRAINING_PROMPT = "Pick up the hourglass from the workbench, then put it in the bottom drawer."
HOURGLASS_EVAL_PROMPT = "Pick up the hourglass from the workbench, put it in the bottom drawer, then close the drawer."


def evaluation_profile(name, profile):
    """Correct the released WB2 instruction without rewriting training annotations."""
    if (SOURCE_TASKS.get(name, name) == "sonic_0_task22"
            and profile["prompt"] == HOURGLASS_TRAINING_PROMPT):
        return dict(profile, training_prompt=profile["prompt"], prompt=HOURGLASS_EVAL_PROMPT)
    return profile


def set_camera_clipping(model):
    # MuJoCo stores these in units of scene extent, while GL uses metres.
    model.vis.map.znear = CAMERA_NEAR_M / model.stat.extent
    model.vis.map.zfar = CAMERA_FAR_M / model.stat.extent


@lru_cache(maxsize=8)
def profiles(root=DEFAULT_EVAL_ROOT):
    root = Path(root)
    mapping = json.loads((root / "task_profiles.json").read_text())
    annotations = dict(line.split(": ", 1) for line in
                       (root / "task_language_annotations.txt").read_text().splitlines() if line)
    if annotations.keys() != mapping.keys():
        raise ValueError(f"Inconsistent task list in {root}")
    result = {}
    for name, profile in mapping.items():
        if name in SOURCE_TASKS:
            source, number = task_source(name)
            if (profile["source_collection"], profile["source_task"]) != (source, f"task{number}"):
                raise ValueError(f"{name}: profile and scoring source disagree")
        if annotations[name] != profile["prompt"]:
            raise ValueError(f"{name}: prompt differs from the task profile")
        # Validate both files before adapting older downloads to the current instructions.
        profile = evaluation_profile(name, profile)
        camera_file = root / profile["camera_file"]
        calibration = camera_file.read_bytes()
        result[name] = dict(profile, camera_file=str(camera_file), camera=json.loads(calibration),
                            camera_sha256=hashlib.sha256(calibration).hexdigest())
    return result


def task_directory(root, name):
    training = profiles(root)
    name = resolve_task(name, training)
    return root / training[name].get("task_dir", name)


def resolve_scenes(args, *, cap_timeout=False):
    root = args.eval_root
    if root.name == "sonic_0":
        raise ValueError("This policy entry point uses SONIC 1.1. For SONIC 0 scenes and scoring, "
                         "run python -m eval.sync_eval_mujoco.validate_sonic_0")
    training = profiles(root)
    name = resolve_task(args.task, training)
    profile = training[name]
    if args.language is not None and args.language != profile["prompt"]:
        raise ValueError(f"{name} requires its evaluation prompt: {profile['prompt']}")
    deadlines = load_task_timeouts(root, "sonic_1_1")
    if deadlines is None or name not in deadlines["seconds"]:
        raise ValueError(f"Missing eval_timeouts.json entry for {name}")
    deadline = deadlines["seconds"][name]
    args.timeout_config_file = deadlines["file"]
    args.timeout_config_sha256 = deadlines["sha256"]
    if args.auto_timeout:
        args.timeout = deadline
    elif cap_timeout:
        args.timeout = min(args.timeout, deadline)
    args.training_profile = dict(profile, timeout_seconds=deadline)
    args.annotations_file = root / "task_language_annotations.txt"
    args.prompt_source = "evaluation profile" if "training_prompt" in profile else args.annotations_file.name
    args.task = args.task_name = name
    args.language = profile["prompt"]
    directory = task_directory(root, name)
    scenes = sorted(directory.glob("scene_*/scene_43dof.xml"), key=lambda p: int(p.parent.name[6:]))
    if args.scene is not None:
        if args.start_index != 1 or args.episodes not in (None, 1):
            raise ValueError("--scene requires --num-scenes 1 and --start-index 1")
        selected = directory / args.scene
        if selected.is_dir():
            selected /= "scene_43dof.xml"
        if selected.resolve() not in {p.resolve() for p in scenes}:
            raise ValueError(f"Unknown scene {selected}")
        selected = [selected.resolve()]
    else:
        start = args.start_index - 1
        count = len(scenes) - start if args.episodes is None else args.episodes
        selected = scenes[start:start + count]
        if count < 1 or len(selected) != count:
            raise ValueError(f"{name}: requested {count} scenes from position {start + 1}, found {len(selected)}")
    if gs_bindings.enabled():
        args.training_profile["gs_scenes"] = gs_bindings.assignments(name, selected, profile["camera"])
    return directory, selected


def configure_training_camera(model, data, scene, *, profile):
    """Use the actual saved training extrinsics, including the per-task pitch."""
    calibration = profile["camera"]
    camera = calibration["cameras"]["head_camera_left"]
    height, width = calibration["image_size"]
    if (width, height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError("Unexpected training image dimensions")
    set_left_camera(model, data, camera, width, height)
    set_camera_clipping(model)
    return dict(camera, name="head_camera_left", width=width, height=height,
                near_m=CAMERA_NEAR_M, far_m=CAMERA_FAR_M, headlight_frame="head_camera_left",
                calibration_file=profile["camera_file"], calibration_sha256=profile["camera_sha256"],
                pitch_down_degrees=calibration["camera_config"]["pitch_degrees"],
                runtime_calibration_override=True, source="checkpoint_training_dataset")


def set_left_camera(model, data, camera, width, height):
    import mujoco
    intrinsic = np.asarray(camera["intrinsic_matrix"])
    cid = model.camera("head_camera_left").id
    model.cam_bodyid[cid] = model.body(camera["parent_body"]).id
    model.cam_mode[cid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    model.cam_targetbodyid[cid] = -1
    model.cam_pos[cid] = camera["position_in_parent_m"]
    model.cam_quat[cid] = camera["quaternion_wxyz_in_parent"]
    model.cam_orthographic[cid] = 0
    model.cam_resolution[cid] = (width, height)
    model.cam_sensorsize[cid] = (width, height)
    model.cam_intrinsic[cid] = (intrinsic[0, 0], intrinsic[1, 1],
                                intrinsic[0, 2] - width/2, intrinsic[1, 2] - height/2)
    model.cam_fovy[cid] = np.rad2deg(2*np.arctan(height/(2*intrinsic[1, 1])))
    mujoco.mj_camlight(model, data)
