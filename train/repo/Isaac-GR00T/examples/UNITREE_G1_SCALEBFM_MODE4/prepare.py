"""Build a metadata-only native GR00T view from source mode-4 statistics.

Videos and parquet files are symlinked, never rewritten. The source statistics
retain their original sampling provenance, including any prior filtering policy.
Quantiles are not relabeled as extrema. Native percentile normalization consumes
the H40 q01/q99 arrays and native pose code computes the relative action targets.
"""

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from g1_scalebfm_config import (
    ACTION_KEYS,
    ANCHOR_KEY,
    BODY_NAMES,
    EMBODIMENT,
    HORIZON,
    MODALITIES,
    OUTPUT_FRAME,
)
from gr00t.data.stats import (
    STATS_FINGERPRINTS_KEY,
    _compute_relative_action_fingerprint,
    _compute_stats_fingerprint,
)
import numpy as np


VIEW_NAME = "gr00t_n17_mode4"
SOURCE_FILES = (
    "info.json",
    "modality.json",
    "stats.json",
    "scalebfm.json",
    "relative_stats_heading_h40.json",
    "episodes.jsonl",
    "tasks.jsonl",
)
FEATURE_WIDTHS = {
    "observation.state": 43,
    "observation.projected_gravity": 3,
    "observation.root_pose_world": 9,
    "action.scalebfm": 47,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_stats(stats, shape, *, extrema):
    fields = (
        ("mean", "std", "q01", "q99", "min", "max") if extrema else ("mean", "std", "q01", "q99")
    )
    for field in fields:
        array = np.asarray(stats[field])
        require(
            array.shape == shape and np.isfinite(array).all(),
            f"Invalid {field} statistics: expected {shape}",
        )
    require(np.all(np.asarray(stats["std"]) >= 0), "Negative standard deviation")
    require(np.all(np.asarray(stats["q99"]) >= stats["q01"]), "Reversed quantile bounds")
    if extrema:
        require(np.all(np.asarray(stats["max"]) >= stats["min"]), "Reversed extrema")


def load_source(source):
    blobs = {name: (source / "meta" / name).read_bytes() for name in SOURCE_FILES}
    objects = {name: json.loads(value) for name, value in blobs.items() if name.endswith(".json")}
    info, modality = objects["info.json"], objects["modality.json"]
    contract, relative = objects["scalebfm.json"], objects["relative_stats_heading_h40.json"]
    for data in (contract, relative):
        require(
            data["control_mode"] == 4 and data["link_names"] == list(BODY_NAMES),
            "Expected ScaleBFM mode 4 body order",
        )
        require(data["action_horizon"] == HORIZON, "Expected H40 targets/statistics")
        require(data["model_output_frame"] == OUTPUT_FRAME, "Wrong relative action frame")
        require(
            data["shared_chunk_anchor"] == "observation.root_pose_world",
            "Expected observation-time shared chunk anchor",
        )
    require(
        contract["action_dim"] == 47 and contract["storage_frame"] == "world",
        "Expected 47D world actions",
    )
    require(
        contract["rotation_6d"] == "first_two_rows_of_link_to_world_rotation_matrix_row_major",
        "Expected row-major rot6d",
    )
    require(
        contract["body_target_offset_frames"] == 1, "Dataset must already contain t+1 body targets"
    )
    require(info["fps"] == 50 and relative["anchor_z"] == 0, "Expected 50 Hz, z=0 heading anchor")
    require(
        relative["heading"] == "atan2(R10,R00), radians, world z up", "Wrong heading convention"
    )
    for key, width in FEATURE_WIDTHS.items():
        require(info["features"][key]["shape"] == [width], f"Wrong width for {key}")
        check_stats(objects["stats.json"][key], (width,), extrema=True)
    expected_slices = {
        "left_leg": (0, 6),
        "right_leg": (6, 12),
        "waist": (12, 15),
        "left_arm": (15, 22),
        "left_hand": (22, 29),
        "right_arm": (29, 36),
        "right_hand": (36, 43),
    }
    for key, (start, end) in expected_slices.items():
        field = modality["state"][key]
        require(
            (field["start"], field["end"], field.get("original_key", "observation.state"))
            == (start, end, "observation.state"),
            f"Wrong state binding for {key}",
        )
    for key, width in (("projected_gravity", 3), (ANCHOR_KEY, 9)):
        field = modality["state"][key]
        require(
            (field["start"], field["end"], field["original_key"])
            == (0, width, f"observation.{key}"),
            f"Wrong auxiliary/state binding: {key}",
        )
    for index, key in enumerate(ACTION_KEYS):
        start = index * 9 if index < 5 else 45 + index - 5
        width = 9 if index < 5 else 1
        field = modality["action"][key]
        require(
            (field["start"], field["end"], field["original_key"])
            == (start, start + width, "action.scalebfm"),
            f"Wrong action binding for {key}",
        )
    require(
        modality["video"]["head_camera_left"]["original_key"]
        == "observation.images.head_camera_left",
        "Expected left monocular camera",
    )
    for key in BODY_NAMES:
        check_stats(relative["stats"][key], (HORIZON, 9), extrema=False)
    episodes = [json.loads(line) for line in blobs["episodes.jsonl"].splitlines() if line.strip()]
    require(len(episodes) == info["total_episodes"], "Episode count mismatch")
    require(sum(e["length"] for e in episodes) == info["total_frames"], "Frame count mismatch")
    require(len({e["episode_index"] for e in episodes}) == len(episodes), "Duplicate episode IDs")
    require(
        info["data_path"].startswith("data/") and info["video_path"].startswith("videos/"),
        "Expected relative LeRobot data/video paths",
    )
    return blobs, objects


def atomic_write(path, content):
    if path.is_file() and path.read_bytes() == content:
        return
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare_dataset(source, view=None):
    source = Path(source).resolve()
    view = Path(view).resolve() if view else source / VIEW_NAME
    require(view != source, "The view must not overwrite the source dataset")
    blobs, objects = load_source(source)
    info = deepcopy(objects["info.json"])
    # Keep only consumed low-dimensional features, avoiding a full scan of unrelated telemetry.
    info["features"] = {
        key: value
        for key, value in info["features"].items()
        if key in FEATURE_WIDTHS or "float" not in value["dtype"]
    }
    modality = deepcopy(objects["modality.json"])
    modality["state"] = {
        key: modality["state"][key] for key in [*MODALITIES["state"].modality_keys, ANCHOR_KEY]
    }
    modality["action"] = {key: modality["action"][key] for key in ACTION_KEYS}
    modality["video"] = {"head_camera_left": modality["video"]["head_camera_left"]}
    raw = {key: objects["stats.json"][key] for key in FEATURE_WIDTHS}
    raw[STATS_FINGERPRINTS_KEY] = {
        key: _compute_stats_fingerprint(key, info["features"][key]) for key in FEATURE_WIDTHS
    }
    relative = {key: objects["relative_stats_heading_h40.json"]["stats"][key] for key in BODY_NAMES}
    relative[STATS_FINGERPRINTS_KEY] = {
        key: _compute_relative_action_fingerprint(EMBODIMENT, key) for key in BODY_NAMES
    }
    manifest = {
        "version": 1,
        "source": str(source),
        "embodiment": EMBODIMENT.value,
        "reference_frame": "xy_heading",
        "model_state_dim": 46,
        "action_dim": 47,
        "source_sha256": {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()},
        "relative_stats_sampling": objects["relative_stats_heading_h40.json"]["sampling"],
        "statistics_note": "Imported source world and H40 heading statistics; sampling provenance retained. No extrema invented; use_percentiles is required.",
    }
    view.mkdir(parents=True, exist_ok=True)
    with (view / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = view / "meta"
        meta.mkdir(exist_ok=True)
        for name in ("data", "videos"):
            target = source / name
            require(target.is_dir(), f"Missing {target}")
            link = view / name
            if link.is_symlink():
                require(
                    link.resolve() == target.resolve(),
                    f"View symlink points to another dataset: {link}",
                )
            else:
                require(not link.exists(), f"Refusing to replace {link}")
                link.symlink_to(os.path.relpath(target, view), target_is_directory=True)
        outputs = {
            "info.json": info,
            "modality.json": modality,
            "stats.json": raw,
            "relative_stats.json": relative,
            "gr00t_mode4_view.json": manifest,
        }
        for name, data in outputs.items():
            atomic_write(meta / name, (json.dumps(data, indent=2) + "\n").encode())
        for name in (
            "episodes.jsonl",
            "tasks.jsonl",
            "scalebfm.json",
            "relative_stats_heading_h40.json",
        ):
            atomic_write(meta / name, blobs[name])
    return view


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--view-path", type=Path)
    args = parser.parse_args()
    print(prepare_dataset(args.dataset_path, args.view_path))
