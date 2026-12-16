"""Freeze a validated render campaign into portable GS evaluation assets."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.sync_eval_mujoco.paths import ROOT
from eval.sync_eval_mujoco.task_ids import SOURCE_TASKS


def read_campaign(root):
    # The TSV fixes the per-task order. The render plans supply the actual
    # NuRec packages and HDRs, including the separately aligned washrooms.
    config_path = root / "lerobot/meta/render_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else None
    entries = {}
    for group in ("main", "washroom"):
        plan = json.loads((root / group / "shared_gs/plan.json").read_text())
        settings = plan["settings"]
        if (not settings["disable_randomization"] or settings["camera_config"]["mode"] != "left"
                or settings["image_randomization"] != "off" or settings["backend"] != "standard"
                or not settings["first_pose_preroll"] or settings["source_hz"] != 50 or settings["fps"] != 50):
            raise ValueError(f"{group}: expected the fixed 50 Hz left-camera training plan")
        if config and (config["render_plans"][group] != plan["plan_id"]
                       or config["camera_config"] != settings["camera_config"]
                       or config["resolution"] != [672, 376] or config["source_hz"] != 50 or config["downsample"] != 1):
            raise ValueError(f"{group}: GS plan differs from {config_path}")
        for batch in plan["batches"]:
            fixed = batch["fixed_appearance"]
            key = fixed["task_id"], fixed["scene_id"]
            transform = batch["gs_base_transform"]
            if (transform["position"] != fixed["position_m"]
                    or transform["rotation_xyz_deg"] != [0, 0, fixed["gs_yaw_deg"]]
                    or batch["gs_exposure"] != fixed["gs_exposure_ev"]):
                raise ValueError(f"Conflicting transforms or exposure for {key}")
            entry = dict(fixed, plan_id=plan["plan_id"], gs_asset=batch["gs_asset"],
                         environment_hdr=batch["environment_hdr"], dome_intensity=batch["ambient_intensity"],
                         camera_config=settings["camera_config"])
            # One washroom has a window-specific HDR and a differently named USDZ.
            # The shared index defines the pair.
            for field, catalog in (("gs_asset", "assets"), ("environment_hdr", "hdrs")):
                item = settings[catalog][batch["gs_index"]]
                if item["path"] != entry[field]:
                    raise ValueError(f"Conflicting {field} for {key}")
                entry[field + "_bytes"] = item["bytes"]
            if entries.setdefault(key, entry) != entry:
                raise ValueError(f"Multiple appearances for {key}")

    pools = {}
    with (root / "task_scene_bindings.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["task"], row["scene_id"]
            entry = entries.pop(key, None)
            if (entry is None or entry["position_m"] != list(map(float, row["gs_position_xyz_m"].split(",")))
                    or any(entry[k] != float(row[k]) for k in ("gs_yaw_deg", "gs_exposure_ev", "dome_intensity"))):
                raise ValueError(f"Missing, duplicate or inconsistent GS binding for {key}")
            entry["camera_pitch_deg"] = float(row["camera_pitch_deg"])
            source = row["task"].split("/")[-1]
            pool = pools.setdefault(source, [])
            if pool and pool[0]["task_id"] != row["task"]:
                raise ValueError(f"Ambiguous source task {source}")
            pool.append(entry)
    if entries:
        raise ValueError(f"Missing GS bindings for {list(entries)}")
    return pools


def export_config(campaign, robot, output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite GS assets {output}")
    pools = read_campaign(campaign)
    tasks = {source: public for public, source in SOURCE_TASKS.items()}
    assets = {}
    paths = {"ours_g1.usd": robot}
    config = dict(version=1, robot="ours_g1.usd", robot_bytes=robot.stat().st_size,
                  stereo_baseline_m=0.12, assets=assets, tasks={})
    for source, pool in pools.items():
        task = tasks[source]
        first = pool[0]
        settings = dict(camera_pitch_deg=first["camera_pitch_deg"], plan_id=first["plan_id"], scenes=[])
        config["tasks"][task] = settings
        for entry in pool:
            if (config.setdefault("camera_config", entry["camera_config"]) != entry["camera_config"]
                    or settings["camera_pitch_deg"] != entry["camera_pitch_deg"]
                    or settings["plan_id"] != entry["plan_id"]):
                raise ValueError(f"Inconsistent camera or render plan for {task}")
            name = entry["scene_id"]
            asset = {k: entry[k] for k in ("gs_asset_bytes", "environment_hdr_bytes", "dome_intensity", "gs_exposure_ev")}
            for field, suffix in (("gs_asset", "usdz"), ("environment_hdr", "hdr")):
                relative = f"scenes/{name}.{suffix}"
                path = Path(entry[field])
                if paths.setdefault(relative, path) != path or path.stat().st_size != entry[field + "_bytes"]:
                    raise ValueError(f"Conflicting or changed {field} for {name}")
                asset[field] = relative
            if assets.setdefault(name, asset) != asset:
                raise ValueError(f"Inconsistent environment for {name}")
            settings["scenes"].append(dict(scene_id=name, position_m=entry["position_m"],
                                          rotation_xyz_deg=[0, 0, entry["gs_yaw_deg"]]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".isaacsim-gs-") as temp:
        stage = Path(temp) / output.name
        (stage / "scenes").mkdir(parents=True)
        for target, path in sorted(paths.items()):
            shutil.copyfile(path, stage / target)
        stage.rename(output)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Campaign containing task_scene_bindings.tsv and render plans")
    parser.add_argument("robot", type=Path, help="Training G1 USD")
    parser.add_argument("--output", type=Path, default=ROOT / "data/isaacsim_gs")
    parser.add_argument("--config", type=Path, default=ROOT / "eval/isaacsim/gs_scenes.json")
    args = parser.parse_args()
    config = export_config(args.source, args.robot, args.output)
    if set(config["tasks"]) != set(SOURCE_TASKS):
        raise ValueError("Incomplete six-category GS task list")
    args.config.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Exported {len(config['tasks'])} tasks and {len(config['assets'])} backgrounds")
