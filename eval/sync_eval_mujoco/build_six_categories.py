"""Build the six-category fixed evaluation set from the recording inventory."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .dataset import evaluation_profile
from .paths import DEFAULT_EVAL_ROOT, ROOT
from .task_ids import TASKS_BY_CATEGORY, task_source
from eval.sync_eval_mujoco_gr00t.assets import inspect_xml


CATEGORY_NAMES = {
    "上肢任务": "Upper-Body-Manipulation",
    "下肢任务": "Lower-Body-Control",
    "长程任务": "Long-Horizon-Execution",
    "双臂任务": "Bimanual-Coordination",
    "全身协调任务": "Whole-Body-Coordination",
    "自适应姿态任务": "Postural-Adaptation",
}


def category_name(name):
    return CATEGORY_NAMES.get(name, name.replace(" ", "-"))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def numbers(values):
    return " ".join(format(float(v), ".17g") for v in values)


def copy_fixed_scene(source, destination):
    """Rebase published mesh/texture paths without reserializing the scene."""
    prefix = os.fsencode(os.path.relpath(ROOT / "mujoco/model", destination.parent)) + b"/"
    xml = re.sub(rb"""(\bfile\s*=\s*["'])(?:\.\./)+mujoco/model/""",
                 lambda match: match[1] + prefix, source.read_bytes())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(xml)


def selected_assets(target, inventory):
    names = {str(Path(name).relative_to(ROOT))
             for xml in target.glob("*/*/scene_*/scene_43dof.xml") for name in inspect_xml(xml)}
    return {name: inventory[name] for name in sorted(names)}


def recorded_bottle_scenes(folder, export, destination, camera, assets):
    """Bake recorded qpos into MJCF rest poses, as in the supplied fixed scenes."""
    recordings = sorted(p.parent for p in folder.glob("*/data.csv"))
    chosen = [recordings[i] for i in np.linspace(0, len(recordings) - 1, 20).round().astype(int)]
    if len(set(chosen)) != 20:
        raise ValueError(f"Expected 20 distinct recordings in {folder}")
    # The published export resolves the recording's includes and missing mesh paths.
    prepared = next((export / "sources/sonic_1/task1").glob("*/prepared.json"))
    receipt = json.loads(prepared.read_text())
    template = prepared.parent / "model_snapshot/scene.xml"
    if hashlib.sha256(template.read_bytes()).hexdigest() != receipt["xml_sha256"]:
        raise ValueError(f"Prepared XML has changed: {template}")
    recording_xml = Path(receipt["source_scene"])
    raw = [(p.name, p.read_bytes()) for p in (recording_xml, recording_xml.with_name("g1_29dof_with_hand.xml"))]
    if recording_xml.parents[5] != folder:
        raise ValueError(f"Scene was prepared for another recording set: {recording_xml}")
    model = mujoco.MjModel.from_xml_path(str(template))
    by_hash = {item["sha256"]: ROOT / path for path, item in assets.items()}
    tree = ET.parse(template)
    for element in tree.iter():
        if filename := element.get("file"):
            digest = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            local = by_hash[digest]
            if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Asset mismatch: {local}")
            element.set("file", os.path.relpath(local, destination / "scene_00"))
    head = camera["cameras"]["head_camera_left"]
    torso = tree.find(f".//body[@name='{head['parent_body']}']")
    height = camera["image_size"][0]
    ET.SubElement(torso, "camera", name="head_camera_left", mode="fixed",
                  pos=numbers(head["position_in_parent_m"]), quat=numbers(head["quaternion_wxyz_in_parent"]),
                  fovy=str(math.degrees(2 * math.atan(height / (2 * head["intrinsic_matrix"][1][1])))))
    inventory = {}
    for i, recording in enumerate(chosen):
        scene = f"scene_{i:02}"
        snapshot = recording / "model_snapshot/mujoco/model/g1"
        if any((snapshot / name).read_bytes() != content for name, content in raw):
            raise ValueError(f"Recording uses a different source model: {recording}")
        with (recording / "data.csv").open() as stream:
            row = next(csv.DictReader(stream))
        qpos = np.asarray([float(row[key]) for key in sorted(
            (k for k in row if k.startswith("qpos:")), key=lambda k: int(k.rsplit("[qpos", 1)[1][:-1]))])
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        xml = copy.deepcopy(tree)
        for body in xml.iter("body"):
            joint = body.find("joint")
            if joint is None:
                joint = body.find("freejoint")
            if joint is None:
                continue
            bid = model.body(body.get("name")).id
            parent = model.body_parentid[bid]
            parent_rotation = data.xmat[parent].reshape(3, 3)
            body.set("pos", numbers(parent_rotation.T @ (data.xpos[bid] - data.xpos[parent])))
            local_quat = np.empty(4)
            mujoco.mju_mat2Quat(local_quat, (parent_rotation.T @ data.xmat[bid].reshape(3, 3)).ravel())
            body.set("quat", numbers(local_quat))
            jid = model.body_jntadr[bid]
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                joint.set("ref", numbers([qpos[model.jnt_qposadr[jid]]]))
                joint.set("springref", numbers([model.qpos_spring[model.jnt_qposadr[jid]]]))
            elif model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Unexpected recorded joint: {joint.attrib}")
        out = destination / scene / "scene_43dof.xml"
        out.parent.mkdir(parents=True)
        xml.write(out, encoding="utf-8", xml_declaration=True)
        fixed = mujoco.MjModel.from_xml_path(str(out))
        initial = mujoco.MjData(fixed)
        mujoco.mj_forward(fixed, initial)
        # Free-joint quaternions q and -q describe the same rotation.
        np.testing.assert_allclose(initial.xpos, data.xpos, atol=1e-8)
        np.testing.assert_allclose(initial.xmat, data.xmat, atol=1e-8)
        np.testing.assert_allclose(fixed.qpos0[model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]],
                                   qpos[model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]], atol=1e-8)
        inventory[scene] = recording.name
    return inventory


def build(source, export, target, base_dataset):
    groups = sorted(p for p in source.iterdir() if p.is_dir())
    catalog = json.loads((export / "selection_manifest_shared_gs.json").read_text())
    entries = {}
    for row in catalog["entries"]:
        group_name, task_name = row["task_id"].split("/")
        entries[category_name(group_name), task_name] = row
    real_frames = {row["source_recording"]: row["source_frames"] for row in catalog["entries"]
                   if row["source_collection"] == "sonic_real"}
    assets = json.loads((base_dataset / "asset_manifest.json").read_text())
    deadlines = json.loads((base_dataset / "eval_timeouts.json").read_text())
    original = {v: json.loads((base_dataset / v / "task_profiles.json").read_text())
                for v in ("sonic_0", "sonic_1_1")}
    profiles, timeouts, categories = {}, {}, {}
    for group in groups:
        category = category_name(group.name)
        categories[category] = {}
        source_tasks = TASKS_BY_CATEGORY[category]
        if {p.name for p in group.iterdir() if p.is_dir()} != set(source_tasks):
            raise ValueError(f"Task inventory differs for {group}")
        for index, original_task in enumerate(source_tasks, 1):
            folder = group / original_task
            task_dir = Path(category) / f"task{index}"
            name = task_dir.as_posix()
            row = entries[category, original_task]
            variant, number = task_source(original_task)
            key = f"task{number}"
            if name in profiles or row["task_name"] != key:
                raise ValueError(f"Ambiguous identity: {folder}")
            dst = target / task_dir
            item = {"original_task": original_task, "source_collection": variant, "source_task": key}
            if variant == "sonic_real":
                if original_task != "sonic_real_task1":
                    raise ValueError(f"Missing goal and scene preparation for {name}")
                camera = base_dataset / "sonic_1_1" / original["sonic_1_1"]["task1"]["camera_file"]
                p90 = float(np.percentile(list(real_frames.values()), 90) / catalog["source_hz"])
                spec = dict(prompt=row["task_prompt"], training_episodes=len(real_frames), p90_seconds=p90)
                timeouts[name] = math.ceil(1.25 * p90 + 2)
                item["first_frame_recordings"] = recorded_bottle_scenes(folder, export, dst, json.loads(camera.read_text()), assets)
                item["timeout_rule"] = "ceil(1.25 * p90_seconds + 2)"
            else:
                orig = base_dataset / variant
                spec = original[variant][key].copy()
                camera = orig / spec["camera_file"]
                for index in range(20):
                    scene = f"scene_{index:02}"
                    copy_fixed_scene(orig / key / scene / "scene_43dof.xml", dst / scene / "scene_43dof.xml")
                timeouts[name] = 40 if original_task == "sonic_0_task22" else deadlines[variant][key]
                item["fixed_scenes"] = str(task_dir)
            if spec["prompt"] != row["task_prompt"] or json.loads(camera.read_text())["camera_config"]["pitch_degrees"] != row["camera_downward_pitch_deg"]:
                raise ValueError(f"Prompt or camera differs for {folder}")
            shutil.copyfile(camera, dst / "camera.json")
            spec.update(task_dir=str(task_dir), camera_file=str(task_dir / "camera.json"), category=category,
                        source_collection=variant, source_task=key)
            profiles[name] = evaluation_profile(name, spec)
            categories[category][task_dir.name] = item
    if set(categories) != set(CATEGORY_NAMES.values()) or any(len(g) != 6 for g in categories.values()):
        raise ValueError("Expected six distinct tasks in each of the six categories")
    save_json(target / "asset_manifest.json", selected_assets(target, assets))
    save_json(target / "task_profiles.json", profiles)
    (target / "task_language_annotations.txt").write_text("".join(
        f"{name}: {spec['prompt']}\n" for name, spec in profiles.items()))
    save_json(target / "eval_timeouts.json", dict(format_version=1, unit="simulation_seconds", sonic_1_1=timeouts))
    save_json(target / "task_manifest.json", dict(source_uri=source.resolve().as_uri(), controller="sonic_1_1",
              scenes_per_task=20, categories=categories))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True, help="Published six-category LeRobot render inventory")
    parser.add_argument("--base-dataset", type=Path, required=True, help="External original dataset with both SONIC versions")
    args = parser.parse_args()
    target = DEFAULT_EVAL_ROOT
    if target.exists():
        parser.error(f"Evaluation set already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        build(args.source.resolve(), args.export.resolve(), Path(staging), args.base_dataset.resolve())
        Path(staging).chmod(target.parent.stat().st_mode & 0o777)
        Path(staging).rename(target)


if __name__ == "__main__":
    main()
