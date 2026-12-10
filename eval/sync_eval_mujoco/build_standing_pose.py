"""Build the shared evaluation stance from the first measured frame of every demonstration."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .paths import DEFAULT_EVAL_ROOT, PARAMETERS, POLICY_DIR, ROOT, STANDING_POSE
from .physics import Physics
from .recording import write_json
from .sonic import BODY_JOINTS, HAND_JOINTS, SonicController


def first_frame(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header, row = next(reader), next(reader)
    fields = {key.split("[")[0]: value for key, value in zip(header, row)}
    joints = {key.split(".")[-2]: float(value) for key, value in fields.items()
              if key.startswith("qpos:") and key.endswith(".angle")}
    try:
        root = [float(fields[f"qpos:pelvis.floating_base_joint.{axis}"])
                for axis in ("z", "qw", "qx", "qy", "qz")]
        speed = [float(fields[f"qvel:pelvis.floating_base_joint.v{axis}"]) for axis in "xyz"]
        hands = [int(fields[f"{side}_hand_close"]) for side in ("left", "right")]
        frame = np.array([*root, *speed, *[joints[n] for n in BODY_JOINTS + HAND_JOINTS], *hands])
        if not np.isfinite(frame).all() or not set(hands) <= {0, 1}:
            raise ValueError("Non-finite pose or invalid hand command")
        return frame
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def modal_stance(root):
    paths = sorted(root.glob("*/*/*/data.csv"))
    if not paths:
        raise ValueError(f"No demonstrations under {root}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = np.stack(list(pool.map(first_frame, paths)))
    rotation = Rotation.from_quat(frames[:, 1:5], scalar_first=True)
    upright = rotation.as_matrix()[:, 2, 2] >= np.cos(np.deg2rad(20))
    standing = (frames[:, 0] >= .65) & upright & (np.linalg.norm(frames[:, 5:8], axis=1) <= .25)
    candidates = np.flatnonzero(standing)
    if not len(candidates):
        raise ValueError("No upright, slow-moving initial frames")
    # Each episode casts one vote. Find the observed pose with the most
    # neighbours within 0.10 rad RMS across the 29 SONIC-controlled joints.
    body = frames[candidates, 8:37]
    tree = cKDTree(body)
    radius = .10 * np.sqrt(len(BODY_JOINTS))
    center = int(np.argmax(tree.query_ball_point(body, radius, return_length=True)))
    members = candidates[sorted(tree.query_ball_point(body[center], radius))]
    hand_modes = Counter(tuple(map(int, h)) for h in frames[members, -2:])
    hand_close = hand_modes.most_common(1)[0][0]
    joints = frames[members, 8:-2].mean(axis=0)
    reference = dict(height_m=float(frames[members, 0].mean()),
                     roll_pitch_rad=rotation[members].as_euler("xyz")[:, :2].mean(axis=0).tolist(),
                     joints=dict(zip(BODY_JOINTS + HAND_JOINTS, joints)), hand_close=list(hand_close))
    digest = hashlib.sha256()
    for path, frame in zip(paths, frames):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + frame.astype("<f8").tobytes())
    source = dict(dataset=root.name, first_frames_sha256=digest.hexdigest(), episodes=len(paths),
                  episodes_by_category=dict(Counter(p.relative_to(root).parts[0] for p in paths)),
                  standing_candidates=len(candidates), modal_members=len(members),
                  modal_center=paths[candidates[center]].relative_to(root).as_posix(),
                  min_height_m=.65, max_tilt_deg=20, max_root_speed_m_s=.25, joint_rms_radius_rad=.10)
    return source, reference


def calibrate(reference):
    scene = DEFAULT_EVAL_ROOT / "Lower-Body-Control/task3/scene_00/scene_43dof.xml"
    sonic = SonicController(POLICY_DIR, threads=1, standing_reference=reference)
    physics = Physics(scene, sonic.parameters, initial_pose="xml")
    physics.set_standing_pose(reference)
    # Keep the last state actually reached under torque control. Verify support
    # and root speed over the last 0.4 s, so a transient contact is insufficient.
    speeds = []
    for tick in range(100):
        physics.standing_step(sonic)
        if tick >= 80:
            if not all(physics.feet_on_floor()) or physics.fallen(.65):
                raise ValueError("Calibration lost upright two-foot support")
            speeds.append(float(np.linalg.norm(physics.data.qvel[physics.root_v:physics.root_v+3])))
    if max(speeds) > .10:
        raise ValueError(f"Unstable calibration, peak root speed {max(speeds):.3f} m/s")
    data = physics.data
    orientation = Rotation.from_matrix(data.xmat[physics.pelvis].reshape(3, 3))
    settled = dict(height_m=float(data.xpos[physics.pelvis, 2] - data.geom("floor").xpos[2]),
                   roll_pitch_rad=orientation.as_euler("xyz")[:2].tolist(),
                   joints=dict(zip(BODY_JOINTS + HAND_JOINTS, data.qpos[physics.qadr])))
    files = [scene, PARAMETERS, POLICY_DIR / "model_encoder.onnx", POLICY_DIR / "model_decoder.onnx",
             POLICY_DIR / "observation_config.yaml"]
    provenance = dict(scene=str(scene.relative_to(ROOT)), mujoco_version=mujoco.__version__,
                      control_steps=physics.control_steps, physics_dt=physics.dt, control_dt=physics.control_dt,
                      final_20_ticks_max_root_speed_m_s=max(speeds),
                      sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    return settled, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Root containing the six demonstration categories")
    parser.add_argument("--output", type=Path, default=STANDING_POSE)
    args = parser.parse_args()
    source, reference = modal_stance(args.dataset)
    settled, calibration = calibrate(reference)
    write_json(args.output, dict(source=source, reference=reference, settled=settled, calibration=calibration))
    print(f"{source['modal_members']}/{source['standing_candidates']} standing starts from "
          f"{source['episodes']} episodes; wrote {args.output}")


if __name__ == "__main__":
    main()
