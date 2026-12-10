"""Single-tick SONIC v1.1 decoder, with the deploy controller's exact layout.

No scheduler, socket, thread, or clock lives here. Each call to ``action``
appends one measured state to history and runs the existing ONNX decoder once.
"""
import ast
from collections import deque
import hashlib
import operator
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation
import yaml

from .paths import PARAMETERS, dataset_standing_pose

# Ordered dimensions match GetObservationRegistry() in g1_deploy_onnx_ref.cpp.
ENCODER_FIELDS = {
    "encoder_mode_4": 4,
    "motion_joint_positions_10frame_step5": 290,
    "motion_joint_velocities_10frame_step5": 290,
    "motion_anchor_orientation_heading_10frame_step5": 60,
    "motion_anchor_orientation_heading": 6,
    "motion_joint_positions_lowerbody_10frame_step5": 120,
    "motion_joint_velocities_lowerbody_10frame_step5": 120,
    "vr_3point_local_target": 9,
    "vr_3point_local_orn_target": 12,
    "smpl_joints_10frame_step1": 720,
    "smpl_anchor_orientation_heading_10frame_step1": 60,
    "motion_joint_positions_wrists_10frame_step1": 60,
}

BODY_JOINTS = (
    [f"{side}_{joint}_joint" for side in ("left", "right")
     for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [f"{side}_{joint}_joint" for side in ("left", "right")
       for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                     "wrist_roll", "wrist_pitch", "wrist_yaw")]
)
HAND_JOINTS = [f"{side}_hand_{joint}_joint" for side in ("left", "right")
               for joint in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1",
                             "middle_0", "middle_1")]
# Protocol v4, zmq_endpoint_interface.hpp. Index/middle have identical targets.
HAND_CLOSED = np.array([0, 1.05, 1.75, -1.57, -1.75, -1.57, -1.75,
                       0, -1.05, -1.75, 1.57, 1.75, 1.57, 1.75])
OBSERVATIONS = ["token_state", "his_base_angular_velocity_10frame_step1",
                "his_body_joint_positions_10frame_step1",
                "his_body_joint_velocities_10frame_step1",
                "his_last_actions_10frame_step1", "his_gravity_dir_10frame_step1"]


def load_parameters(path=PARAMETERS):
    """Read arithmetic constants from the existing C++ header without executing it."""
    source = Path(path).read_text()
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    values = {}
    binary = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * number(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](number(node.left), number(node.right))
        raise ValueError(f"Unsupported parameter expression in {path}: {ast.dump(node)}")

    def parse(expr):
        return number(ast.parse(expr.strip(), mode="eval").body)

    for name, expr in re.findall(r"const\s+double\s+(\w+)\s*=\s*([^;]+);", source):
        values[name] = parse(expr)
    result = {}
    for name in ("default_angles", "kps", "kds", "g1_action_scale",
                 "isaaclab_to_mujoco", "mujoco_to_isaaclab"):
        match = re.search(r"\b" + name + r"\s*=\s*\{(.*?)\};", source, re.S)
        if match is None:
            raise ValueError(f"Missing {name} in {path}")
        result[name] = np.array([parse(v) for v in match[1].split(",") if v.strip()])
        if result[name].shape != (29,) or not np.isfinite(result[name]).all():
            raise ValueError(f"{name} must contain 29 finite values")
    for name in ("isaaclab_to_mujoco", "mujoco_to_isaaclab"):
        if sorted(result[name]) != list(range(29)):
            raise ValueError(f"{name} is not a permutation")
        result[name] = result[name].astype(int)
    if not np.array_equal(result["isaaclab_to_mujoco"][result["mujoco_to_isaaclab"]], np.arange(29)):
        raise ValueError("Joint permutations are not inverse")
    return result


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class SonicController:
    @classmethod
    def for_evaluation(cls, args):
        reference = dataset_standing_pose()["reference"] if args.initial_pose == "dataset" else None
        return cls(args.policy_dir, args.parameters, args.onnx_threads, args.initial_token,
                   standing_reference=reference)

    def __init__(self, policy_dir, parameters=PARAMETERS, threads=2, initial_token=None, *, standing_reference=None):
        self.policy_dir = Path(policy_dir)
        self.parameters = load_parameters(parameters)
        self.config = yaml.safe_load((self.policy_dir / "observation_config.yaml").read_text())
        enabled = [v["name"] for v in self.config["observations"] if v.get("enabled", True)]
        if enabled != OBSERVATIONS:
            raise ValueError("Sync controller requires the SONIC v1.1 994-dim decoder observation layout")
        self.decoder = session(self.policy_dir / "model_decoder.onnx", threads)
        inputs, outputs = self.decoder.get_inputs(), self.decoder.get_outputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 994] or outputs[0].shape != [1, 29]:
            raise ValueError("Expected SONIC decoder [1,994] → [1,29]")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.initial_hands = standing_reference["hand_close"] if standing_reference is not None else [0, 0]
        if initial_token is None:
            self.initial_token = self.encode_standing(threads, standing_reference)
        else:
            self.initial_token = np.asarray(np.load(initial_token, allow_pickle=False), dtype=np.float32)
        if self.initial_token.shape != (64,) or not np.isfinite(self.initial_token).all():
            raise ValueError("Initial token must be finite float32[64] (.npy)")
        self.reset()

    def encode_standing(self, threads, reference=None):
        config = self.config["encoder"]
        fields = [v["name"] for v in config["encoder_observations"] if v.get("enabled", True)]
        mode = next(v for v in config["encoder_modes"] if v["name"] == "g1")
        if (fields != list(ENCODER_FIELDS) or config["dimension"] != 64 or mode["mode_id"] != 0
                or set(mode["required_observations"]) != set(fields[:4])):
            raise ValueError("Standing encoder requires SONIC v1.1 G1 mode 0; supply --initial-token otherwise")
        p = self.parameters
        joints = p["default_angles"]
        orientation = np.eye(3)
        if reference is not None:
            joints = np.array([reference["joints"][name] for name in BODY_JOINTS])
            orientation = Rotation.from_euler("xyz", [*reference["roll_pitch_rad"], 0.]).as_matrix()
        active = {fields[0]: np.zeros(4),
                  fields[1]: np.tile(joints[p["mujoco_to_isaaclab"]], 10),
                  fields[2]: np.zeros(290), fields[3]: np.tile(orientation[:, :2].ravel(), 10)}
        obs = np.concatenate([active.get(f, np.zeros(ENCODER_FIELDS[f])) for f in fields]).astype(np.float32)[None]
        encoder = session(self.policy_dir / "model_encoder.onnx", threads)
        if encoder.get_inputs()[0].shape != list(obs.shape):
            raise ValueError("Encoder input shape does not match observation_config.yaml")
        return encoder.run(None, {encoder.get_inputs()[0].name: obs})[0][0]

    def reset(self):
        self.last_action = np.zeros(29)
        # StateLogger pads absent entries with a zero quaternion. Its quat_rotate
        # maps [0,0,-1] to [0,0,+1] for that sentinel; reproduce this first 9 ticks.
        zero = np.zeros(93)
        zero[-1] = 1
        self.history = deque([zero.copy() for _ in range(10)], maxlen=10)

    def action(self, token, body_q, body_dq, angular_velocity, gravity):
        p = self.parameters
        order = p["mujoco_to_isaaclab"]
        entry = np.concatenate([angular_velocity, (body_q - p["default_angles"])[order],
                                body_dq[order], self.last_action, gravity])
        if entry.shape != (93,) or not np.isfinite(entry).all():
            raise ValueError("Invalid measured SONIC state")
        self.history.append(entry)
        history = np.asarray(self.history)
        obs = np.concatenate([token, history[:, :3].ravel(), history[:, 3:32].ravel(),
                              history[:, 32:61].ravel(), history[:, 61:90].ravel(),
                              history[:, 90:93].ravel()]).astype(np.float32)[None]
        if obs.shape != (1, 994) or not np.isfinite(obs).all():
            raise ValueError("Invalid SONIC observation")
        raw = self.decoder.run([self.output_name], {self.input_name: obs})[0][0]
        if raw.shape != (29,) or not np.isfinite(raw).all():
            raise ValueError("SONIC returned invalid action")
        self.last_action = raw.astype(np.float64)
        target = p["default_angles"] + raw[p["isaaclab_to_mujoco"]] * p["g1_action_scale"]
        return target, raw.copy(), obs[0].copy()

    def metadata(self):
        files = [self.policy_dir / "model_decoder.onnx", self.policy_dir / "observation_config.yaml"]
        encoder = self.policy_dir / "model_encoder.onnx"
        if encoder.is_file():
            files.append(encoder)
        hashes = {}
        for path in files:
            with path.open("rb") as stream:
                hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"parameters": {k: v.tolist() for k, v in self.parameters.items()},
                "initial_token": self.initial_token.tolist(),
                "sha256": hashes}
