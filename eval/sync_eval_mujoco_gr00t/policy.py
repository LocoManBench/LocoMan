"""Training-compatible GR00T observations, bounded RPC, and action validation."""
from pathlib import Path
import io

import msgpack
import msgpack_numpy
import numpy as np
import zmq

from eval.sync_eval_mujoco.policy import Chunk, ObservationBuilder as BodyObservationBuilder, StandingPolicy


class ObservationBuilder(BodyObservationBuilder):
    """Use the G1 deployment's left-hand coupling and root quaternion for GR00T."""
    couple_left_hand = True


def encode(value):
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        raise TypeError("Object arrays cannot be sent to GR00T")
    return msgpack_numpy.encode(value)


def decode(value):
    if isinstance(value, dict):
        if value.get("__ndarray_class__", value.get(b"__ndarray_class__")):
            return np.load(io.BytesIO(value.get("as_npy", value.get(b"as_npy"))), allow_pickle=False)
        if value.get(b"nd", value.get("nd")) and value.get(b"kind", value.get("kind")) in (b"O", "O"):
            raise ValueError("Object arrays cannot be received from GR00T")
    return msgpack_numpy.decode(value)


class RPCClient:
    """The official endpoint/msgpack wire format without importing model code.

    Importing gr00t.policy.server_client executes policy/__init__.py, which
    imports Torch and Transformers even in the CPU simulator. Only the simple
    ping/reset/get_action/metadata endpoints are needed by this evaluator.
    """
    def __init__(self, host, port, timeout_seconds):
        self.address = f"tcp://{host}:{port}"
        self.timeout_ms = max(1, round(timeout_seconds * 1000))
        self.context = zmq.Context()
        self.socket = None
        self._init_socket()

    def _init_socket(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.IMMEDIATE, 1)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.address)

    def call_endpoint(self, endpoint, data=None, requires_input=True):
        request = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        try:
            self.socket.send(msgpack.packb(request, default=encode))
            payload = self.socket.recv()
        except zmq.Again as error:
            self._init_socket()
            raise TimeoutError(f"GR00T {endpoint} timed out at {self.address}") from error
        if payload == b"ERROR":
            raise RuntimeError("GR00T server returned ERROR")
        result = msgpack.unpackb(payload, object_hook=decode, raw=False)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"GR00T server: {result['error']}")
        return result

    def ping(self):
        try:
            return self.call_endpoint("ping", requires_input=False).get("status") == "ok"
        except TimeoutError:
            return False

    def reset(self):
        return self.call_endpoint("reset", {"options": None})

    def get_action(self, observation, options=None):
        return self.call_endpoint("get_action", {"observation": observation, "options": options})

    def close(self):
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None
        if self.context is not None:
            self.context.term()
            self.context = None


def make_client(host, port, timeout_seconds):
    return RPCClient(host, port, timeout_seconds)


def validate_metadata(metadata, checkpoint=None):
    expected = dict(model_type="Gr00tN1d7", embodiment="unitree_g1_sonic", state_dim=46,
                    action_dim=66, action_horizon=40, action_publish_hz=50,
                    camera="head_camera_left", rtc_enabled=False)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Incompatible GR00T SONIC server {key}: {metadata.get(key)!r}; expected {value!r}")
    if checkpoint is not None and Path(metadata["checkpoint"]).resolve() != Path(checkpoint).resolve():
        raise ValueError("Launched server reports a different checkpoint")


class RemotePolicy:
    def __init__(self, host, port, timeout_seconds, execute_steps, checkpoint=None):
        self.client = make_client(host, port, timeout_seconds)
        self.execute_steps = execute_steps
        self.episode_seed = None
        self.request_index = 0
        try:
            if not self.client.ping():
                raise ConnectionError(f"No GR00T server at {host}:{port}")
            self.metadata = self.client.call_endpoint("get_deployment_config", requires_input=False)
            validate_metadata(self.metadata, checkpoint)
            if not 1 <= execute_steps <= self.metadata["action_horizon"]:
                raise ValueError("Execution prefix exceeds the GR00T action horizon")
        except BaseException:
            self.close()
            raise

    def reset(self):
        self.request_index = 0
        self.client.reset()

    def infer(self, observation):
        # The released GR00T checkpoint declares exactly one video input.
        if "depth" in observation:
            observation = dict(observation, video={"head_camera_left": observation["video"]["head_camera_left"]})
            observation.pop("depth")
        if self.episode_seed is None:
            action, _ = self.client.get_action(observation)
        else:
            action, _ = self.client.get_action(observation, {"request_seed": self.episode_seed + self.request_index})
        self.request_index += 1
        chunk = Chunk.from_action(action, self.execute_steps)
        if len(chunk.tokens) != 40 or not np.isin(chunk.hand_scores, (0., 1.)).all():
            raise ValueError("GR00T SONIC requires 40 actions and binary hands after denormalization")
        return action

    def close(self):
        self.client.close()
