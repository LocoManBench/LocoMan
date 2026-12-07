"""Blocking WebSocket policy; observation building matches the SONIC training order."""
import websockets.sync.client
from pathlib import Path

from .protocol import validate_action, validate_metadata, wire_observation
from .vendor import msgpack_numpy
from eval.sync_eval_mujoco.policy import ObservationBuilder, StandingPolicy


class RemotePolicy:
    def __init__(self, host, port, timeout_seconds, execute_steps, checkpoint=None):
        self.timeout = timeout_seconds
        self.client = websockets.sync.client.connect(
            f"ws://{host}:{port}", compression=None, max_size=None,
            open_timeout=timeout_seconds, proxy=None,
        )
        self.packer = msgpack_numpy.Packer()
        try:
            self.metadata = msgpack_numpy.unpackb(self.client.recv(timeout=self.timeout))
            self.horizon = validate_metadata(self.metadata)
            if execute_steps > self.horizon:
                raise ValueError(f"--execute-seconds exceeds the {self.horizon / 50:g}s model horizon")
            if self.horizon != 40 or not self.metadata.get("request_seed_supported"):
                raise ValueError("Expected H=40 and independent per-request RNG support")
            if checkpoint is not None and Path(self.metadata["checkpoint"]).resolve() != Path(checkpoint).resolve():
                raise ValueError("Server checkpoint differs from the selected checkpoint")
        except BaseException:
            self.client.close()
            raise
        self.set_episode_seed(43)

    def set_episode_seed(self, seed):
        self.episode_seed, self.query = int(seed), 0

    def reset(self):
        self.query = 0

    def infer(self, observation):
        request = wire_observation(observation)
        request["_request_seed"] = (self.episode_seed * 1000003 + self.query) % (2**63 - 1)
        self.client.send(self.packer.pack(request))
        response = self.client.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise RuntimeError(f"WBWAM server error: {response}")
        result = validate_action(msgpack_numpy.unpackb(response), self.horizon)
        self.query += 1
        return result

    def close(self):
        self.client.close()
