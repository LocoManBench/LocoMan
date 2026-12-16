"""Blocking, worker-local link from MuJoCo to the isolated Isaac Sim runtime."""
from multiprocessing import Pipe
import os
from pathlib import Path
import subprocess

import numpy as np

from .gs_bindings import asset_root
from .dataset import IMAGE_HEIGHT, IMAGE_WIDTH
from .gpus import visible_gpus
from .paths import ROOT
from .sonic import BODY_JOINTS, HAND_JOINTS


SCENE_TIMEOUT = 1800


def render_gpu(device):
    # Parallel launchers already select a physical GPU. In single-task mode
    # --device is relative to the policy process's CUDA_VISIBLE_DEVICES.
    if "LOCOMAN_RENDER_GPU" in os.environ:
        return int(os.environ["LOCOMAN_RENDER_GPU"])
    visible = visible_gpus()
    index = int(device.split(":")[1]) if device.startswith("cuda:") else 0
    if not 0 <= index < len(visible):
        raise ValueError(f"No Isaac Sim GPU for {device} among visible devices {visible}")
    return visible[index]


class Renderer:
    """One lazy Kit process per simulation worker, with a new USD stage per scene."""

    def __init__(self, device, directory):
        self.device, self.directory = device, Path(directory).resolve()
        self.process = self.channel = None

    def start(self):
        gpu = render_gpu(self.device)
        runtime = Path(os.environ.get("LOCOMAN_ISAAC_RUNTIME", ROOT / ".tools/isaacsim")).expanduser().resolve()
        python = runtime / "venv/bin/python"
        lab = runtime / "IsaacLab/source/isaaclab"
        if not python.is_file() or not (lab / "isaaclab/app/app_launcher.py").is_file():
            raise FileNotFoundError(f"Missing Isaac Sim runtime at {runtime}. Run bash eval/setup_isaacsim.sh")
        env = os.environ.copy()
        for name in ("ISAAC_PATH", "ISAACSIM_PATH", "EXP_PATH", "CARB_APP_PATH", "PYTHONHOME",
                     "CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "PYOPENGL_PLATFORM",
                     "__EGL_VENDOR_LIBRARY_FILENAMES"):
            env.pop(name, None)
        # Kit uses physical Vulkan device IDs. Select the same PCI ordinal on CUDA.
        worker_tmp = runtime / "tmp" / f"gpu_{gpu}"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", TMPDIR=str(worker_tmp), PYTHONNOUSERSITE="1",
                   XDG_CACHE_HOME=str(runtime / "xdg-cache"), VIRTUAL_ENV=str(runtime / "venv"),
                   PATH=str(python.parent) + os.pathsep + env["PATH"], PYTHONPATH=os.pathsep.join(map(str, (ROOT, lab))),
                   OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "PXR_WORK_THREAD_LIMIT"):
            env[key] = "4"
        self.log = self.directory / f"isaacsim_gpu{gpu}_{os.getpid()}.log"
        self.channel, child = Pipe()
        with child, self.log.open("ab") as log:
            cmd = [str(python), "-u", str(Path(__file__).with_name("gs_worker.py")),
                   str(child.fileno()), str(os.getpid()), str(gpu), str(self.log.with_suffix(".kit.log"))]
            print(f"  Starting Isaac Sim + 3DGS on GPU {gpu}, log={self.log}", flush=True)
            self.process = subprocess.Popen(cmd, cwd=ROOT, env=env, pass_fds=(child.fileno(),),
                                            stdout=log, stderr=subprocess.STDOUT)

    def request(self, command, payload=None, *, timeout=120):
        try:
            if self.process is None:
                self.start()
            self.channel.send((command, payload))
            if not self.channel.poll(timeout):
                raise TimeoutError(f"Isaac Sim {command} timed out after {timeout}s, see {self.log}")
            response = self.channel.recv()
            if isinstance(response, dict) and "error" in response:
                raise RuntimeError(f"Isaac Sim {command}: {response['error']}, see {self.log}")
            return response
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            self.close()
            raise RuntimeError(f"Isaac Sim stopped during {command}, see {self.log}") from exc
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None


class GSCamera:
    third_person = False

    def __init__(self, renderer, model, scene, binding, camera):
        self.renderer = renderer
        self.opened = False
        self.left_id = model.camera("head_camera_left").id
        pelvis = model.body("pelvis").id
        root = model.body_jntadr[pelvis]
        joints = BODY_JOINTS + HAND_JOINTS
        ids = [model.joint(name).id for name in joints]
        q, v = model.jnt_qposadr[root], model.jnt_dofadr[root]
        self.qadr = np.r_[q:q+7, model.jnt_qposadr[ids]]
        self.vadr = np.r_[v:v+6, model.jnt_dofadr[ids]]
        self.bodies = np.flatnonzero((model.body_rootid != pelvis) & (model.body_rootid != 0))
        names = [model.body(i).name for i in self.bodies]
        if not names or not all(names):
            raise ValueError("The GS renderer requires named task bodies outside the G1 pelvis")
        self.setup = dict(xml=str(Path(scene).resolve()), binding=binding, camera=camera, asset_root=str(asset_root()),
                          joint_names=joints, body_names=names)

    def pose(self, data):
        # Explicit name-based robot layout and world-frame WXYZ object poses.
        # The renderer never receives writable MuJoCo arrays.
        return (data.qpos[self.qadr].tolist(), data.qvel[self.vadr].tolist(),
                np.column_stack((data.xpos[self.bodies], data.xquat[self.bodies])).tolist())

    def advance(self, data):
        self.renderer.request("advance", self.pose(data))

    def _capture(self, data, command):
        state = self.pose(data)
        if not self.opened:
            info = self.renderer.request("open", (self.setup, state), timeout=SCENE_TIMEOUT)
            self.opened = True
            self.setup["binding"].update(info)
        if command == "observe":
            from eval.isaacsim.depth import scene_to_camera
            view = scene_to_camera(data.cam_xmat[self.left_id], data.cam_xpos[self.left_id], self.setup["binding"])
            state = (*state, view)
        return self.renderer.request(command, state, timeout=180)

    def render(self, data):
        """RGB-only replay keeps video export compatible with MuJoCo."""
        return np.frombuffer(self._capture(data, "render"), np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 3).copy()

    def render_observation(self, data):
        """Synchronized RGB pair and merged GS, floor and RTX optical depth in metres."""
        left, right, depth = self._capture(data, "observe")
        shape = (IMAGE_HEIGHT, IMAGE_WIDTH)
        return {
            "head_camera_left": np.frombuffer(left, np.uint8).reshape(*shape, 3).copy(),
            "head_camera_right": np.frombuffer(right, np.uint8).reshape(*shape, 3).copy(),
            "depth_head_camera_left": np.frombuffer(depth, np.float32).reshape(shape).copy(),
        }

    def close(self):
        if self.opened and self.renderer.process is not None:
            self.renderer.request("release")
        self.opened = False
