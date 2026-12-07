"""Launch and clean up only the model server owned by this evaluation."""
import os
import socket
import subprocess
import time

from .paths import ROOT, SOURCE
from eval.sync_eval_mujoco.server import ManagedServer as BaseServer


class ManagedServer(BaseServer):
    def start(self, gpu=None):
        args = self.args
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((args.server_host, args.server_port))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (SOURCE, ROOT))),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                   PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        command = [str(args.server_python), "-m", "eval.sync_eval_mujoco_gr00t.serve",
                   "--checkpoint", str(args.checkpoint), "--cosmos", str(args.cosmos),
                   "--host", args.server_host, "--port", str(args.server_port),
                   "--device", args.device, "--seed", str(args.seed),
                   "--warmup", str(args.server_warmup)]
        self.process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        deadline = started + args.startup_timeout
        next_report = started
        while time.monotonic() < deadline:
            with open(self.log.name, "rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                tail = stream.read().decode(errors="replace")
            if self.process.poll() is not None:
                raise RuntimeError(f"GR00T exited ({self.process.returncode}); {self.log.name}\n{tail[-4000:]}")
            if "GR00T_SYNC_READY" in tail:
                print(f"GR00T ready after {time.monotonic() - started:.1f}s", flush=True)
                return
            now = time.monotonic()
            if now >= next_report:
                last = tail.strip().splitlines()[-1] if tail.strip() else "Starting Python"
                print(f"Loading GR00T [{now - started:.0f}s]: {last[-300:]}\n  Log: {self.log.name}", flush=True)
                next_report = now + 15
            time.sleep(.25)
        raise TimeoutError(f"GR00T startup exceeded {args.startup_timeout}s; see {self.log.name}")
