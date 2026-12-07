"""Manage only the WBWAM child process started for this evaluation."""
import os
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request

from .paths import ROOT, WBWAM
from .checkpoint import prepare
from eval.sync_eval_mujoco.server import ManagedServer as BaseServer


class ManagedServer(BaseServer):
    def __init__(self, args, output):
        self.args = args
        self.process = None
        self.log = (output / "wbwam.log").open("w")

    def start(self):
        args = self.args
        prompts = getattr(args, "prepared_prompts", None) or [args.language]
        prepare(args.checkpoint, prompts=prompts)
        prompts_file = self.log.name + ".prompts.json"
        with open(prompts_file, "w") as stream:
            json.dump(prompts, stream, ensure_ascii=False)
        env = dict(os.environ,
                   WBWAM_OWNER_PID=str(os.getpid()),
                   PYTHONPATH=os.pathsep.join(map(str, (ROOT, WBWAM))),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TQDM_DISABLE="1",
                   PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   OPENBLAS_NUM_THREADS="1", WANDB_MODE="disabled")
        command = [str(args.server_python), "-m", "eval.sync_eval_mujoco_wbwam.serve",
                   "--checkpoint", str(args.checkpoint), "--prompts-json", prompts_file,
                   "--variant", args.variant, "--eval-root", str(args.eval_root),
                   "--host", args.server_host,
                   "--device", args.device, "--warmup", str(args.server_warmup), "--seed", str(args.seed)]
        if args.num_steps is not None:
            command += ["--num-steps", str(args.num_steps)]
        # Hand the bound socket to this model, so concurrent launches cannot claim it during warmup.
        with socket.create_server((args.server_host, args.server_port)) as listener:
            args.server_port = listener.getsockname()[1]
            fd = listener.fileno()
            command += ["--port", str(args.server_port), "--listen-fd", str(fd)]
            self.process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
                                            pass_fds=(fd,))
        print(f"Loading WBWAM on {args.server_host}:{args.server_port}. See {self.log.name}", flush=True)
        host = "127.0.0.1" if args.server_host == "0.0.0.0" else args.server_host
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                with open(self.log.name, "rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 12000))
                    tail = stream.read().decode(errors="replace")
                raise RuntimeError(f"WBWAM exited ({self.process.returncode}); see {self.log.name}\n{tail}")
            try:
                # The kernel queues this request until the child finishes model warmup.
                remaining = max(.001, deadline - time.monotonic())
                with opener.open(f"http://{host}:{args.server_port}/healthz", timeout=remaining) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(.25)
        raise TimeoutError(f"WBWAM startup exceeded {args.startup_timeout}s; see {self.log.name}")
