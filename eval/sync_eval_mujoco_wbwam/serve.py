"""One resident model per GPU, synchronous chunk requests from simulator clients."""
import os
import signal
import socket

from eval.sync_eval_mujoco.server import set_parent_death_signal

set_parent_death_signal(os.environ.get("WBWAM_OWNER_PID"), signal.SIGTERM)

import argparse
import json
import logging
from pathlib import Path
import sys
import time

from .paths import CHECKPOINT, WBWAM
from eval.sync_eval_mujoco.paths import checkpoint_path, DEFAULT_EVAL_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=checkpoint_path, default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--variant", choices=["sonic_1_1"], default="sonic_1_1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28550)
    parser.add_argument("--listen-fd", type=int, help="Bound TCP socket inherited from the evaluation worker")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args(argv)
    listener = None
    if args.listen_fd is not None:
        listener = socket.socket(fileno=args.listen_fd)
        listener.set_inheritable(False)
    prompts = json.loads(args.prompts_json.read_text())
    if (args.warmup < 0 or args.seed < 0 or args.num_steps < 1 or not isinstance(prompts, list)
            or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts)):
        parser.error("Invalid seed, warmup, denoising steps or evaluation prompts")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    sys.path.insert(0, str(WBWAM))
    import torch
    import numpy as np
    from .inference import WBWAMPolicy
    from eval.sync_eval_mujoco.dataset import profiles
    allowed = {profile["prompt"] for profile in profiles(args.eval_root).values()}
    if not set(prompts) <= allowed:
        raise ValueError(f"Prompt is outside the selected evaluation set: {args.eval_root}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32))
    started = time.monotonic()
    policy = WBWAMPolicy(args.checkpoint, prompts, device=args.device, num_steps=args.num_steps, variant=args.variant)
    logging.info("WBWAM checkpoint loaded in %.1fs", time.monotonic() - started)
    sample = dict(image=np.zeros((376, 672, 3), np.uint8), prompt=prompts[0], _request_seed=args.seed,
                  state=(policy.normalizer.state_low + policy.normalizer.state_high) / 2)
    for i in range(args.warmup):
        started = time.monotonic()
        policy.infer(sample)
        logging.info("Warmup %d: %.3fs", i + 1, time.monotonic() - started)
    policy.metadata.update(seed=args.seed, warmup=args.warmup,
                           cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           cuda_allocated_bytes=torch.cuda.memory_allocated())
    from .vendor.websocket_policy_server import WebsocketPolicyServer
    logging.info("WBWAM ready: ws://%s:%d; horizon=40; denoising=%d steps", args.host, args.port, args.num_steps)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata, sock=listener).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
