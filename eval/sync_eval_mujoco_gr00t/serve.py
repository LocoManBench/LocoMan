"""Serve the saved GR00T N1.7 SONIC checkpoint entirely from local assets."""
import argparse
import logging
from pathlib import Path
import time

from eval.sync_eval_mujoco.paths import checkpoint_path
from .checkpoint import prepare, validate
from .paths import CHECKPOINT, COSMOS, SOURCE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=checkpoint_path, default=CHECKPOINT, required=CHECKPOINT is None)
    parser.add_argument("--cosmos", type=Path, default=COSMOS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5552)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.warmup < 0 or not 0 < args.port < 65536:
        parser.error("Seed/warmup must be nonnegative and port must be in 1..65535")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    started = time.monotonic()
    runtime = prepare(args.checkpoint, args.cosmos)
    logging.info("Offline checkpoint prepared: %s; importing GR00T dependencies", runtime)
    import numpy as np
    import torch
    from .vendor.g1_io import G1SonicPolicy
    import gr00t
    from gr00t.policy.server_client import PolicyServer
    if not Path(gr00t.__file__).resolve().is_relative_to(SOURCE):
        raise RuntimeError(f"Expected training source {SOURCE}; got {gr00t.__file__}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("GR00T evaluation requires a CUDA device")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The selected device must support BF16")
    torch.manual_seed(args.seed)
    logging.info("Dependencies ready after %.1fs; loading checkpoint %s", time.monotonic() - started, args.checkpoint)
    loading = time.monotonic()
    policy = G1SonicPolicy(str(runtime), device=args.device, strict=True)
    logging.info("Checkpoint loaded in %.1fs", time.monotonic() - loading)
    sample = {"video": {"head_camera_left": np.zeros((1, 1, 376, 672, 3), np.uint8)},
              "state": {name: np.zeros((1, 1, width), np.float32) for name, width in
                        dict(left_leg=6, right_leg=6, waist=3, left_arm=7, right_arm=7,
                             left_hand=7, right_hand=7, projected_gravity=3).items()},
              "language": {"annotation.human.task_description": [["Stand still."]]}}
    sample["state"]["projected_gravity"][0, 0, 2] = -1
    for index in range(args.warmup):
        warmup = time.monotonic()
        policy.get_action(sample)
        logging.info("Warmup %d: %.3fs", index + 1, time.monotonic() - warmup)
    metadata = {**validate(args.checkpoint), "checkpoint": str(args.checkpoint.resolve()),
                "cosmos": str(args.cosmos.resolve()), "source": str(SOURCE),
                "rtc_enabled": False, "seed": args.seed, "server_warmup": args.warmup}

    def predict(observation, options=None):
        before = time.monotonic()
        # Each concurrent simulation has a separate, replayable random stream.
        # The model has no history/RTC, and requests execute serially per GPU.
        if options is not None and "request_seed" in options:
            torch.manual_seed(int(options["request_seed"]))
        result = policy.get_action(observation, options)
        logging.info("Inference %.3fs", time.monotonic() - before)
        return result

    with PolicyServer(policy, host=args.host, port=args.port) as server:
        server.register_endpoint("get_action", predict)
        server.register_endpoint("get_deployment_config", lambda: metadata, requires_input=False)
        logging.info("GR00T_SYNC_READY tcp://%s:%d; total startup %.1fs; RTC disabled",
                     args.host, args.port, time.monotonic() - started)
        server.run()


if __name__ == "__main__":
    main()
