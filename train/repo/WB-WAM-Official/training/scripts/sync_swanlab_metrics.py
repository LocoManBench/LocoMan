"""Upload existing SONIC metrics, optionally following an already running job."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time

from omegaconf import OmegaConf
from wbwam.swanlab_tracking import tracking_run


def sync_metrics(stream, run, *, follow=False, max_steps=None, idle_timeout=3600):
    """Wait for complete JSONL records and preserve the original optimizer steps."""
    count = 0
    last_step = -1
    last_update = time.monotonic()
    while True:
        offset = stream.tell()
        line = stream.readline()
        if line.endswith("\n"):
            if not line.strip():
                continue
            record = json.loads(line)
            step = record.pop("step")
            if not isinstance(step, int) or step < 0 or step < last_step:
                raise ValueError(f"Invalid or decreasing metric step: {step}")
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in record.values()):
                raise ValueError(f"Nonfinite or nonscalar metrics at step {step}")
            run.log(record, step=step)
            count += 1
            last_step = step
            last_update = time.monotonic()
            print(f"SwanLab sync: uploaded step={step}", flush=True)
            continue
        # A writer may still be appending this record; never consume a partial line.
        stream.seek(offset)
        if not follow or (max_steps is not None and last_step >= max_steps):
            return count, last_step
        if time.monotonic() - last_update >= idle_timeout:
            print(f"SwanLab sync: no new metrics for {idle_timeout:g}s; stopping", flush=True)
            return count, last_step
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--world-size", type=int, required=True, help="Total GPUs in the training job")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--idle-timeout", type=float, default=3600, help="Stop after this many idle seconds")
    args = parser.parse_args()
    if args.world_size < 1 or args.idle_timeout <= 0 or not math.isfinite(args.idle_timeout):
        parser.error("--world-size and --idle-timeout must be positive")
    output = args.output_dir.resolve()
    cfg = OmegaConf.load(output / "config.yaml")
    if Path(cfg.output_dir).resolve() != output:
        parser.error("Use the training run's original shared mount path")
    os.environ.setdefault("SWANLAB_MODE", "cloud")
    if os.environ["SWANLAB_MODE"] not in {"cloud", "offline"}:
        parser.error("Metrics sync requires SWANLAB_MODE=cloud or offline")
    os.environ.setdefault("SWANLAB_RUN_NAME", f"{output.name}-metrics-sync")

    def stop(signum, frame):
        # Let the SDK context manager flush pending uploads before exiting.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    with (output / "metrics.jsonl").open() as stream, (output / "swanlab_sync.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another metrics sync process is already running for this output directory\n")
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        with tracking_run(
            cfg, is_main_process=True, world_size=args.world_size,
            metadata_filename="swanlab_sync_run.json",
        ) as run:
            count, last_step = sync_metrics(
                stream, run, follow=args.follow, max_steps=int(cfg.max_steps), idle_timeout=args.idle_timeout,
            )
            print(f"SwanLab sync: finished {count} records, last_step={last_step}", flush=True)


if __name__ == "__main__":
    main()
