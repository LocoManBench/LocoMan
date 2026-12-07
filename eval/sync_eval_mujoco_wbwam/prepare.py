"""Validate exact checkpoint and bind each worker to the selected training prompts."""
import argparse
import json
from eval.sync_eval_mujoco.paths import checkpoint_path
from .checkpoint import prepare
from .paths import CHECKPOINT


def prepare_for_tasks(args, tasks):
    args.prepared_prompts = list(dict.fromkeys(a.language for a, _ in tasks))
    prepare(args.checkpoint, prompts=args.prepared_prompts)


def main(argv=None, *, checkpoint=CHECKPOINT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=checkpoint_path, default=checkpoint, required=checkpoint is None)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.checkpoint), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
