"""Paths for the supplied SONIC controller and benchmark."""
from argparse import ArgumentTypeError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_ROOT = ROOT / "data/eval_tasks_six_categories"
POLICY_DIR = ROOT / "sonic/sonic_v1_1"
PARAMETERS = POLICY_DIR.parent / "policy_parameters.hpp"


def checkpoint_path(value):
    if not value.strip():
        raise ArgumentTypeError("checkpoint 路径不能为空")
    return Path(value).expanduser().resolve()


def dataset_file(root, filename):
    """Older flat, versioned releases kept shared metadata in the parent directory."""
    root = Path(root)
    path = root / filename
    if not path.is_file() and root.name in {"sonic_0", "sonic_1_1"}:
        return root.parent / filename
    return path
