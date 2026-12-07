"""Configurable inference artifacts for the GR00T N1.7 adapter."""
import os
from pathlib import Path

from eval.sync_eval_mujoco.paths import ROOT

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "vendor"
CHECKPOINT = os.environ.get("GROOT_CHECKPOINT") or None
COSMOS = Path(os.environ.get("GROOT_COSMOS", ROOT / "models/gr00t/Cosmos-Reason2-2B"))
SERVER_ENV = Path(os.environ.get("GROOT_EVAL_ENV_DIR", PACKAGE.parent / ".venv-gr00t"))
SERVER_PYTHON = Path(os.environ.get("GROOT_SERVER_PYTHON", SERVER_ENV / "bin/python"))
