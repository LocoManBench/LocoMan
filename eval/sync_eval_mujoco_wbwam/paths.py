"""Configurable inference artifacts for the WBWAM adapter."""
import os
from pathlib import Path

from eval.sync_eval_mujoco.paths import ROOT

PACKAGE = Path(__file__).resolve().parent
WBWAM = PACKAGE / "vendor"
CHECKPOINT = os.environ.get("WBWAM_CHECKPOINT") or None
SERVER_ENV = Path(os.environ.get("WBWAM_EVAL_ENV_DIR", PACKAGE.parent / ".venv-wbwam"))
SERVER_PYTHON = Path(os.environ.get("WBWAM_SERVER_PYTHON", SERVER_ENV / "bin/python"))
BASE_MODELS = Path(os.environ.get("WBWAM_BASE_MODELS", ROOT / "models/wbwam/base")).expanduser().resolve()
TEXT_CACHE = Path(os.environ.get("WBWAM_TEXT_CACHE", PACKAGE / "text_embeddings")).expanduser().resolve()
