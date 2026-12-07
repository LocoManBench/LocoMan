"""SwanLab lifecycle around Transformers' standard metric callback.

Matches the pi05 launcher's credential source and fresh-run behavior. Only the
global rank zero creates a run; model/data/optimizer behavior stays with GR00T.
"""

import json
import logging
import os
from pathlib import Path

from transformers.integrations import SwanLabCallback


class DlcSwanLabCallback(SwanLabCallback):
    def setup(self, args, state, model, **kwargs):
        if state.is_world_process_zero and not self._initialized:
            mode = os.environ.get("SWANLAB_MODE", "cloud")
            if mode not in {"cloud", "offline", "disabled"}:
                raise ValueError(f"Unsupported SwanLab mode: {mode}")
            # Training resumes independently; match pi05 by creating a new run.
            os.environ.pop("SWANLAB_RUN_ID", None)
            os.environ.pop("SWANLAB_RESUME", None)
            if not os.environ.get("SWANLAB_WORKSPACE"):
                os.environ.pop("SWANLAB_WORKSPACE", None)
            project = os.environ.get("SWANLAB_PROJECT_NAME", "gr00t-n17-g1-sonic-frozen")
            output = Path(args.output_dir)
            run = self._swanlab.init(
                project=project,
                workspace=os.environ.get("SWANLAB_WORKSPACE") or None,
                name=os.environ.get("SWANLAB_RUN_NAME") or output.name,
                mode="online" if mode == "cloud" else mode,
                log_dir=str(output / "swanlog"),
                public=False,
                resume="never",
                parallel="none",
                settings=self._swanlab.Settings(interactive=False),
                config={
                    "world_size": args.world_size,
                    "effective_batch_size": (
                        args.per_device_train_batch_size
                        * args.world_size
                        * args.gradient_accumulation_steps
                    ),
                },
            )
            url = run.url if run.mode == "online" else None
            if mode == "cloud" and not url:
                raise RuntimeError("SwanLab cloud run was not created")
            output.mkdir(parents=True, exist_ok=True)
            manifest = {"id": run.id, "url": url, "project": project, "mode": mode}
            (output / "swanlab_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
            logging.info("SwanLab: %s", url or mode)
        # Standard HF callback handles metric names, global step and rank filtering.
        super().setup(args, state, model, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        super().on_train_end(args, state, control, **kwargs)
        if state.is_world_process_zero and self._initialized:
            self._swanlab.finish()
