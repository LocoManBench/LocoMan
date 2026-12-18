"""Check completion, checkpoint identity, simulation cadence and score accounting."""
import os
os.environ["MUJOCO_GL"] = "disable"
import argparse
import json
import math
from pathlib import Path

from .deployment import VARIANTS, hashes
from .metrics import build_summary
from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.dataset_timeouts import load_task_timeouts
from eval.sync_eval_mujoco.task_ids import resolve_task


def audit(output):
    output = Path(output)
    config = json.loads((output / "config.json").read_text())
    arguments = config["arguments"]
    def value(key):
        item = arguments[key]
        return item["__path__"] if isinstance(item, dict) and "__path__" in item else item
    variant = value("variant")
    checkpoint = value("checkpoint")
    expected_checkpoint = Path(checkpoint).resolve() if checkpoint else None
    errors, episodes = [], []
    source_cache = {}
    def cached_hashes(paths):
        missing = [str(p) for p in paths if str(p) not in source_cache]
        source_cache.update(hashes(missing))
        return {str(p): source_cache[str(p)] for p in paths}
    cadence = int(value("exec_steps"))
    frequency = float(value("inference_hz"))
    task_details = []
    deadlines = load_task_timeouts(Path(value("eval_root")), variant) if arguments.get("auto_timeout") else None
    def require(condition, message):
        if not condition:
            errors.append(message)
    require(abs(frequency * cadence - 50) < 1e-8, "Frequency and 50 Hz action cadence disagree")
    for task in config["tasks"]:
        directory = output / task["task"]
        if deadlines is not None:
            name = resolve_task(task["task"], deadlines["seconds"])
            require(task["timeout_seconds"] == deadlines["seconds"][name],
                    f"{task['task']}: expected a per-attempt timeout of {deadlines['seconds'][name]}s")
        try:
            metadata = json.loads((directory / "server_metadata.json").read_text())
            saved_config = json.loads((directory / "config.json").read_text())
            require(Path(metadata["checkpoint"]).resolve() == expected_checkpoint,
                    f"{task['task']}: wrong checkpoint")
            require(metadata["sonic_variant"] == variant and metadata["request_seed_supported"],
                    f"{task['task']}: wrong server contract")
            require(not metadata["rtc_enabled"], f"{task['task']}: RTC must be disabled")
            require(metadata.get("policy") == "wbwam_g1_sonic" and metadata.get("action_infer_mode") == "first_frame",
                    f"{task['task']}: wrong WBWAM inference mode")
            require(metadata.get("num_steps") == value("num_steps"), f"{task['task']}: wrong denoising steps")
            require(metadata.get("denoise_mode") == "sync" and metadata.get("inference_mode") == "sync",
                    f"{task['task']}: asynchronous model execution")
            model_sources = metadata.get("model_source_sha256", {})
            require(cached_hashes(model_sources) == model_sources, f"{task['task']}: model implementation changed")
            current = cached_hashes(saved_config["source_sha256"])
            require(current == saved_config["source_sha256"], f"{task['task']}: sources changed during evaluation")
            decoder = json.loads((directory / "sonic.json").read_text())
            require(Path(saved_config["policy_dir"]).resolve() == VARIANTS[variant]["policy_dir"].resolve(),
                    f"{task['task']}: wrong Sonic decoder")
        except Exception as error:
            errors.append(f"{task['task']}: missing/invalid runtime provenance: {error}")
        counts = 0
        for scene in task["scenes"]:
            name = Path(scene).parent.name
            label = f"{task['task']}/{name}"
            try:
                trial = json.loads((directory / name / "result.json").read_text())
                episodes.append(trial)
                counts += 1
                require(trial["valid_trial"] and trial["status"] in ("success", "fail"), f"{label}: invalid trial")
                require(trial["inference_hz"] == frequency and trial["exec_steps"] == cadence, f"{label}: wrong query cadence")
                require(trial["timeout_seconds"] == task["timeout_seconds"], f"{label}: timeout differs from plan")
                require(trial.get("sim_seconds", math.inf) <= trial["timeout_seconds"] + 1e-8, f"{label}: timeout exceeded")
                require(not value("no_video") or not trial["videos"], f"{label}: unexpected video rendering")
                score = trial["score"]
                require(math.isfinite(score) and 0 <= score <= 1, f"{label}: invalid score")
                require((score == 1) == (trial["status"] == "success"), f"{label}: full score / success mismatch")
                events = [json.loads(line) for line in (directory / name / "chunks.jsonl").read_text().splitlines()]
                require(bool(events), f"{label}: no model queries")
                if events:
                    require(math.isclose(events[0]["capture_sim_time"], value("settle_seconds"), abs_tol=1e-7),
                            f"{label}: first observation differs from configured warmup")
                for index, event in enumerate(events):
                    require(event["start_step"] == index * cadence and event["returned_horizon"] == 40
                            and event["requested_steps"] == cadence, f"{label}: invalid action prefix at query {index}")
                    require(1 <= event["executed_steps"] <= cadence, f"{label}: invalid executed steps")
                    if index < len(events)-1:
                        require(event["executed_steps"] == cadence, f"{label}: intermediate chunk truncated")
                require(sum(e["executed_steps"] for e in events) == trial.get("control_steps"), f"{label}: control count mismatch")
                if trial["reason"] == "timeout":
                    require(abs(trial["sim_seconds"]-task["timeout_seconds"]) < 1e-8, f"{label}: ended before timeout")
            except Exception as error:
                errors.append(f"{label}: incomplete or malformed result: {error}")
        task_details.append(dict(task=task["task"], completed=counts, planned=len(task["scenes"])))
    planned = sum(len(t["scenes"]) for t in config["tasks"])
    total = build_summary(episodes, planned)
    total.pop("episodes")
    require(total["batch_complete"], "Evaluation is incomplete")
    report = dict(passed=not errors, variant=variant, errors=errors, tasks=task_details, total=total)
    write_json(output / "audit.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    report = audit(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
