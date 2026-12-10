"""Independently audit saved batch results and export a readable task table."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from eval.sync_eval_mujoco.task_ids import task_index, task_source

from .scoring import SCORE_FIELDS, progress_summary, validate_progress


def _score_matches(published, computed):
    # Parallel results and the audit can sum the same fractions in different orders.
    if isinstance(published, float) and isinstance(computed, float):
        return math.isclose(published, computed, rel_tol=1e-12)
    return published == computed


def _summary_mismatches(saved, computed):
    for field in SCORE_FIELDS:
        # New reports publish the normalized mean as mean_score and retain
        # GR00T's historical mean number of steps under mean_step_count.
        expected = computed[field]
        if field == "mean_score" and "mean_step_count" in saved:
            if not _score_matches(saved["mean_step_count"], expected):
                yield "mean_step_count"
            expected = computed["mean_completion"]
        if field in saved and not _score_matches(saved[field], expected):
            yield field


def audit(output, allow_incomplete=False):
    output = Path(output).resolve()
    signature = json.loads((output / "signature.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    # The live summary updates every 15 s, independently of per-scene files.
    # Compare counts only after completion, when both are stable snapshots.
    check_published = summary["finished"] or not allow_incomplete
    errors, records, rows = [], [], []
    chunk_count = 0
    latency_sum = 0.
    frequency = signature["inference_hz"]
    exec_steps = round(50 / frequency)
    for task in signature["tasks"]:
        task_records = []
        for scene in task["scenes"]:
            scene_id = Path(scene).parent.name
            key = f"{task['task']}/{scene_id}"
            result_file = output / key / "result.json"
            if not result_file.exists():
                if not allow_incomplete:
                    errors.append(f"Missing result: {key}")
                continue
            r = json.loads(result_file.read_text())
            records.append(r)
            task_records.append(r)
            expected_seed = signature["seed"] + (task_index(task["task"])*100 + int(scene_id[6:]))*100000
            expected = dict(task=task["task"], scene_id=scene_id, checkpoint=signature["checkpoint"],
                            language=task["profile"]["prompt"], episode_seed=expected_seed,
                            inference_hz=frequency, exec_steps=exec_steps, control_dt=.02,
                            timeout_seconds=task["timeout_seconds"], smoke_test=False,
                            rtc_enabled=False, inference_advances_physics=False)
            for k, v in expected.items():
                if r.get(k) != v:
                    errors.append(f"{key}: {k}={r.get(k)!r}, expected {v!r}")
            if r["status"] not in {"success", "fail"} or not r.get("valid_trial"):
                errors.append(f"Invalid trial: {key}: {r['status']}")
                continue
            if r["criteria"]["success"] != (r["status"] == "success"):
                errors.append(f"Scoring/status mismatch: {key}")
            if "score" in r["criteria"]:
                score = validate_progress(r["criteria"])
                if (score == r["criteria"]["max_score"]) != (r["status"] == "success"):
                    errors.append(f"Milestone/full-success mismatch: {key}")
                if any(step["completed"] and step["elapsed"] > r["sim_seconds"] + 1e-7
                       for step in r["criteria"]["step_results"]):
                    errors.append(f"Milestone timestamp after trial end: {key}")
                if signature.get("long_horizon_scoring") and r.get("score") != r["criteria"]["normalized_score"]:
                    errors.append(f"Normalized episode score mismatch: {key}")
            elif signature.get("long_horizon_scoring"):
                errors.append(f"Missing atomic score: {key}")
            elif task_source(task["task"]) == ("sonic_1_1", 38) and any(Path(f).name == "scoring.py" for f in signature["source_sha256"]):
                errors.append(f"Missing milestone score: {key}")
            if not math.isclose(r["sim_seconds"], r["control_steps"]*.02, abs_tol=1e-7):
                errors.append(f"Control clock mismatch: {key}")
            if r["sim_seconds"] > task["timeout_seconds"] + 1e-7:
                errors.append(f"Exceeded configured simulation timeout: {key}")
            attempt = output / r["attempt_directory"]
            for name in ["model.mjb", "trajectory.npz", "terminal_state.npz"]:
                if not (attempt/name).is_file() or (attempt/name).stat().st_size == 0:
                    errors.append(f"Missing artifact: {key}/{name}")
            chunks = [json.loads(line) for line in (attempt/"chunks.jsonl").read_text().splitlines()]
            if chunks and not math.isclose(chunks[0]["capture_sim_time"], signature["settle_seconds"], abs_tol=1e-7):
                errors.append(f"First observation differs from configured warmup: {key}")
            if len(chunks) != r["chunks"]:
                errors.append(f"Chunk count mismatch: {key}")
            next_step = 0
            for i, c in enumerate(chunks):
                if c["start_step"] != next_step or c["requested_steps"] != exec_steps or c["returned_horizon"] != 40:
                    errors.append(f"Invalid inference/control boundary: {key}, chunk {i}")
                if not math.isclose(c["capture_eval_time"], next_step*.02, abs_tol=1e-7):
                    errors.append(f"Inference clock mismatch: {key}, chunk {i}")
                executed = c["executed_steps"]
                if not 1 <= executed <= exec_steps or (i < len(chunks)-1 and executed != exec_steps):
                    errors.append(f"Invalid executed prefix: {key}, chunk {i}")
                next_step += executed
                if c["end_step"] != next_step:
                    errors.append(f"End step mismatch: {key}, chunk {i}")
                chunk_count += 1
                latency_sum += c["inference_seconds"]
            if next_step != r["control_steps"]:
                errors.append(f"Missing executed controls: {key}")
        counts = Counter(r["status"] for r in task_records)
        n = len(task["scenes"])
        row = dict(task=task["task"], planned=n, completed=len(task_records), successes=counts["success"],
                   failures=counts["fail"], infrastructure_errors=counts["error"],
                   valid_trials=sum(bool(r.get("valid_trial")) for r in task_records))
        saved = next(r for r in summary["tasks"] if r["task"] == task["task"])
        for k, v in row.items():
            if check_published and saved[k] != v:
                errors.append(f"Published summary mismatch: {task['task']}, {k}")
        row.update(prompt=task["profile"]["prompt"], p90=task["profile"]["p90_seconds"],
                   timeout=task["timeout_seconds"], rate=counts["success"]/n)
        row.update(progress_summary(task_records))
        if check_published:
            for field in _summary_mismatches(saved, row):
                errors.append(f"Published milestone summary mismatch: {task['task']}, {field}")
        rows.append(row)
    totals = {k:sum(r[k] for r in rows) for k in ["planned", "completed", "successes", "failures", "infrastructure_errors", "valid_trials"]}
    for k,v in totals.items():
        if check_published and summary["total"][k] != v:
            errors.append(f"Published total mismatch: {k}")
    totals.update(progress_summary(records))
    if check_published:
        for field in _summary_mismatches(summary["total"], totals):
            errors.append(f"Published milestone total mismatch: {field}")
    seeds = [r["episode_seed"] for r in records]
    if len(seeds) != len(set(seeds)):
        errors.append("Duplicate episode random seed")
    if not allow_incomplete and not (summary["finished"] and summary["batch_complete"]):
        errors.append("Batch has not finished")
    for f,h in signature["source_sha256"].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != h:
            errors.append(f"Evaluation source changed: {f}")
    inputs = json.loads((output/"scene_input_hashes.json").read_text())["files"]
    def check_input(item):
        name, metadata = item
        return name if hashlib.sha256(Path(name).read_bytes()).hexdigest() != metadata["sha256"] else None
    with ThreadPoolExecutor(max_workers=8) as pool:
        errors.extend(f"Scene input changed: {f}" for f in pool.map(check_input, inputs.items()) if f)
    published_units = totals.copy()
    if "mean_step_count" in summary["total"]:
        published_units.update(mean_step_count=totals["mean_score"], mean_score=totals["mean_completion"])
    result = dict(passed=not errors, complete=totals["completed"]==totals["planned"],
                  checked_at=datetime.now().astimezone().isoformat(), errors=errors, totals=published_units,
                  published_summary_checked=check_published,
                  gpus=dict(Counter(r["gpu"] for r in records)), unique_seeds=len(set(seeds)),
                  extra_attempts=sum(max(0,len(r.get("attempts",[]))-1) for r in records),
                  attempt_errors=sum(a["status"]=="error" for r in records for a in r.get("attempts",[])),
                  verified_inputs=len(inputs), verified_sources=len(signature["source_sha256"]),
                  verified_chunks=chunk_count, mean_request_wall_seconds=latency_sum/chunk_count if chunk_count else None,
                  note=f"Request wall time includes shared-server queueing. Policy cadence is {frequency:g} Hz in simulation time.")
    (output/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with (output/"success_rates.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.writer(stream)
        writer.writerow(["任务","任务指令","示范P90秒","超时秒","计划场次","完成场次","成功","失败","运行错误","成功率（成功/计划）",
                         "步骤计分场次","平均步骤分","满分","步骤完成率","步骤1完成率","步骤2完成率","步骤3完成率"])
        def scores(row):
            return [row["scored_trials"], row["mean_score"], row["max_score"],
                    *["" if row[key] is None else f"{row[key]:.1%}" for key in
                      ("mean_completion", "step_1_rate", "step_2_rate", "step_3_rate")]]
        for r in rows:
            writer.writerow([r["task"],r["prompt"],r["p90"],r["timeout"],r["planned"],r["completed"],r["successes"],r["failures"],r["infrastructure_errors"],f"{r['rate']:.1%}", *scores(r)])
        writer.writerow(["TOTAL","","","",totals["planned"],totals["completed"],totals["successes"],totals["failures"],totals["infrastructure_errors"],f"{totals['successes']/totals['planned']:.2%}", *scores(totals)])
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--allow-incomplete",action="store_true")
    args=parser.parse_args()
    result=audit(args.output,args.allow_incomplete)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result["passed"] else 1)
