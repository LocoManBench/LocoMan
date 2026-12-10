"""Read WBWAM scene results for the live batch report."""
import json

from eval.sync_eval_mujoco.recording import write_json
from eval.sync_eval_mujoco.report import build_summary, format_summary, save_summary, write_report

__all__ = ["build_summary", "format_summary", "save_summary", "parallel_report"]


def parallel_report(output, tasks, *, finished=False, worker_errors=None):
    rows, all_episodes = [], []
    keys = ("planned", "completed", "valid_trials", "successes", "failures",
            "infrastructure_errors", "success_rate", "success_rate_planned", "batch_complete",
            "score_sum", "mean_score", "mean_score_planned", "partial_trials", "initial_goals_satisfied")
    for args, scenes in tasks:
        directory = output / args.task_name
        episodes = []
        for scene in scenes:
            path = directory / scene.parent.name / "result.json"
            if path.is_file():
                episodes.append(json.loads(path.read_text()))
        summary = build_summary(episodes, len(scenes), smoke_test=args.smoke_test)
        all_episodes.extend(episodes)
        row = {key: summary[key] for key in keys}
        row.update(task=args.task_name, timeout_seconds=args.timeout, prompt=args.language)
        if (directory / "error.json").exists():
            row["infrastructure_errors"] += 1
        rows.append(row)
    total = build_summary(all_episodes, sum(len(s) for _, s in tasks), smoke_test=tasks[0][0].smoke_test)
    total.pop("episodes")
    total["infrastructure_errors"] = sum(r["infrastructure_errors"] for r in rows) + len(worker_errors or {})
    write_json(output / "summary.json", dict(tasks=rows, total=total, finished=finished,
               worker_errors=worker_errors or {}, batch_complete=total["batch_complete"],
               success_rate_denominator="valid model trials", score_definition=total["score_definition"]))
    args = tasks[0][0]
    write_report(output, rows, total, model=f"WBWAM + {args.variant}", args=args, finished=finished)
    return total
