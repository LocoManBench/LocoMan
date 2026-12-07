"""Full-task success rates and mean per-trial atomic progress scores."""
import csv
import io
import json
import math

from eval.sync_eval_mujoco.metrics import build_summary as binary_summary
from eval.sync_eval_mujoco.metrics import format_summary as binary_format
from eval.sync_eval_mujoco.recording import write_json


def build_summary(episodes, planned, *, smoke_test=False):
    result = binary_summary(episodes, planned, smoke_test=smoke_test)
    valid = [r for r in episodes if r["valid_trial"]] if not smoke_test else []
    scores = []
    for r in valid:
        score = float(r.get("score", r.get("criteria", {}).get("score", r["status"] == "success")))
        if not math.isfinite(score) or not 0. <= score <= 1.:
            raise ValueError(f"Invalid atomic progress score: {score}")
        scores.append(score)
    result.update(score_sum=sum(scores), mean_score=sum(scores) / len(scores) if scores else None,
                  initial_goals_satisfied=sum(bool(r.get("initial_goal_satisfied", False)) for r in valid),
                  mean_score_planned=sum(scores) / planned if planned and not smoke_test else None,
                  partial_trials=sum(0. < score < 1. for score in scores),
                  score_definition="completed ordered atomic steps / total atomic steps; averaged over valid trials",
                  success_rate_planned=result["successes"] / planned if planned and not smoke_test else None)
    return result


def format_summary(summary):
    score = summary["mean_score"]
    return (binary_format(summary) + "\n  Mean atomic progress: "
            + ("N/A" if score is None else f"{score:.2%}")
            + f"\n  Partial-completion trials: {summary['partial_trials']}")


def save_summary(output, summary):
    write_json(output / "summary.json", summary)
    temporary = output / "metrics.txt.tmp"
    temporary.write_text(format_summary(summary) + "\n")
    temporary.replace(output / "metrics.txt")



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
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    writer.writerow(dict(task="TOTAL", **{key: total[key] for key in keys}))
    lines = ["| 任务 | 时限(s) | 完成/计划 | 成功 | 有效场次 | 完整成功率 | 原子进度平均得分 | 部分完成 | 初始满足 | 运行错误 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def percentage(value):
        return "—" if value is None else f"{value:.2%}"
    for row in rows + [dict(total, task="TOTAL", timeout_seconds="—")]:
        lines.append(f"| {row['task']} | {row['timeout_seconds']} | {row['completed']}/{row['planned']} | "
                     f"{row['successes']} | {row['valid_trials']} | {percentage(row['success_rate'])} | "
                     f"{percentage(row['mean_score'])} | {row['partial_trials']} | {row['initial_goals_satisfied']} | {row['infrastructure_errors']} |")
    table = "\n".join(lines) + "\n"
    args = tasks[0][0]
    document = (f"# WBWAM + {args.variant} 评测报告\n\n权重：`{args.checkpoint or '未指定'}`\n\n测试集：`{args.eval_root}`\n\n"
                f"{len(tasks)} 个任务，{total['planned']} 个计划场次；{args.inference_hz:g} Hz 推理。"
                f"状态：{'已结束' if finished else '进行中'}。\n\n"
                "原子进度得分为已完成的有序原子步骤数除以总步骤数，已完成步骤保留得分；"
                "完整成功率采用对应 Sonic 当前的 prompt 语义判据。运行错误不纳入有效场次分母。"
                "“初始满足”单独记录首次模型查询前已满足现有判据的场次，便于识别初始布局带来的成功。\n\n" + table)
    for name, content in (("summary.csv", stream.getvalue()), ("metrics.txt", table), ("report.md", document)):
        temporary = output / (name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(output / name)
    return total
