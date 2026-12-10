"""Full-task success rates and mean per-trial atomic progress scores."""
import csv
import io
import math
from datetime import datetime
from pathlib import Path

from eval.sync_eval_mujoco.metrics import build_summary as binary_summary
from eval.sync_eval_mujoco.metrics import format_summary as binary_format
from eval.sync_eval_mujoco.recording import write_json


def build_summary(episodes, planned, *, smoke_test=False):
    result = binary_summary(episodes, planned, smoke_test=smoke_test)
    valid = [r for r in episodes if r["valid_trial"]] if not smoke_test else []
    scores = []
    for r in valid:
        criteria = r.get("criteria", {})
        score = float(r.get("score", criteria.get("normalized_score", criteria.get("score", r["status"] == "success"))))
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


def batch_directory(checkpoint, smoke_test):
    label = "smoke" if smoke_test else "evaluation"
    if checkpoint:
        label = Path(checkpoint).stem
    return f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"


def write_report(output, rows, total, *, model, args, finished):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    writer.writerow(dict(total, task="TOTAL"))
    lines = ["| 任务 | 时限(s) | 完成/计划 | 成功 | 有效场次 | 完整成功率 | 原子进度平均得分 | 部分完成 | 初始满足 | 运行错误 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def percentage(value):
        return "—" if value is None else f"{value:.2%}"
    for row in rows + [dict(total, task="TOTAL", timeout_seconds="—")]:
        lines.append(f"| {row['task']} | {row['timeout_seconds']} | {row['completed']}/{row['planned']} | "
                     f"{row['successes']} | {row['valid_trials']} | {percentage(row['success_rate'])} | "
                     f"{percentage(row['mean_score'])} | {row['partial_trials']} | {row['initial_goals_satisfied']} | {row['infrastructure_errors']} |")
    table = "\n".join(lines) + "\n"
    pose = {"dataset": "六类任务平均站姿（SONIC 物理校准）", "xml": "场景 XML", "standing": "SONIC 默认关节角"}[args.initial_pose]
    status = "已结束" if finished else "进行中"
    document = (f"# {model} 评测报告\n\n权重：`{args.checkpoint or '未指定'}`\n\n测试集：`{args.eval_root}`\n\n"
                f"{len(rows)} 个任务，{total['planned']} 个计划场次，{args.inference_hz:g} Hz 推理。状态为{status}。\n\n"
                f"初始姿态为{pose}，首次策略观测前预热 {args.settle_seconds:g} 秒。\n\n"
                "长程任务按指令顺序，每实际完成一个子任务获得等额分数。单场得分为已完成子任务数除以总数，"
                "已获得的分数保留。全部子任务完成计为一次完整成功。其他任务沿用原子进度和完整成功判据。"
                "表中平均分按有效场次计算。“初始满足”记录首次策略查询前已满足完整判据的场次。\n\n")
    if args.smoke_test:
        document += "本次使用站立测试策略，所有场次均排除在模型评测指标之外。\n\n"
    document += table
    for name, content in (("summary.csv", stream.getvalue()), ("metrics.txt", table), ("report.md", document)):
        temporary = output / (name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(output / name)


def save_task_report(output, summary, args, model):
    write_json(output / "summary.json", summary)
    counts = {key: value for key, value in summary.items() if key != "episodes"}
    row = dict(task=args.task_name, timeout_seconds=args.timeout, prompt=args.language, **counts)
    write_report(output, [row], counts, model=model, args=args, finished=summary["batch_complete"])
