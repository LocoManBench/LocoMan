"""Atomic progress for both VLA evaluators."""
from copy import deepcopy
import numpy as np
from eval.sync_eval_mujoco_gr00t.task_goals import (
    LONG_HORIZON, LONG_HORIZON_REVISION, PERSISTENT_SUCCESS, PLACEMENT_REVISION,
    PickupStand, checker_for as sonic11_checker,
)
from eval.sync_eval_mujoco_gr00t.relaxed_goals import RelaxedLift
from eval.sync_eval_mujoco.task_ids import task_source
from eval.sync_eval_mujoco.tasks.sonic_0 import checker_for as sonic0_checker, scoring_revision as sonic0_revision

REVISION = "pi05_current_semantics_atomic_progress_20261113"
PICK_THEN_PLACE = {24, 27, 35, 36, 37, 43, 45, 49, 50, 52, 53, 55, 56, 57, 60, 67,
                   73, 74, *range(83, 93)}


def scoring_revision(task):
    source, number = task_source(task)
    if source == "sonic_1_1" and number in LONG_HORIZON:
        return LONG_HORIZON_REVISION
    if source == "sonic_1_1" and number in PERSISTENT_SUCCESS:
        return PLACEMENT_REVISION
    return sonic0_revision(number) if source == "sonic_0" else REVISION


def observed_checker(base):
    """Record whether the goal already holds before the first policy query."""
    class Observed(base):
        def evaluate(self, data, elapsed):
            result = super().evaluate(data, elapsed)
            if not hasattr(self, "initial_goal_satisfied"):
                self.initial_goal_satisfied = bool(result.get("on_target", result["success"]))
                self.initial_progress_score = float(result["score"])
            result["initial_goal_satisfied"] = self.initial_goal_satisfied
            result["initial_progress_score"] = self.initial_progress_score
            return result
    return Observed


class OutsideCabinet:
    """An extracted object's center has left the cabinet footprint."""
    name = "取出柜中物体"

    def __init__(self, removed):
        self.region, self.object = removed.region, removed.object

    def evaluate(self, data, elapsed):
        points = self.region.local(data, self.object)
        center = (points.min(0) + points.max(0)) / 2
        outside = bool(np.any(center[:2] @ self.region.normals.T > self.region.offsets + .01))
        return outside, dict(outside_cabinet=outside)


def name(predicate):
    if hasattr(predicate, "name"):
        return str(predicate.name)
    if hasattr(predicate, "object") and hasattr(predicate, "ctx"):
        return f"{type(predicate).__name__}:{predicate.ctx.model.body(predicate.object.body).name}"
    return type(predicate).__name__


def checker_for(variant, task):
    if variant != "sonic_1_1":
        raise ValueError(variant)
    source, number = task_source(task)
    if source == "sonic_0":
        return sonic0_checker(number)
    base = sonic11_checker(task)
    if source == "sonic_1_1" and number in LONG_HORIZON:
        class SubtaskProgress(base):
            def evaluate(self, data, elapsed):
                result = super().evaluate(data, elapsed)
                result.update(score=result["normalized_score"], completed_atomic_steps=result["completed_steps"],
                              total_atomic_steps=result["total_steps"], atomic_steps=result["step_results"],
                              scoring_revision=LONG_HORIZON_REVISION)
                return result
        return SubtaskProgress
    revision = scoring_revision(task)
    task = number if source == "sonic_1_1" else task

    class WithProgress(base):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            self.milestones = []
            seen = set()
            for group in getattr(self, "stages", []):
                if group:
                    self.milestones.append(group)
                    seen.update(id(p) for p in group)
            for predicate in getattr(self, "final", []):
                if id(predicate) not in seen:
                    self.milestones.append([predicate])
                    seen.add(id(predicate))
            if getattr(self, "final", None) and isinstance(self.final[0], PickupStand):
                self.milestones = [[self.final[0].lift], [self.final[0]]]
            if task in PICK_THEN_PLACE:
                target = self.final[0]
                body = model.body(target.object.body).name
                self.milestones = [[RelaxedLift(self.ctx, body)], self.final]
            if task == 65:
                # The current semantic checker intentionally omits extraction
                # as a full-success gate. For partial credit, the prompt's first
                # action must precede "close door", which is true at reset.
                from eval.sync_eval_mujoco.tasks._catalog import build_task
                _, original_stages = build_task(65, self.ctx)
                self.milestones = [[OutsideCabinet(original_stages[0][0])],
                                   [self.final[1]], [self.final[0]]]
            self.milestone_times = [None] * max(1, len(self.milestones))

        def evaluate(self, data, elapsed):
            result = super().evaluate(data, elapsed)
            if result["success"]:
                self.milestone_times = [elapsed if t is None else t for t in self.milestone_times]
            else:
                for index, group in enumerate(self.milestones):
                    if self.milestone_times[index] is not None:
                        continue
                    # Only the windowed checker can award the last placement
                    # milestone. A single geometric match is too early.
                    if result.get("require_persistence") and index == len(self.milestones) - 1:
                        break
                    if all(p.evaluate(data, elapsed)[0] for p in group):
                        self.milestone_times[index] = float(elapsed)
                    break
            completed = sum(t is not None for t in self.milestone_times)
            total = len(self.milestone_times)
            if completed == total and not result["success"]:
                completed = max(0, total - 1)
            steps = [dict(name=" + ".join(map(name, self.milestones[i])) if self.milestones else "complete_task",
                          completed=i < completed, elapsed=t if i < completed else None)
                     for i, t in enumerate(self.milestone_times)]
            result.update(score=completed / total, completed_atomic_steps=completed,
                          total_atomic_steps=total, atomic_steps=steps, scoring_revision=revision,
                          progress_definition="persistent ordered milestones; final semantic success remains authoritative")
            return deepcopy(result)

    WithProgress.__name__ = f"Sonic11Task{task}Progress"
    return WithProgress
