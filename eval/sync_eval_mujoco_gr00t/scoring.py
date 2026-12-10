"""Aggregate ordered atomic progress separately from binary success."""
import math

from eval.sync_eval_mujoco.progress import checker_for as atomic_checker, observed_checker

SCORE_FIELDS = ("scored_trials", "mean_score", "max_score", "mean_completion",
                "step_1_rate", "step_2_rate", "step_3_rate")


def checker_for(task):
    """Expose the shared normalized criteria in GR00T's saved integer-step format."""
    class Counted(observed_checker(atomic_checker("sonic_1_1", task))):
        def evaluate(self, data, elapsed):
            result = super().evaluate(data, elapsed)
            completed, total = result["completed_atomic_steps"], result["total_atomic_steps"]
            if "step_results" not in result:
                # The original SONIC 0 criteria keep times in the stage history.
                times = [s["elapsed"] for s in result.get("stage_history", [])] + [result.get("completion_elapsed")]
                result["step_results"] = [
                    dict(atom, step=i+1, elapsed=atom["elapsed"] if "elapsed" in atom
                         else times[i] if atom["completed"] else None)
                    for i, atom in enumerate(result["atomic_steps"])]
            result.update(normalized_score=result["score"], score=completed, max_score=total,
                          completed_steps=completed, total_steps=total)
            return result
    return Counted


def validate_progress(criteria):
    score = criteria["score"]
    maximum = criteria.get("max_score")
    if type(maximum) is not int or maximum < 1 or type(score) is not int or not 0 <= score <= maximum:
        raise ValueError("Atomic score must be an integer from 0 to max_score")
    if criteria.get("completed_steps") != score or criteria.get("total_steps") != maximum:
        raise ValueError("Step count and score disagree")
    if not math.isclose(criteria.get("normalized_score", -1.), score / maximum, abs_tol=1e-12):
        raise ValueError("Normalized score disagrees with completed steps")
    steps = criteria.get("step_results", [])
    if len(steps) != maximum or [s.get("step") for s in steps] != list(range(1, maximum + 1)):
        raise ValueError("Expected all ordered step records")
    if [s.get("completed") for s in steps] != [i < score for i in range(maximum)]:
        raise ValueError("Steps must be credited in order")
    times = [s.get("elapsed") for s in steps if s.get("completed")]
    if any(t is None or not math.isfinite(t) or t < 0 for t in times) or times != sorted(times):
        raise ValueError("Invalid milestone completion times")
    return score


def progress_summary(records):
    scores = []
    maxima = []
    for record in records:
        if not record.get("valid_trial") or record.get("status") not in {"success", "fail"}:
            continue
        criteria = record.get("criteria", {})
        if "score" in criteria:
            scores.append(validate_progress(criteria))
            maxima.append(criteria["max_score"])
    if not scores:
        return dict(scored_trials=0, **{key: None for key in SCORE_FIELDS if key != "scored_trials"})
    average = sum(scores) / len(scores)
    maximum = maxima[0] if len(set(maxima)) == 1 else None
    rates = {}
    for step in (1, 2, 3):
        eligible = [score for score, count in zip(scores, maxima) if count >= step]
        rates[f"step_{step}_rate"] = sum(score >= step for score in eligible) / len(eligible) if eligible else None
    return dict(scored_trials=len(scores), mean_score=average, max_score=maximum,
                mean_completion=(average / maximum if maximum else
                                 sum(score / count for score, count in zip(scores, maxima)) / len(scores)),
                **rates)
