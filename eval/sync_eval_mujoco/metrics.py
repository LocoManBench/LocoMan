"""Batch success rate and mean SONIC control steps over successful trials only."""
import argparse
import json
from pathlib import Path


def build_summary(episodes, planned, *, smoke_test=False):
    valid = [r for r in episodes if r["valid_trial"]] if not smoke_test else []
    successful = [r for r in valid if r["status"] == "success"]
    return dict(
        completed=len(episodes), planned=planned, batch_complete=len(episodes) == planned,
        smoke_test=smoke_test, valid_trials=len(valid), successes=len(successful),
        failures=sum(r["status"] == "fail" for r in valid),
        infrastructure_errors=sum(r["status"] == "error" for r in episodes),
        success_rate=len(successful)/len(valid) if valid else None,
        mean_success_steps=(sum(r["control_steps"] for r in successful)/len(successful)
                            if successful else None),
        step_unit="SONIC control step (warmup excluded)",
        episodes=episodes,
    )


def format_summary(summary):
    label = "BATCH COMPLETE" if summary["batch_complete"] else "BATCH PROGRESS"
    rate = summary["success_rate"]
    mean = summary["mean_success_steps"]
    rate_text = "N/A (no valid trials)" if rate is None else f"{rate:.2%}"
    mean_text = "N/A (no successful trials)" if mean is None else f"{mean:.2f}"
    return (f"{label}: {summary['completed']}/{summary['planned']} scenes\n"
            f"  Success rate: {rate_text} ({summary['successes']}/{summary['valid_trials']} valid trials)\n"
            f"  Mean steps (success only): {mean_text}\n"
            f"  Step unit: {summary['step_unit']}\n"
            f"  Infrastructure errors: {summary['infrastructure_errors']}"
            + ("\n  SMOKE TEST: excluded from VLA evaluation metrics" if summary["smoke_test"] else ""))


def save_summary(output, summary):
    from .recording import write_json

    write_json(output / "summary.json", summary)
    # A short human-readable companion to the complete machine-readable report.
    temporary = output / "metrics.txt.tmp"
    temporary.write_text(format_summary(summary) + "\n")
    temporary.replace(output / "metrics.txt")


def refresh_summary(output):
    """Backfill an existing run without inference, simulation or video rendering."""
    output = Path(output)
    existing = json.loads((output / "summary.json").read_text())
    existing.update(build_summary(existing["episodes"], existing["planned"],
                                  smoke_test=existing.get("smoke_test", False)))
    save_summary(output, existing)
    return existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directories", type=Path, nargs="+",
                        help="Existing run directories containing summary.json")
    args = parser.parse_args()
    for output in args.run_directories:
        print(f"{output}\n{format_summary(refresh_summary(output))}", flush=True)


if __name__ == "__main__":
    main()
