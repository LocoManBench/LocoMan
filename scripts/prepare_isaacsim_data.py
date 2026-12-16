"""Prepare the public left-eye LeRobot dataset from a completed render campaign."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.sync_eval_mujoco.paths import ROOT
from eval.sync_eval_mujoco.task_ids import SOURCE_TASKS


def read_episodes(meta):
    with (meta / "episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def prepare(source, data_root, link_videos=False):
    src = source / "lerobot"
    reference = data_root / "sonic_six_mujoco_left/meta"
    output = data_root / "sonic_six_isaacsim_left"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite dataset {output}")
    info = json.loads((src / "meta/info.json").read_text())
    expected = json.loads((reference / "info.json").read_text())
    for field in ("features", "data_path", "video_path", "fps", "chunks_size", "codebase_version"):
        if info[field] != expected[field]:
            raise ValueError(f"LeRobot schema differs from MuJoCo for {field}")
    for name in ("modality.json", "tasks.jsonl"):
        if (src / "meta" / name).read_bytes() != (reference / name).read_bytes():
            raise ValueError(f"Incompatible task or modality indices in {name}")

    # Multiple appearances of one recording share its public MuJoCo source index.
    public = {source_id: task for task, source_id in SOURCE_TASKS.items()}
    recordings = {(row["task_id"], Path(row["source_recording"]).name): row
                  for row in read_episodes(reference)}
    episodes = []
    for i, row in enumerate(read_episodes(src / "meta")):
        task = public[row["source_task"]]
        name = Path(row["source_recording"]).name
        original = recordings[task, name]
        if row["episode_index"] != i or any(row[k] != original[k] for k in (
                "tasks", "length", "camera_downward_pitch_deg")):
            raise ValueError(f"Incorrect recording alignment at episode {i}")
        episodes.append(dict(original, episode_index=i, source_recording=f"data/raw_trajectories/{task}/{name}"))
    if (Counter(e["task_id"] for e in episodes) != {task: 500 for task in SOURCE_TASKS}
            or len(episodes) != info["total_episodes"] or len(episodes) != info["total_videos"]
            or sum(e["length"] for e in episodes) != info["total_frames"]):
        raise ValueError("Incomplete six-category export")

    # Publish a complete dataset only after all payloads have been copied.
    with TemporaryDirectory(dir=data_root, prefix=".isaacsim-left-") as temp:
        dest = Path(temp) / output.name
        dest.mkdir()
        meta = dest / "meta"
        meta.mkdir()
        for name in ("modality.json", "tasks.jsonl", "episodes_stats.jsonl", "stats.json"):
            shutil.copyfile(src / "meta" / name, meta / name)
        settings = info["script_config"]
        info["script_config"] = {k: settings[k] for k in (
            "renderer", "camera_mode", "camera_config", "source_hz", "downsample", "resolution")}
        info["script_config"]["camera_downward_pitch_by_task"] = expected["script_config"]["camera_downward_pitch_by_task"]
        (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        with (meta / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            for ep in episodes:
                print(json.dumps(ep, ensure_ascii=False), file=stream)

        for i in range(len(episodes)):
            for kind in ("data", "video"):
                path = info[f"{kind}_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i,
                                                   video_key="observation.images.head_camera_left")
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                copy = os.link if link_videos and kind == "video" else shutil.copyfile
                copy(src / path, dest / path)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(episodes)} episodes", flush=True)
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Campaign directory containing lerobot/")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--link-videos", action="store_true", help="Hard-link immutable MP4s on the same filesystem")
    args = parser.parse_args()
    prepare(args.source, args.data_root, args.link_videos)
