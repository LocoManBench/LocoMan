"""Replay recorded qpos with the timing and fixed camera of replay_mujoco_csv."""
import argparse
from contextlib import closing
import csv
from itertools import islice
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco

from .dataset import VIDEO_CRF, VIDEO_FPS
from .paths import ROOT
from .task_ids import SOURCE_TASKS, resolve_task


RAW_ROOT = ROOT / "data/raw_trajectories"
EYE = "head_camera_left"
FALLBACK_DT = 0.0025
QPOS_TAG = re.compile(r"\[qpos([0-9]+)\]")
# Numeric prefixes accepted by the C++ CSV reader's std::strtod.
NUMBER = re.compile(r"\s*[+-]?(?:0x(?:[\da-f]+\.?[\da-f]*|\.[\da-f]+)(?:p[+-]?\d+)?|"
                    r"(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|inf|nan)", re.ASCII | re.IGNORECASE)


def scene_for(recording):
    recording = recording.resolve()
    with (recording / "data.csv").open(newline="") as stream:
        hint = Path(next(csv.DictReader(stream), {}).get("scene_path") or "")
    if hint.is_file() and hint.resolve().is_relative_to(recording):
        return hint.resolve()
    if "model_snapshot" in hint.parts:
        local = recording.joinpath(*hint.parts[hint.parts.index("model_snapshot"):]).resolve()
        if local.is_relative_to(recording) and local.is_file():
            return local
    snapshot = recording / "model_snapshot"
    scenes = sorted(p for p in snapshot.rglob("*.xml") if p.is_file())
    if not scenes:
        raise ValueError(f"No scene XML in {snapshot}")
    return next((p for p in scenes if "scene" in p.name), scenes[0])


def task_recording(task, number):
    name = resolve_task(task, SOURCE_TASKS)
    episodes = sorted(csv_path.parent for csv_path in (RAW_ROOT / name).glob("*/data.csv"))
    if not 1 <= number <= len(episodes):
        raise ValueError(f"{name} has {len(episodes)} recordings, requested number {number}")
    return episodes[number - 1]


def first_recording(directory):
    if not directory.is_dir():
        raise ValueError(f"Not a recording directory: {directory}")
    if (directory / "data.csv").is_file():
        return directory
    # The native MP4 exporter takes the first recording in path order.
    subdirs = (Path(base, name) for base, names, _ in os.walk(directory) for name in names)
    first = min((p for p in subdirs if (p / "data.csv").is_file()), key=str, default=None)
    if first is None:
        raise ValueError(f"No recordings with data.csv under {directory}")
    return first


def csv_number(field, invalid):
    match = NUMBER.match(field)
    if match is None:
        return invalid
    token = match[0]
    return float.fromhex(token) if "x" in token.lower() else float(token)


def timestamp(row, column):
    if column is None or column >= len(row):
        return math.nan
    return csv_number(row[column], math.nan)


def samples(reader, header):
    columns = {name: i for i, name in enumerate(header)}
    control = columns.get("control_time_s")
    sim = columns.get("mujoco_time_s")
    for row in reader:
        sim_time = timestamp(row, sim)
        control_time = timestamp(row, control)
        source_time = sim_time if math.isnan(control_time) else control_time
        yield source_time, sim_time, row


def video_samples(rows, output_step):
    """Select the current source row whenever an output video tick comes due."""
    if not math.isfinite(output_step) or output_step <= 0:
        raise ValueError("The interval between output frames must be finite and positive")
    logical_time = next_output = 0.0
    last_source = None
    for source_time, sim_time, row in rows:
        if last_source is None:
            last_source = 0.0 if math.isnan(source_time) else source_time
        else:
            dt = FALLBACK_DT if math.isnan(source_time) else source_time - last_source
            if dt <= 0.0 or dt > 1.0:
                dt = FALLBACK_DT
                source_time = last_source + dt
            last_source = source_time
            logical_time += dt
        while logical_time + 1e-9 >= next_output:
            yield source_time, sim_time, row
            next_output += output_step


def recorded_frames(path, model, data, *, output_step=None):
    """Apply all rows for pose replay, or just the rows emitted by the native video clock."""
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        positions = [(col, int(tag[1])) for col, name in enumerate(header) if (tag := QPOS_TAG.search(name))]
        if not positions:
            raise ValueError(f"No [qposN] columns in {path}")
        positions = [(col, slot) for col, slot in positions if slot < model.nq]
        rows = samples(reader, header)
        if output_step is not None:
            rows = video_samples(rows, output_step)
        for _, sim_time, row in rows:
            if not math.isnan(sim_time):
                data.time = sim_time
            for col, slot in positions:
                if col < len(row) and row[col]:
                    data.qpos[slot] = csv_number(row[col], 0.0)
            mujoco.mj_forward(model, data)
            yield data


def replay(recording, output, max_frames=None, *, fps=VIDEO_FPS, speed=1.0):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must be an MP4 file")
    if max_frames is not None and max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if not (math.isfinite(fps) and fps > 0 and math.isfinite(speed) and speed > 0):
        raise ValueError("Video fps and playback speed must be finite and positive")
    output_step = speed / fps
    scene = scene_for(recording)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    camera = model.camera(EYE).id
    width, height = map(int, model.cam_resolution[camera])
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent) as staging, \
            mujoco.Renderer(model, width=width, height=height, max_geom=20000) as renderer:
        video = Path(staging) / "first_person.mp4"
        command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", f"{fps:.12g}",
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(VIDEO_CRF),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, \
                closing(recorded_frames(recording / "data.csv", model, data, output_step=output_step)) as frames:
            for frame in islice(frames, max_frames):
                renderer.update_scene(frame, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
                count += 1
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed to encode {output}")
        if not count:
            raise ValueError(f"No recorded samples in {recording / 'data.csv'}")
        video.replace(output)
    return count


def main():
    caller = Path(os.environ.get("LOCOMAN_REPLAY_CWD", "."))

    def cli_path(value):
        return caller / Path(value).expanduser()

    parser = argparse.ArgumentParser(prog="replay_raw.sh", usage="%(prog)s DIRECTORY [options]", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", metavar="DIRECTORY", nargs="?", type=cli_path,
                        help="Recording directory, or parent directory to select the first recording in path order")
    source.add_argument("--task", help="Category-qualified task, e.g. Bimanual-Coordination/task1")
    source.add_argument("--recording", type=cli_path, help="Alias for DIRECTORY")
    parser.add_argument("--episode", type=int, help="1-based recording number within the task (default 1)")
    parser.add_argument("--max-frames", type=int, help="Write at most N video frames")
    parser.add_argument("--record-fps", type=float, default=VIDEO_FPS, help="Output video fps (default 50)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default 1)")
    parser.add_argument("--output", type=cli_path, help="Destination MP4")
    args = parser.parse_args()
    if args.task is None and args.episode is not None:
        parser.error("--episode requires --task")
    try:
        if args.task is None:
            recording = first_recording(args.directory or args.recording).resolve()
        else:
            recording = task_recording(args.task, 1 if args.episode is None else args.episode).resolve()
        filename = "first_person.mp4" if args.max_frames is None else f"first_{args.max_frames}_frames.mp4"
        relative = (recording.relative_to(RAW_ROOT) if recording.is_relative_to(RAW_ROOT)
                    else Path(recording.parent.name) / recording.name)
        output = args.output or ROOT / "results/raw_replay" / relative / filename
        print(f"Recording: {recording}", flush=True)
        count = replay(recording, output, args.max_frames, fps=args.record_fps, speed=args.speed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{count} frames at {args.record_fps:g} fps ({args.speed:g}x) -> {output}")


if __name__ == "__main__":
    main()
