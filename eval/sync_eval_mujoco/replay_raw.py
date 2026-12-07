"""View recorded trajectories in MuJoCo or render a first-person MP4."""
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


def recordings_in(directory):
    if not directory.is_dir():
        raise ValueError(f"Not a recording directory: {directory}")
    if (directory / "data.csv").is_file():
        return [directory]
    subdirs = (Path(base, name) for base, names, _ in os.walk(directory) for name in names)
    recordings = sorted((p for p in subdirs if (p / "data.csv").is_file()), key=str)
    if not recordings:
        raise ValueError(f"No recordings with data.csv under {directory}")
    return recordings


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
    """Attach elapsed replay time to each row, using the native CSV clock."""
    columns = {name: i for i, name in enumerate(header)}
    control = columns.get("control_time_s")
    sim = columns.get("mujoco_time_s")
    elapsed = 0.0
    previous = None
    for row in reader:
        sim_time = timestamp(row, sim)
        control_time = timestamp(row, control)
        source_time = sim_time if math.isnan(control_time) else control_time
        if previous is None:
            previous = source_time if math.isfinite(source_time) else 0.0
        else:
            dt = source_time - previous
            if not 0.0 < dt <= 1.0:
                dt = FALLBACK_DT
                source_time = previous + dt
            previous = source_time
            elapsed += dt
        yield elapsed, sim_time, row


def video_samples(rows, output_step):
    """Select the current source row whenever an output video tick comes due."""
    if not math.isfinite(output_step) or output_step <= 0:
        raise ValueError("The interval between output frames must be finite and positive")
    next_output = 0.0
    for elapsed, sim_time, row in rows:
        while elapsed + 1e-9 >= next_output:
            yield elapsed, sim_time, row
            next_output += output_step


def timed_frames(path, model, data, *, output_step=None):
    """Apply recorded poses and yield their replay times with the current MuJoCo state."""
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
        for elapsed, sim_time, row in rows:
            if not math.isnan(sim_time):
                data.time = sim_time
            for col, slot in positions:
                if col < len(row) and row[col]:
                    data.qpos[slot] = csv_number(row[col], 0.0)
            mujoco.mj_forward(model, data)
            yield elapsed, data


def recorded_frames(path, model, data, *, output_step=None):
    with closing(timed_frames(path, model, data, output_step=output_step)) as frames:
        for _, state in frames:
            yield state


def load_recording(recording, *, output_step=None):
    model = mujoco.MjModel.from_xml_path(str(scene_for(recording)))
    frames = timed_frames(recording / "data.csv", model, mujoco.MjData(model), output_step=output_step)
    return model, model.camera(EYE).id, frames


def replay(recording, output, max_frames=None, *, fps=VIDEO_FPS, speed=1.0):
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must be an MP4 file")
    if max_frames is not None and max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if not (math.isfinite(fps) and fps > 0 and math.isfinite(speed) and speed > 0):
        raise ValueError("Video fps and playback speed must be finite and positive")
    model, camera, poses = load_recording(recording, output_step=speed / fps)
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
                closing(poses) as frames:
            for _, frame in islice(frames, max_frames):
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
                        help="Recording or task directory (browse all with --view, export the first by default)")
    source.add_argument("--task", help="Category-qualified task, e.g. Bimanual-Coordination/task1")
    source.add_argument("--recording", type=cli_path, help="Alias for DIRECTORY")
    parser.add_argument("--episode", type=int, help="1-based recording number within the task (default 1)")
    parser.add_argument("--max-frames", type=int, help="Write at most N video frames")
    parser.add_argument("--record-fps", type=float, help="Output video fps (default 50)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default 1)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--view", action="store_true", help="Open the live MuJoCo viewer (Space pause, 7 replay, 8 next, Esc exit)")
    mode.add_argument("--output", type=cli_path, help="Destination MP4 for offline rendering")
    args = parser.parse_args()
    if args.task is None and args.episode is not None:
        parser.error("--episode requires --task")
    if args.view and (args.max_frames is not None or args.record_fps is not None):
        parser.error("--max-frames and --record-fps apply to offline MP4 rendering")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    try:
        if args.task is None:
            recordings = recordings_in(args.directory or args.recording)
        else:
            recordings = [task_recording(args.task, 1 if args.episode is None else args.episode)]
        if args.view:
            from .replay_viewer import view_recordings
            view_recordings(recordings, load_recording, speed=args.speed)
            return
        recording = recordings[0].resolve()
        fps = VIDEO_FPS if args.record_fps is None else args.record_fps
        filename = "first_person.mp4" if args.max_frames is None else f"first_{args.max_frames}_frames.mp4"
        relative = (recording.relative_to(RAW_ROOT) if recording.is_relative_to(RAW_ROOT)
                    else Path(recording.parent.name) / recording.name)
        output = args.output or ROOT / "results/raw_replay" / relative / filename
        print(f"Recording: {recording}", flush=True)
        count = replay(recording, output, args.max_frames, fps=fps, speed=args.speed)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{count} frames at {fps:g} fps ({args.speed:g}x) -> {output}")


if __name__ == "__main__":
    main()
