"""Exact-state first-person rendering and offline two-camera replay."""
import argparse
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np

from . import gs_bindings
from .dataset import (CAMERA_FAR_M, CAMERA_NEAR_M, IMAGE_HEIGHT, IMAGE_WIDTH,
                      LEFT_VIDEO_COMMENT, VIDEO_CRF, VIDEO_FPS, set_camera_clipping)


class Camera:
    def __init__(self, model, name="head_camera_left", width=IMAGE_WIDTH, height=IMAGE_HEIGHT,
                 third_person=False, lookat=None, azimuth=135., elevation=-25., distance=3.):
        self.model, self.width, self.height = model, width, height
        self.third_person = third_person
        self.camera_id = model.camera(name).id if not third_person else None
        if not third_person:
            # Older saved models also need the training depth range on replay.
            set_camera_clipping(model)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.view = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.view)
        self.view.azimuth, self.view.elevation, self.view.distance = azimuth, elevation, distance
        self.lookat = None if lookat is None else np.array(lookat)
        self.renderer = mujoco.Renderer(model, width=width, height=height)

    def render(self, data, *, draw=None):
        self.renderer.update_scene(data)
        scene = self.renderer.scene
        scene.stereo = mujoco.mjtStereo.mjSTEREO_NONE
        if self.third_person:
            if self.lookat is None:
                pelvis = data.xpos[self.model.body("pelvis").id]
                table_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "randomized_round_table_mount")
                target = data.xpos[table_id] if table_id >= 0 else pelvis + [1., 0., 0.]
                self.lookat = (pelvis + target) / 2
                self.lookat[2] = .65
            self.view.lookat[:] = self.lookat
            mujoco.mjv_updateCamera(self.model, data, self.view, scene)
        else:
            cid = self.camera_id
            # Convert before division: float32 sensor ratios would round the
            # shared 267 px focal length and diverge from the native renderer.
            sensor = self.model.cam_sensorsize[cid].astype(np.float64)
            intrinsic = self.model.cam_intrinsic[cid].astype(np.float64)
            if np.all(sensor > 0):
                fx, fy = intrinsic[:2] / sensor * [self.width, self.height]
                cx, cy = intrinsic[2:] / sensor * [self.width, self.height] + [self.width/2, self.height/2]
            else:
                # Compatibility for saved models without explicit intrinsics.
                # Current VLA entry points explicitly install user intrinsics.
                fx = fy = self.height / (2 * np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2))
                cx, cy = self.width / 2, self.height / 2
            rotation = data.cam_xmat[cid].reshape(3, 3)
            for camera in scene.camera:
                camera.pos[:] = data.cam_xpos[cid]
                camera.forward[:], camera.up[:] = -rotation[:, 2], rotation[:, 1]
                camera.orthographic = 0
                camera.frustum_near, camera.frustum_far = CAMERA_NEAR_M, CAMERA_FAR_M
                near = camera.frustum_near
                camera.frustum_center = near * ((self.width - 1) / 2 - cx) / fx
                camera.frustum_bottom = near * (cy + .5 - self.height) / fy
                camera.frustum_top = near * (cy + .5) / fy
                camera.frustum_width = 0 if fx == fy else near * self.width / (2 * fx)
            # update_scene placed the headlight at the free camera. Attach it
            # to the final eye pose, as in the training renderer.
            mujoco.mjv_makeLights(self.model, data, scene)
        # Replay-only decorations live in MjvScene, never in the physics model
        # or the observations sent to a policy.
        if draw is not None:
            draw(scene)
        # MuJoCo allocates a new RGB array when no output buffer is supplied.
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def depth_rgb(depth):
    """Use the reference videos' logarithmic Turbo scale, near red and far violet."""
    import cv2

    valid = np.isfinite(depth) & (depth > 0.)
    z = np.clip(np.where(valid, depth, 6.), .15, 6.)
    indices = np.rint(np.log(6. / z) * (255. / np.log(6. / .15))).astype(np.uint8)
    color = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB)


def replay(episode_dir, *, fps=VIDEO_FPS, width=IMAGE_WIDTH, height=IMAGE_HEIGHT, camera_name="head_camera_left",
           image_width=IMAGE_WIDTH, image_height=IMAGE_HEIGHT, lookat=None, azimuth=135., elevation=-25., distance=3.,
           overlay=None, video_prefix="", crf=VIDEO_CRF, web_compatible=False, webm_preview=False, gs_renderer=None,
           depth_video=False):
    """Load recorded states; never call mj_step and never contact a policy server."""
    import cv2

    if (fps < 1 or min(width, height, image_width, image_height) < 2
            or width % 2 or height % 2 or not 1 <= crf <= 51):
        raise ValueError("Video dimensions must be positive/even, fps positive, and CRF in [1, 51]")
    output = Path(episode_dir)
    gs = gs_bindings.replay_spec(output)
    if depth_video and not gs:
        raise ValueError("--depth-video requires Isaac Sim GS replay. Use run_gs.sh render.")
    if gs and (overlay is not None or camera_name != "head_camera_left"
               or (image_width, image_height) != (IMAGE_WIDTH, IMAGE_HEIGHT)):
        raise ValueError("GS replay requires the native head_camera_left at 672x376 without a MuJoCo overlay")
    model = mujoco.MjModel.from_binary_path(str(output / "model.mjb"))
    data = mujoco.MjData(model)
    with np.load(output / "trajectory.npz", allow_pickle=False) as trajectory:
        if str(trajectory["mujoco_version"]) != mujoco.__version__:
            raise ValueError("Replay must use the MuJoCo version that wrote model.mjb")
        states, times = trajectory["integration_state"], trajectory["eval_time"]
        spec = int(trajectory["state_spec"])
    # Exclude warmup when a trial started, retain it for diagnosing startup errors.
    first = min(int(np.searchsorted(times, -1e-8)), len(times)-1)
    duration = max(0., float(times[-1]-times[first]))
    sample_times = times[first] + np.arange(int(np.floor(duration*fps+1e-8))+1)/fps
    indices = np.clip(np.searchsorted(times, sample_times-1e-9), first, len(times)-1).tolist()
    if indices[-1] != len(times)-1:
        indices.append(len(times)-1)
    cameras, encoders = [], []
    # Never expose an MP4 before its index/faststart pass has completed. Keep
    # previous finished videos intact if rendering or encoding is interrupted.
    temporary = tempfile.TemporaryDirectory(prefix=f".{video_prefix}render-", dir=output)
    staging = Path(temporary.name)
    video_names = [f"{video_prefix}{name}.mp4" for name in ("first_person", "third_person", "side_by_side")]
    codec = ["-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
             "-crf", str(crf), "-pix_fmt", "yuv420p", "-tag:v", "avc1", "-movflags", "+faststart"]
    # Match the training PyAV writer's RGB-to-YUV conversion and x264 slice threading.
    left_codec = [*codec, "-sws_flags", "bilinear", "-thread_type", "slice"]
    if (camera_name == "head_camera_left" and overlay is None
            and (image_width, image_height, crf) == (IMAGE_WIDTH, IMAGE_HEIGHT, VIDEO_CRF)):
        comment = gs_bindings.video_comment(gs[1]) if gs else LEFT_VIDEO_COMMENT
        left_codec += ["-metadata", f"comment={comment}"]
    preview_codec = codec
    if web_compatible:
        preview_codec = [*codec, "-profile:v", "baseline", "-bf", "0", "-refs", "1", "-g", str(2 * fps)]
    log_name = f"{video_prefix}ffmpeg.log"
    log = (output / log_name).open("w")
    owned_renderer = None
    try:
        if gs:
            from .gs_camera import GSCamera, Renderer
            if gs_renderer is None:
                gs_renderer = owned_renderer = Renderer("cuda:0", output)
            cameras.append(GSCamera(gs_renderer, model, *gs))
        else:
            cameras.append(Camera(model, camera_name, image_width, image_height))
        cameras.append(Camera(model, width=width, height=height, third_person=True,
                              lookat=lookat, azimuth=azimuth, elevation=elevation, distance=distance))

        def start_encoder(name, frame_width, options):
            encoders.append(subprocess.Popen([
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-filter_threads", "1", "-f", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{frame_width}x{height}", "-r", str(fps),
                "-i", "pipe:0", *options, str(staging / name)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log))

        start_encoder(video_names[0], width, left_codec)
        start_encoder(video_names[1], width, preview_codec)
        if depth_video:
            # Match the colour matrix and range of the benchmark's RGB-D previews.
            depth_codec = [*preview_codec, "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                           "-color_range", "tv", "-metadata",
                           f"comment=3DGS {gs[1]['scene_id']} + RTX, left optical Z, Turbo log 0.15 to 6 m"]
            for label, frame_width in (("depth", width), ("rgb_depth", width * 2)):
                video_names.append(f"{video_prefix}{label}.mp4")
                start_encoder(video_names[-1], frame_width, depth_codec)
        for frame, index in enumerate(indices):
            mujoco.mj_setState(model, data, states[index], spec)
            mujoco.mj_forward(model, data)
            extra_labels = overlay.prepare_frame(index, data) if overlay is not None else []
            for camera, encoder in zip(cameras, encoders):
                if depth_video and not camera.third_person:
                    observation = camera.render_observation(data)
                    rgb = observation["head_camera_left"]
                    color = depth_rgb(observation["depth_head_camera_left"])
                    if color.shape[:2] != (height, width):
                        color = cv2.resize(color, (width, height), interpolation=cv2.INTER_NEAREST)
                else:
                    rgb = camera.render(data, draw=overlay.draw) if overlay is not None else camera.render(data)
                if rgb.shape[:2] != (height, width):
                    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                if depth_video and not camera.third_person:
                    encoders[2].stdin.write(color.tobytes())
                    encoders[3].stdin.write(np.hstack((rgb, color)).tobytes())
                if camera.third_person or overlay is not None:
                    shown_time = 0. if abs(times[index]) < 1e-8 else times[index]
                    label = ("third" if camera.third_person else "first") + f" | sim {shown_time:.2f}s"
                    scale = max(1., height / IMAGE_HEIGHT) if overlay is not None else 1.
                    for row, line in enumerate([label, *extra_labels]):
                        origin = (round(6 * scale), round((16 + row * 15) * scale))
                        cv2.putText(rgb, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .4 * scale,
                                    (0, 0, 0), max(3, round(3 * scale)), cv2.LINE_AA)
                        cv2.putText(rgb, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .4 * scale,
                                    (255, 255, 255), max(1, round(scale)), cv2.LINE_AA)
                encoder.stdin.write(rgb.tobytes())
            if frame % max(1, 2 * fps) == 0:
                print(f"  replay {frame+1}/{len(indices)}", flush=True)
        for encoder in encoders:
            encoder.stdin.close()
        for encoder in encoders:
            if encoder.wait(timeout=60):
                raise RuntimeError(f"Video encoding failed; see {log_name}")
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", str(staging / video_names[0]),
            "-i", str(staging / video_names[1]),
            "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]",
            *preview_codec, str(staging / video_names[2])],
            stdout=subprocess.DEVNULL, stderr=log, check=True)
        if webm_preview:
            preview_name = f"{video_prefix}side_by_side.webm"
            print("  Encoding VP8/WebM preview for VS Code.", flush=True)
            bitrate = max(1_000_000, round(2 * width * height * fps * .12))
            subprocess.run([
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(staging / video_names[2]),
                "-an", "-c:v", "libvpx", "-threads", "4", "-deadline", "good", "-cpu-used", "4",
                "-crf", "10", "-b:v", str(bitrate), "-g", str(2 * fps), "-pix_fmt", "yuv420p",
                str(staging / preview_name)], stdout=subprocess.DEVNULL, stderr=log, check=True)
            video_names.append(preview_name)
        for name in video_names:
            os.replace(staging / name, output / name)
        print(f"  Videos ready: {', '.join(video_names)}", flush=True)
        return video_names
    finally:
        for encoder in encoders:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
        for camera in cameras:
            camera.close()
        if owned_renderer is not None:
            owned_renderer.close()
        log.close()
        temporary.cleanup()


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--fps", type=int, default=VIDEO_FPS)
    parser.add_argument("--crf", type=int, default=VIDEO_CRF, help="H.264 quality; lower is clearer (1..51)")
    parser.add_argument("--width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--camera-name", default="head_camera_left")
    parser.add_argument("--depth-video", action="store_true",
                        help="Also render depth.mp4 and rgb_depth.mp4 from GS and RTX depth")
    parser.add_argument("--image-width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--image-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--lookat", type=float, nargs=3)
    parser.add_argument("--azimuth", type=float, default=135.)
    parser.add_argument("--elevation", type=float, default=-25.)
    parser.add_argument("--distance", type=float, default=3.)
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.fps < 1 or min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        parser.error("fps must be positive and video dimensions must be positive even integers")
    args.episode_dir = Path(os.environ.get("LOCOMAN_RENDER_CWD", ".")) / args.episode_dir
    replay(**vars(args))


if __name__ == "__main__":
    main()
