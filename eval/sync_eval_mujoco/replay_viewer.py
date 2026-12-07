"""Browse a directory of recorded poses in a single MuJoCo camera window."""
from contextlib import closing
import time

import glfw
import mujoco

from .dataset import IMAGE_HEIGHT, IMAGE_WIDTH


def play_recording(window, model, camera_id, frames, speed):
    width, height = map(int, model.cam_resolution[camera_id])
    glfw.set_window_aspect_ratio(window, width, height)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_id
    options = mujoco.MjvOption()
    scene = mujoco.MjvScene(model, maxgeom=20000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
    command = None
    paused_at = None

    def repaint(win):
        width, height = glfw.get_framebuffer_size(win)
        if width and height:
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), scene, context)
            glfw.swap_buffers(win)

    def draw_pose(state):
        mujoco.mjv_updateScene(model, state, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        repaint(window)

    def on_key(win, key, scancode, action, mods):
        nonlocal command, paused_at, start
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key in (glfw.KEY_7, glfw.KEY_KP_7):
            command = "restart"
        elif key in (glfw.KEY_8, glfw.KEY_KP_8):
            command = "next"
        elif key == glfw.KEY_SPACE:
            now = time.monotonic()
            if paused_at is None:
                paused_at = now
            else:
                start += now - paused_at
                paused_at = None

    try:
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, context)
        current = next(frames, None)
        if current is None:
            raise ValueError("The recording has no pose samples")
        start = time.monotonic()
        glfw.set_key_callback(window, on_key)
        glfw.set_window_refresh_callback(window, repaint)
        while not glfw.window_should_close(window) and command is None:
            if current is None or paused_at is not None:
                glfw.wait_events_timeout(0.1)
                continue
            elapsed, state = current
            delay = start + elapsed / speed - time.monotonic()
            if delay > 0:
                glfw.wait_events_timeout(min(delay, 0.1))
                continue
            # Apply every CSV row. Skip obsolete draws when the display falls behind.
            draw_now = elapsed == 0 or delay >= -1 / 60
            if draw_now:
                draw_pose(state)
            current = next(frames, None)
            if current is None and not draw_now:
                draw_pose(state)
            glfw.poll_events()
        return command
    finally:
        glfw.set_key_callback(window, None)
        glfw.set_window_refresh_callback(window, None)
        context.free()


def view_recordings(recordings, load_recording, *, speed):
    if not glfw.init():
        raise RuntimeError("Live replay needs a graphical display. Run in a desktop session or use working X11 forwarding.")
    try:
        window = glfw.create_window(IMAGE_WIDTH, IMAGE_HEIGHT, "LocoMan replay", None, None)
        if not window:
            raise RuntimeError("Could not open the MuJoCo viewer window. Check the display and its OpenGL support.")
        try:
            glfw.make_context_current(window)
            glfw.swap_interval(1)
            index = 0
            print("Space: pause/resume | 7: replay | 8: next | Esc: exit", flush=True)
            while index < len(recordings) and not glfw.window_should_close(window):
                recording = recordings[index]
                title = f"LocoMan replay [{index + 1}/{len(recordings)}] {recording.name}"
                glfw.set_window_title(window, title)
                print(f"{title} — {recording}", flush=True)
                model, camera, poses = load_recording(recording)
                with closing(poses) as frames:
                    command = play_recording(window, model, camera, frames, speed)
                if command == "next":
                    index += 1
        finally:
            glfw.destroy_window(window)
    finally:
        glfw.terminate()
