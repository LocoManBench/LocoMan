"""Select a working headless renderer before importing MuJoCo or PyOpenGL.

CUDA availability does not imply EGL availability on a compute server. Probe
each backend in a child process: a failed GL context must not poison the real
evaluation process (or leave PyOpenGL bound to the wrong platform).
"""
import json
import os
import subprocess
import sys


PROBE = '''
import json
import mujoco
import numpy as np
from OpenGL import GL
model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
  <light pos="0 0 3"/><geom type="sphere" size="0.2" rgba="1 0 0 1"/>
</worldbody></mujoco>""")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, width=64, height=64) as renderer:
    renderer.update_scene(data)
    rgb = renderer.render()
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8 and rgb.std() > 1
    print(json.dumps({"mujoco_version": mujoco.__version__,
        "vendor": GL.glGetString(GL.GL_VENDOR).decode(),
        "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
        "opengl_version": GL.glGetString(GL.GL_VERSION).decode()}))
'''


def select_backend(requested, *, environ=None, python=None):
    """Return (environment, diagnostics); explicit choices fail without fallback."""
    env = dict(os.environ if environ is None else environ)
    requested = requested.lower()
    if requested not in ("auto", "egl", "osmesa"):
        raise ValueError("Headless evaluation requires MUJOCO_GL=auto, egl, or osmesa")
    platform = env.get("PYOPENGL_PLATFORM", "").lower()
    if platform and platform not in ("egl", "osmesa"):
        raise ValueError("Unset PYOPENGL_PLATFORM or select egl/osmesa for headless evaluation")
    if requested != "auto" and platform and platform != requested:
        raise ValueError("MUJOCO_GL and PYOPENGL_PLATFORM must select the same backend")
    candidates = [requested] if requested != "auto" else ([platform] if platform else ["egl", "osmesa"])
    failures = {}
    for backend in candidates:
        candidate = dict(env, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
        candidate.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        # Keep software rasterization bounded on servers with many CPU cores.
        candidate.setdefault("LP_NUM_THREADS", "4")
        try:
            process = subprocess.run([python or sys.executable, "-c", PROBE], env=candidate,
                                     capture_output=True, text=True, timeout=120)
            if process.returncode:
                failures[backend] = (process.stderr or process.stdout)[-4000:]
                continue
            info = json.loads(process.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired as error:
            failures[backend] = f"Render probe timed out after {error.timeout}s (including Python imports)"
            continue
        except (ValueError, IndexError) as error:
            failures[backend] = str(error)
            continue
        software = backend == "osmesa" or any(name in info["renderer"].lower()
                                              for name in ("llvmpipe", "softpipe", "swrast"))
        info.update(backend=backend, requested=requested, software_rendering=software,
                    failed_probes=failures)
        candidate["LOCOMAN_RENDER_INFO"] = json.dumps(info)
        return candidate, info
    details = "\n".join(f"{backend}: {error}" for backend, error in failures.items())
    raise RuntimeError("Could not initialize a headless EGL or OSMesa renderer.\n" + details)


def rendering_info():
    """Metadata inherited from the launcher, suitable for config.json."""
    info = json.loads(os.environ.get("LOCOMAN_RENDER_INFO", "{}"))
    if os.environ.get("LOCOMAN_GS_ROOT"):
        return dict(backend="isaacsim_gs", physics="mujoco", asset_root=os.path.realpath(os.environ["LOCOMAN_GS_ROOT"]),
                    third_person=info or None)
    return info


def main(argv=None):
    command = list(sys.argv[1:] if argv is None else argv)
    if command[:1] == ["--"]:
        command.pop(0)
    try:
        env, info = select_backend(os.environ.get("MUJOCO_GL", "auto"))
    except (ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"MuJoCo: {info['backend']} | {info['vendor']} | {info['renderer']}", file=sys.stderr, flush=True)
    if not command:
        print(json.dumps(info, indent=2))
        return 0
    os.execve(sys.executable, [sys.executable, *command], env)


if __name__ == "__main__":
    raise SystemExit(main())
