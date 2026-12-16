"""Isaac Sim 6 process for the SONIC FPV renderer. Only MuJoCo advances time."""
import gc
from multiprocessing.connection import Connection
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback

from eval.sync_eval_mujoco.server import set_parent_death_signal


def render(scene, state, command, preroll=False):
    """Update all products after one sim.render(), then transfer only the requested channels."""
    import omni.usd
    import torch
    from eval.isaacsim.scene import LEFT, RIGHT, DEPTH

    sim = scene["sim"]
    robot = scene["robot"]
    qpos, qvel, bodies = state[:3]
    with torch.inference_mode():
        q = torch.tensor([qpos], dtype=torch.float32, device=robot.device)
        v = torch.tensor([qvel], dtype=torch.float32, device=robot.device)
        robot.write_root_pose_to_sim(q[:, :7])
        robot.write_root_velocity_to_sim(v[:, :6])
        robot.write_joint_state_to_sim(q[:, 7:], v[:, 6:], joint_ids=scene["joint_ids"])
        for prim, body in zip(scene["prims"], bodies, strict=True):
            scene["set_pose"](prim, tuple(body[:3]), tuple(body[3:]))
        if preroll:
            deadline = time.monotonic() + 120
            while omni.usd.get_context().get_stage_loading_status()[2]:
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out loading the NuRec stage")
                sim.render()
            for _ in range(64):
                sim.render()
        sim.render()
        for camera in scene["cameras"].values():
            camera.update(1/50, force_recompute=True)
        if command == "advance":
            return None

        def rgb(eye):
            pixels = scene["cameras"][eye].data.output["rgb"][0, ..., :3]
            if pixels.shape != (376, 672, 3) or pixels.dtype != torch.uint8:
                raise ValueError(f"Unexpected {eye} RGB {pixels.shape} {pixels.dtype}")
            return pixels.contiguous().cpu().numpy().tobytes()

        if command == "render":
            return rgb(LEFT)
        depth = scene["cameras"][LEFT].data.output[DEPTH][0, ..., 0]
        if depth.shape != (376, 672) or depth.dtype != torch.float32:
            raise ValueError(f"Unexpected depth buffer {depth.shape} {depth.dtype}")
        # RTX measures the meshes only. Project the NuRec room from the same MuJoCo pose.
        merged = scene["depth"].render(state[3], depth.cpu().numpy())
        return rgb(LEFT), rgb(RIGHT), merged.tobytes()


def release(app, scene):
    import omni.usd
    import torch

    sim = scene["sim"]
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe()
        sim._app_control_on_stop_handle = None
    for camera in scene["cameras"].values():
        camera.__del__()
        camera._rep_registry = {}  # Detach each render product exactly once.
    scene["robot"].__del__()
    sim.stop()
    sim.clear_all_callbacks()
    sim.clear_instance()
    if not omni.usd.get_context().new_stage():
        raise RuntimeError("Could not release Isaac Sim stage")
    app.update()
    scene.clear()
    gc.collect()
    torch.cuda.empty_cache()


def serve(channel, gpu, log):
    from isaaclab.app import AppLauncher
    from isaacsim import SimulationApp

    SimulationApp.DEFAULT_LAUNCHER_CONFIG["limit_cpu_threads"] = 4
    sys.argv = [__file__]
    device = f"cuda:{gpu}"
    kit_args = [
        f"--/renderer/activeGpu={gpu}", "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false", "--/UJITSO/geometry=false",
        "--/persistent/UJITSO/geometry=false", "--/renderer/scenePartitioning/enabled=true",
        "--/renderer/scenePartitioning/showAllPartitionsByDefault=false",
        "--/plugins/carb.tasking.plugin/threadCount=4", "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
        f"--/log/file={log}",
    ]
    launcher = AppLauncher(headless=True, enable_cameras=True, device=device, kit_args=" ".join(kit_args))
    import torch
    from eval.isaacsim.depth import SceneDepth
    from eval.isaacsim.scene import build_scene, scene_info

    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    while True:
        try:
            command, payload = channel.recv()
        except EOFError:
            break
        if command != "open":
            raise RuntimeError(f"Expected scene setup, got {command}")
        with tempfile.TemporaryDirectory(prefix="locoman_gs_") as tmp:
            setup, pose = payload
            scene = build_scene(device, Path(tmp), setup)
            scene["depth"] = SceneDepth(setup, device)
            render(scene, pose, "advance", preroll=True)
            channel.send(scene_info(scene, setup))
            while True:
                command, payload = channel.recv()
                if command == "release":
                    break
                if command not in ("render", "observe", "advance"):
                    raise RuntimeError(f"Unexpected renderer command {command}")
                channel.send(render(scene, payload, command))
            release(launcher.app, scene)
        channel.send(None)
    launcher.app.close(wait_for_replicator=False)


if __name__ == "__main__":
    fd, parent_pid, gpu_id, kit_log = sys.argv[1:]
    set_parent_death_signal(parent_pid, signal.SIGKILL)
    with Connection(int(fd)) as connection:
        try:
            serve(connection, int(gpu_id), kit_log)
        except BaseException as error:
            traceback.print_exc()
            connection.send(dict(error=str(error)))
            sys.exit(1)
