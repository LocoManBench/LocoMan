"""Run and record one synchronous MuJoCo/SONIC episode."""
import json
import math
from pathlib import Path
import time
import traceback

import mujoco

from .paths import STANDING_POSE
from .gs_camera import GSCamera
from .loop import run_loop
from .physics import Physics, integer_steps
from .recording import Trajectory, write_json
from .render import Camera, replay


def episode_physics(scene, sonic, args):
    sonic.reset()
    return Physics(scene, sonic.parameters, control_dt=args.control_dt, physics_dt=args.physics_dt,
                   hand_update_dt=args.hand_update_dt, hand_delta=args.hand_delta, hand_kp=args.hand_kp,
                   hand_kd=args.hand_kd, max_close_ratio=args.max_close_ratio, initial_pose=args.initial_pose)


def warmup(physics, sonic, args, steps, trajectory=None):
    for index in range(steps):
        raw, obs = physics.standing_step(sonic)
        if trajectory is not None:
            trajectory.append(sonic.initial_token, sonic.initial_hands, raw, obs, -1, index)
        if physics.fallen(args.fall_height):
            raise RuntimeError("Robot fell during standing warmup; no valid trial started")
    if args.initial_pose == "dataset":
        supported = physics.feet_on_floor()
        if steps and not all(supported):
            raise RuntimeError("Dataset stance lacks two-foot support after SONIC warmup")
        return dict(standing_pose_file=STANDING_POSE.name, feet_on_floor_after_warmup=supported)
    return {}


def episode(scene, output, args, sonic, policy, builder, checker_type, *, camera_setup=None, gs_renderer=None):
    output.mkdir()
    (output / "chunks").mkdir()
    result = dict(scene=str(scene), status="error", reason="startup_error", valid_trial=False,
                  smoke_test=args.smoke_test, exec_steps=args.exec_steps, timeout_seconds=args.timeout,
                  videos=[], mujoco_version=mujoco.__version__)
    physics = trajectory = camera = None
    started = time.monotonic()
    events = (output / "chunks.jsonl").open("w")
    interrupted = False
    try:
        physics = episode_physics(scene, sonic, args)
        warmup_steps = integer_steps(args.settle_seconds, args.control_dt, "settle-seconds")
        timeout_steps = integer_steps(args.timeout, args.control_dt, "timeout")
        fall_steps = max(1, math.ceil(args.fall_hold/args.control_dt))
        result.update(initial_pose=args.initial_pose, control_dt=physics.control_dt, physics_dt=physics.dt,
                      physics_substeps=physics.substeps, warmup_steps=warmup_steps)
        if camera_setup is not None:
            result["camera"] = camera_setup(physics.model, physics.data, scene)
        # Retain the calibrated camera in the MJB for trajectory diagnostics.
        trajectory = Trajectory(physics, output, warmup_steps)
        checker_options = dict(hold_seconds=args.success_hold, max_speed=args.max_object_speed)
        if args.position_tolerance is not None:
            checker_options["position_tolerance"] = args.position_tolerance
        checker = checker_type(physics.model, **checker_options)
        if gs_renderer is None:
            camera = Camera(physics.model, args.camera_name, args.image_width, args.image_height)
        else:
            binding = args.training_profile["gs_scenes"][Path(scene).parent.name].copy()
            result["gs"] = binding
            result["camera"].pop("headlight_frame")
            result["camera"].update(near_m=.01, source="isaacsim_gs_training", projection_method="centered_pinhole")
            print(f"  GS {binding['scene_id']} yaw={binding['gs_yaw_deg']}° "
                  f"EV={binding['gs_exposure_ev']} dome={binding['dome_intensity']}", flush=True)
            camera = GSCamera(gs_renderer, physics.model, scene, binding, result["camera"])
        result.update(warmup(physics, sonic, args, warmup_steps, trajectory))
        print(f"  Ready: SONIC {1/physics.control_dt:g} Hz, physics {physics.dt:g}s, "
              f"{physics.substeps} physics steps/control step; VLA every {args.exec_steps} control steps", flush=True)

        def on_chunk(event):
            events.write(json.dumps(event, allow_nan=False) + "\n")
            events.flush()

        result.update(run_loop(physics, sonic, policy, builder, camera, checker, trajectory,
                               execute_steps=args.exec_steps, timeout_steps=timeout_steps,
                               fall_height=args.fall_height, fall_hold_steps=fall_steps, on_chunk=on_chunk,
                               record_chunks=getattr(args, "record_chunks", True),
                               on_intermediate_frame=camera.advance if gs_renderer is not None else None,
                               log_every=getattr(args, "log_every", 1),
                               continue_after_success=getattr(args, "continue_after_success", False)))
        result["valid_trial"] = not args.smoke_test
        criteria = result["criteria"]
        result.update(score=criteria.get("normalized_score", criteria.get("score", float(criteria["success"]))),
                      initial_goal_satisfied=criteria.get("initial_goal_satisfied", False),
                      initial_progress_score=criteria.get("initial_progress_score", 0.),
                      completed_atomic_steps=criteria.get("completed_atomic_steps"),
                      total_atomic_steps=criteria.get("total_atomic_steps"))
    except KeyboardInterrupt:
        interrupted = True
        result.update(status="interrupted", reason="interrupted", valid_trial=False)
    except Exception as error:
        result.update(status="error", reason="pipeline_error", error=str(error), valid_trial=False)
        (output / "error.log").write_text(traceback.format_exc())
        print(f"  ERROR: {error}", flush=True)
    finally:
        result["evaluation_wall_seconds"] = time.monotonic()-started
        events.close()
        if camera is not None:
            try:
                camera.close()
            except Exception as error:
                result.update(status="error", valid_trial=False, renderer_close_error=str(error))
                (output / "renderer_close_error.log").write_text(traceback.format_exc())
        if trajectory is not None:
            try:
                trajectory.save()
                result["trajectory"] = "trajectory.npz"
                result["recorded_states"] = len(trajectory.states)
            except Exception as error:
                result.update(status="error", valid_trial=False, trajectory_error=str(error))
        write_json(output / "result.json", result)
        if (trajectory is not None and not args.no_video and not interrupted and "trajectory_error" not in result
                and not (gs_renderer is not None and result["status"] == "error")):
            print("  Physics finished; rendering recorded first/third-person videos.", flush=True)
            try:
                result["videos"] = replay(output, fps=args.video_fps, width=args.video_width,
                                          height=args.video_height, camera_name=args.camera_name,
                                          image_width=args.image_width, image_height=args.image_height,
                                          lookat=args.third_lookat, azimuth=args.third_azimuth,
                                          elevation=args.third_elevation, distance=args.third_distance,
                                          gs_renderer=gs_renderer)
            except Exception as error:
                result["video_error"] = str(error)
                (output / "video_error.log").write_text(traceback.format_exc())
            write_json(output / "result.json", result)
    if interrupted:
        raise KeyboardInterrupt
    return result
