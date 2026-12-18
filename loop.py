"""The only evaluation scheduler: capture → blocking VLA → N SONIC ticks."""
import copy
import time

import numpy as np

from .policy import Chunk
from .recording import observation_arrays, write_npz


def run_loop(physics, sonic, policy, builder, camera, checker, trajectory, *,
             execute_steps, timeout_steps, fall_height, fall_hold_steps, on_chunk=None,
             record_chunks=True, log_every=1, continue_after_success=False, on_intermediate_frame=None):
    policy.reset()
    start_time, start_physics = physics.data.time, physics.physics_steps
    executed, chunk_id, fall_ticks = 0, 0, 0
    criteria = checker.evaluate(physics.data, 0.)
    persistent = bool(getattr(checker, "persistent_success", False))
    first_success_seconds = first_success_criteria = None
    chunk_events = []
    while executed < timeout_steps:
        state_before = physics.integration_state()
        physics_before = physics.physics_steps
        captured_time = float(physics.data.time)
        # Both image and proprioception are read with physics at this exact boundary.
        frame = camera.render_observation(physics.data) if hasattr(camera, "render_observation") else None
        rgb = camera.render(physics.data) if frame is None else frame["head_camera_left"]
        observation = builder.build(rgb, physics.state(), captured_time)
        if frame is not None:
            observation["video"]["head_camera_right"] = frame["head_camera_right"][None, None]
            observation["depth"] = {"head_camera_left": frame["depth_head_camera_left"][None, None]}
        if record_chunks or chunk_id == 0:
            arrays = observation_arrays(observation)
            request_path = trajectory.output / "chunks" / f"{chunk_id:06d}_observation.npz"
            write_npz(request_path, **arrays, integration_state=state_before,
                      control_step=np.array(executed), physics_step=np.array(physics_before),
                      sim_time=np.array(captured_time))
        requested = time.monotonic()
        action = policy.infer(observation)
        inference_seconds = time.monotonic()-requested
        if physics.physics_steps != physics_before or not np.array_equal(state_before, physics.integration_state()):
            raise RuntimeError("Physics changed during capture/VLA inference")
        chunk = Chunk.from_action(action, execute_steps)
        if record_chunks:
            write_npz(trajectory.output / "chunks" / f"{chunk_id:06d}_action.npz",
                      motion_token=chunk.tokens, hand_scores=chunk.hand_scores)
        event = dict(chunk_id=chunk_id, start_step=executed, capture_sim_time=captured_time,
                     capture_eval_time=executed*physics.control_dt,
                     capture_physics_step=physics_before, inference_seconds=inference_seconds,
                     returned_horizon=len(chunk.tokens), requested_steps=execute_steps, executed_steps=0)
        reason = None
        try:
            for index in range(min(execute_steps, timeout_steps-executed)):
                token, hands = chunk.at(index)
                measured = physics.state()
                target, raw, decoder_obs = sonic.action(token, measured["body_q"], measured["body_dq"],
                                                         measured["angular_velocity"], measured["gravity"])
                physics.step(target, hands)
                trajectory.append(token, hands, raw, decoder_obs, chunk_id, index)
                executed += 1
                event["executed_steps"] += 1
                expected_physics = start_physics+executed*physics.substeps
                if physics.physics_steps != expected_physics or abs(physics.data.time-start_time-executed*physics.control_dt) > 1e-7:
                    raise RuntimeError("Control/physics step counts diverged")
                elapsed = executed*physics.control_dt
                criteria = checker.evaluate(physics.data, elapsed)
                # The last legal tick is included in the deadline, never beyond it.
                if criteria.get("failure", False):
                    reason = criteria.get("reason", "task_failure")
                    break
                if criteria["success"]:
                    if first_success_seconds is None:
                        first_success_seconds = elapsed
                        first_success_criteria = copy.deepcopy(criteria)
                        if persistent:
                            print(f"  First success at {elapsed:.2f}s; requiring the goal to persist "
                                  f"to {timeout_steps*physics.control_dt:.2f}s", flush=True)
                        elif continue_after_success:
                            print(f"  First success at {elapsed:.2f}s; continuing policy execution "
                                  f"to {timeout_steps*physics.control_dt:.2f}s", flush=True)
                    if not continue_after_success and not persistent:
                        reason = criteria.get("reason", "task_success")
                        break
                # Floor-pickup tasks intentionally kneel below the generic
                # height cutoff and report their own falls through failure.
                fallen = (not getattr(checker, "handles_fall_detection", False)
                          and physics.fallen(fall_height))
                fall_ticks = fall_ticks+1 if fallen else 0
                if fall_ticks >= fall_hold_steps:
                    reason = "robot_fell"
                    break
                # Keep RTX temporal history at the training rate (50 Hz). The
                # next query renders its own frame at the exact chunk boundary.
                if on_intermediate_frame and index+1 < execute_steps and executed < timeout_steps:
                    on_intermediate_frame(physics.data)
            if executed == timeout_steps and reason is None:
                reason = "timeout"
        finally:
            event.update(end_step=executed, end_physics_step=physics.physics_steps,
                         end_sim_time=float(physics.data.time), terminal_reason=reason)
            chunk_events.append(event)
            if on_chunk is not None:
                on_chunk(event)
        if chunk_id % log_every == 0 or reason is not None:
            print(f"  chunk={chunk_id} sim={executed*physics.control_dt:.2f}s "
                  f"executed={event['executed_steps']}/{execute_steps} infer={inference_seconds:.3f}s", flush=True)
        chunk_id += 1
        if reason is not None:
            success = bool(criteria["success"] and not criteria.get("failure", False))
            if success and persistent and reason == "timeout":
                reason = criteria.get("reason", "task_success")
            result = dict(status="success" if success else "fail",
                          reason=reason,
                          control_steps=executed, physics_steps=executed*physics.substeps,
                          sim_seconds=executed*physics.control_dt, chunks=len(chunk_events), criteria=criteria)
            if continue_after_success:
                # Preserve the benchmark's first-success outcome while exposing
                # the actual stopping reason and the checker at the final frame.
                # The controller and policy keep executing throughout the tail.
                result.update(continue_after_success=True,
                              first_success_seconds=first_success_seconds,
                              recording_stop_reason=reason,
                              recorded_to_timeout=executed == timeout_steps,
                              post_success_seconds=(None if first_success_seconds is None else
                                                    executed*physics.control_dt-first_success_seconds),
                              final_criteria=copy.deepcopy(criteria))
                if first_success_criteria is not None and not persistent:
                    result.update(status="success",
                                  reason=first_success_criteria.get("reason", "task_success"),
                                  criteria=first_success_criteria)
            return result
    raise ValueError("timeout_steps must be positive")
