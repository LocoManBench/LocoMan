"""Success criteria for the SONIC 1.1 benchmark.

Long-horizon tasks credit observed subtasks in instruction order. Other
SONIC 1.1 tasks latch success on the first matching semantic state, except
PERSISTENT_SUCCESS tasks, whose placement goal must hold through the deadline.
"""
from copy import deepcopy
import numpy as np
import mujoco

from eval.sync_eval_mujoco.task_ids import TASKS_BY_CATEGORY, source_task_id, task_source
from eval.sync_eval_mujoco.tasks.sonic_0 import checker_for as sonic0_checker
from eval.sync_eval_mujoco.tasks._catalog import build_task, NEW_TASKS as CATALOG_TASKS
from eval.sync_eval_mujoco.tasks._geometry import StableCondition, relative_speeds
from eval.sync_eval_mujoco.tasks._primitives import (
    AtStart, Context, Joint, Lift, NotYet, Pedal, Placement, Region, Removed, Shape, TaskChecker,
    contact,
)
from eval.sync_eval_mujoco.tasks.task51 import SuccessChecker as GoalLineChecker
from .asset_regions import AssetRegion
from .relaxed_goals import (
    CRITERIA_VERSION, DRAWER_OPENING, POSITION_TOLERANCE, RelaxedLift,
    RelaxedPlacement, relax_definitions,
)

PICKUP_STAND = {1, 3, 4, 5}
CROSSING = {2, 6, 7, 76, 100, 101}
PEDALS = {72, 77, 78, 79, 80, 81, 82}
CYLINDERS = {73, 83, 84, 85, 86, 87}
WATERING = {74, 88, 89, 90, 91, 92}
DRAWERS = {75, 93, 94, 95, 96}
PICKUP_EVENTS = {10: "comasset_watering_can_dey3_mount", 25: "shopping_basket007_mount",
                 30: "handled_storage_box_mount"}
SURFACE_EVENTS = {36, 40, 60}
SUPPORTED = (set(CATALOG_TASKS) | PICKUP_STAND | CROSSING |
             PEDALS | CYLINDERS | WATERING | DRAWERS | {12, 51, 52, 97, 98, 99})
LONG_HORIZON = {task_source(name)[1] for name in TASKS_BY_CATEGORY["Long-Horizon-Execution"]}
LONG_HORIZON_REVISION = "ordered_prompt_subtasks_v1"
# Once a placement goal is first reached, it must remain true until the
# deadline; touching the object with the robot does not invalidate it.
PERSISTENT_SUCCESS = {14, 15, 16, 18, 31, 39, 40, 55, 60, 67, 89}
# A brief touch may lift the can more than the 3 cm placement tolerance;
# only leaving the target continuously for this long revokes success.
PERSISTENT_LEAVE_GRACE_SECONDS = {16: .5}


class Stand:
    def __init__(self, ctx):
        self.ctx = ctx
        self.pelvis = ctx.model.body("pelvis").id
        self.floor = ctx.model.geom("floor").id
        self.feet = [Shape(ctx.model, side + "_ankle_roll_link") for side in ("left", "right")]

    def evaluate(self, data, elapsed):
        z = float(data.xpos[self.pelvis, 2] - data.geom_xpos[self.floor, 2])
        up = float(data.xmat[self.pelvis, 8])
        speed, _ = relative_speeds(self.ctx.model, data, self.pelvis, 0)
        grounded = [contact(data, f.geoms, {self.floor}) for f in self.feet]
        return z >= .50 and up >= .65, dict(
            pelvis_height_m=z, pelvis_up=up, root_speed_m_s=speed, feet_grounded=grounded,
            required_pelvis_height_m=.50, require_foot_contact=False, require_stationary=False)


class PickupStand:
    def __init__(self, ctx, body):
        self.lift, self.stand = RelaxedLift(ctx, body), Stand(ctx)

    def evaluate(self, data, elapsed):
        lifted, lift_info = self.lift.evaluate(data, elapsed)
        standing, stand_info = self.stand.evaluate(data, elapsed)
        return lifted and standing, {
            **lift_info, **stand_info,
            "lifted": lifted, "standing": standing}


class RestingOn(RelaxedPlacement):
    """The receiving container is on its intended surface in this frame."""


class PickupEvent(RelaxedLift):
    """A grasped object has been lifted clear; holding still is not requested."""


class SurfacePlacementEvent(RelaxedPlacement):
    """The object is on the intended surface in this frame."""


def definitions(task, ctx):
    m, d = ctx.model, ctx.initial
    if task == "sonic_real_task1":
        return [PickupStand(ctx, "drink011_yogurt_bottle_mount")], []
    def region(supports, **kw):
        return Region(m, d, supports, **kw)
    def place(body, target):
        return Placement(ctx, body, target)
    if task in PICKUP_EVENTS:
        return [PickupEvent(ctx, PICKUP_EVENTS[task])], []
    if task == 26 and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                       "comasset_watering_can_dey3_mount") >= 0:
        # The released task26 scenes use the same watering can as task10.
        return [PickupEvent(ctx, "comasset_watering_can_dey3_mount")], []
    if task == 36:
        surface = region("thor_manipulathor_liftable_cabinets_cabinet_straight_03_Cabinet_Straight_03_cabinet_straight_03_PrimitiveCollider_1")
        return [SurfacePlacementEvent(ctx, "comasset_watering_can_dey3_mount", surface, release=False)], []
    if task in PICKUP_STAND:
        body = "task23_tennis_ball" if task == 3 else "task29_yogurt_bottle"
        return [PickupStand(ctx, body)], []
    if task in PEDALS:
        return [Pedal(ctx, "randomized_custom_step_trash_can_")], []
    if task in CYLINDERS:
        box = (AssetRegion(m, d, "randomized_green_box_mount", cavity=True) if task >= 84 else
               region("randomized_green_box_green_box_floor_collision",
                      walls="randomized_green_box_green_box_wall_*_collision"))
        table = region("randomized_round_table_top_collision")
        return [place("randomized_green_cylinder_mount", box), RestingOn(ctx,"randomized_green_box_mount",table)], []
    if task in WATERING:
        return [place("shower_23cm_floor_mount", region("square_table_2real_05pct_tabletop_collision"))], []
    if task in DRAWERS:
        target = region("drawer_upper_bottom_collision", walls=[
            "drawer_upper_left_wall_collision", "drawer_upper_right_wall_collision",
            "drawer_upper_rear_panel_collision", "drawer_upper_front_inner_wall_collision"],
            ceiling="drawer_cabinet_top_collision")
        can = place("drawer_top_071_can_base3_mount", target)
        opened = Joint(ctx, "drawer_upper_drawer_slide", .18)
        # These prompts ask to open and insert; they do not ask to close it.
        return [can], [[opened, NotYet(can)]]
    if task == 12:
        j = m.joint("drawer_upper_drawer_slide").id
        return [Joint(ctx, "drawer_upper_drawer_slide", .5*float(m.jnt_range[j, 1]))], []
    if task == 52:
        return [place("handled_storage_box_floor_mount", AssetRegion(m,d,"square_table_2real_05pct_mount"))], []
    if task == 27:
        return [place("drawer_top_red_cuboid_mount", region("eval_bin_*_bottom", walls="eval_bin_*_wall_*"))], []
    if task == 37:
        container = "free_green_box_target_container_mount"
        return [place("source_green_cylinder_inside_upper_drawer_mount", AssetRegion(m,d,container,cavity=True)),
                RestingOn(ctx,container,AssetRegion(m,d,"round_table_2real_05pct_mount"))], []
    if task == 38:
        container = "free_green_box_target_container_on_drawer_mount"
        bottle = place("task_obj_0_001_bottle_8_body", AssetRegion(m,d,container,cavity=True))
        opened = Joint(ctx, "right_side_drawer_seed6_upper_drawer_slide", DRAWER_OPENING)
        return [bottle, place(container,AssetRegion(m,d,"round_table_2real_05pct_mount"))], [
            [opened], [bottle]]
    if task == 40:
        return [SurfacePlacementEvent(ctx, "free_green_box_target_container_on_drawer_seed7_mount",
                                      AssetRegion(m,d,"round_table_2real_05pct_mount"), release=False)], []
    if task == 43:
        return [place("shower_23cm_floor_mount",AssetRegion(m,d,"round_table_2real_05pct_mount"))], []
    if task == 60:
        return [SurfacePlacementEvent(ctx, "floor_cardboard_box_mount", region("task_table_top"),
                                      release=False)], []
    if task in (55,61):
        box = AssetRegion(m,d,"green_box_target_container_mount",cavity=True)
        if task == 55:
            return [place("source_green_cylinder_on_square_table_mount",box)], []
        bottle = place("task_obj_0_001_bottle_13_body",box)
        trash = (region("eval_bin_*_bottom",walls="eval_bin_*_wall_*")
                 if any((m.geom(g).name or '').startswith('eval_bin_') for g in range(m.ngeom)) else
                 region("custom_step_trash_can_bin_bottom_collision", walls="custom_step_trash_can_bin_*_wall_collision"))
        block = place("source_red_cuboid_mount",trash)
        return [bottle,block], [[bottle,NotYet(block)], [Pedal(ctx,"custom_step_trash_can_"),NotYet(block)]]
    final, stages = build_task({97: 39, 99: 66}.get(task, task), ctx)
    if task in {33, 45}:
        # These catalog targets use a floor collider plus an inset, rather than
        # explicit wall colliders. Preserve their meaning as containers.
        target = final[0].region
        target.cavity = True
        body = "shopping_basket007_basket_body" if task == 33 else "task_obj_0_063_tabletrashbin_7_body"
        target.rim_height = float(target.local(d, Shape(m, body))[:, 2].max())
    if task in {20,35,48}:
        # The book base / receiving box starts on the table; opening the book
        # or inserting an object does not require fitting its entire outline.
        existing = final[1]
        final[1] = RestingOn(ctx,m.body(existing.object.body).name,existing.region,release=existing.release)
    return final, stages


class SoncTaskChecker(TaskChecker):
    handles_fall_detection = True

    def __init__(self, model, hold_seconds=0., position_tolerance=POSITION_TOLERANCE, max_speed=.05):
        self.ctx = Context(model, position_tolerance, max_speed)
        self.final, self.stages = relax_definitions(*definitions(self.TASK, self.ctx))
        # A receiver's original table pose is context, not an extra goal of an
        # insertion/opening instruction. Explicit moving goals (task38) remain.
        self.final = [p for p in self.final if not isinstance(p, RestingOn)]
        self.stage, self.history = 0, []
        self.hold = StableCondition(0.)
        self.stage_hold = StableCondition(0.)
        self.pelvis = model.body("pelvis").id
        self.persistent_success = self.TASK in PERSISTENT_SUCCESS
        self.leave_hold = StableCondition(PERSISTENT_LEAVE_GRACE_SECONDS.get(self.TASK, 0.))
        self.first_success_elapsed = None
        self._success_result = None
        self._failure_result = None

    def evaluate(self, data, elapsed):
        if self._failure_result is not None:
            return deepcopy(self._failure_result)
        if self._success_result is not None:
            return deepcopy(self._success_result)
        outcomes = [predicate.evaluate(data, elapsed) for predicate in self.final]
        matched = bool(all(ok for ok, _ in outcomes))
        if self.persistent_success:
            if matched and self.first_success_elapsed is None:
                self.first_success_elapsed = float(elapsed)
            left = self.first_success_elapsed is not None and not matched
            failure, left_seconds = self.leave_hold.update(left, elapsed)
            result = dict(success=bool(matched and not left), failure=bool(left and failure),
                          reason=("left_target_after_success" if left and failure else
                                  f"{self.task_name}_complete" if matched else "left_target_grace"),
                          conditions={str(i): dict(valid=ok, **details)
                                      for i, (ok, details) in enumerate(outcomes)},
                          completed_stages=0, required_stages=0, stage_history=[], current_stage={},
                          required_hold_seconds=0., stable_seconds=0., require_sequence=False,
                          success_latched=False, success_frame_seconds=self.first_success_elapsed,
                          require_persistence=True, leave_grace_seconds=self.leave_hold.seconds,
                          left_target_seconds=left_seconds,
                          robot_collapsed=bool(data.xpos[self.pelvis, 2] < .18 or data.xmat[self.pelvis, 8] < .25),
                          criteria_version=CRITERIA_VERSION)
            if result["failure"]:
                self._failure_result = deepcopy(result)
            return result
        result = dict(success=matched, failure=False, reason=f"{self.task_name}_complete",
                      conditions={str(i): dict(valid=ok, **details)
                                  for i, (ok, details) in enumerate(outcomes)},
                      completed_stages=0, required_stages=0, stage_history=[], current_stage={},
                      required_hold_seconds=0., stable_seconds=0., require_sequence=False,
                      success_latched=matched, success_frame_seconds=float(elapsed) if matched else None,
                      robot_collapsed=bool(data.xpos[self.pelvis, 2] < .18 or data.xmat[self.pelvis, 8] < .25),
                      criteria_version=CRITERIA_VERSION)
        if matched:
            self._success_result = deepcopy(result)
        return result


class BottleOutOfDrawer:
    def __init__(self, ctx, bottle):
        prefix = "right_side_drawer_seed6_upper_"
        self.bottle = bottle
        self.drawer = Region(ctx.model, ctx.initial, prefix + "bottom_collision")
        wall = Shape(ctx.model, geoms={ctx.model.geom(prefix + "left_wall_collision").id})
        self.rim = self.drawer.local(ctx.initial, wall)[:, 2].max()

    def evaluate(self, data, elapsed):
        points = self.drawer.local(data, self.bottle)
        above = points[:, 2].min() > self.rim
        beyond = np.any((points[:, :2] @ self.drawer.normals.T).min(0) > self.drawer.offsets)
        return bool(above or beyond), dict(above_drawer=bool(above), outside_drawer=bool(beyond))


class LongHorizonChecker(SoncTaskChecker):
    """One point per observed instruction subtask, retained in execution order."""
    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        final = self.final
        if self.TASK == 13:
            self.subtasks = [("掀开马桶盖", [final[1]]), ("把搋子放入马桶", [final[0]])]
        elif self.TASK == 38:
            extracted = BottleOutOfDrawer(self.ctx, final[0].object)
            self.subtasks = [("从上层抽屉取出瓶子", [extracted]), ("把瓶子放进箱子", [final[0]]),
                             ("把箱子搬到桌上", [final[1]])]
        elif self.TASK == 44:
            dispenser = model.body(final[0].object.body).name
            self.subtasks = [("拿起皂液瓶", [RelaxedLift(self.ctx, dispenser)]),
                             ("把皂液瓶放进水槽下的柜子", final)]
        elif self.TASK == 70:
            self.subtasks = [("把瓶子放进冰箱", [final[0]]), ("关好冰箱门", final[1:])]
        elif self.TASK == 71:
            self.subtasks = [("把蜡烛放进碗里", [final[0]]), ("把杯子放进左上抽屉", [final[1]]),
                             ("关好抽屉", [final[2]])]
        elif self.TASK == 75:
            self.subtasks = [("拉开上层抽屉", self.stages[0]), ("把罐子放进抽屉", final)]
        else:
            raise ValueError(f"Missing instruction subtasks for {self.TASK}")
        self.times = []
        self.previously_met = False

    def current_met(self, data, elapsed):
        _, predicates = self.subtasks[len(self.times)]
        return all(p.evaluate(data, elapsed)[0] for p in predicates)

    def evaluate(self, data, elapsed):
        total = len(self.subtasks)
        if len(self.times) < total:
            met = self.current_met(data, elapsed)
            if elapsed > 0 and met and not self.previously_met:
                self.times.append(float(elapsed))
                # If the next goal already holds, it must be achieved again
                # in sequence (e.g. a fridge that was closed before insertion).
                met = len(self.times) < total and self.current_met(data, elapsed)
            self.previously_met = met
        completed = len(self.times)
        success = completed == total
        steps = [dict(step=i+1, name=name, completed=i < completed,
                      elapsed=self.times[i] if i < completed else None)
                 for i, (name, _) in enumerate(self.subtasks)]
        return dict(success=success, failure=False, reason=f"{self.task_name}_complete",
                    success_latched=success, success_frame_seconds=self.times[-1] if success else None,
                    score=completed, max_score=total, normalized_score=completed / total,
                    completed_steps=completed, total_steps=total, step_results=steps,
                    score_mode=LONG_HORIZON_REVISION, criteria_version=LONG_HORIZON_REVISION)


class CrossingChecker:
    handles_fall_detection = True

    def __init__(self, model, hold_seconds=0., position_tolerance=POSITION_TOLERANCE, max_speed=.05):
        self.ctx = Context(model, position_tolerance, max_speed)
        self.pelvis = model.body("pelvis").id
        self.obstacle = Shape(model, "randomized_block_mount")
        self.stand = Stand(self.ctx)
        self.feet = self.stand.feet
        points = self.obstacle.world(self.ctx.initial)
        xy = points[:, :2]
        _, axes = np.linalg.eigh(np.cov(xy.T))
        direction = axes[:, 0]
        if (xy.mean(0)-self.ctx.initial.xpos[self.pelvis, :2]) @ direction < 0:
            direction *= -1
        self.forward = np.r_[direction, 0.]
        self.lateral = np.cross([0., 0., 1.], self.forward)
        along, across = points @ self.forward, points @ self.lateral
        self.near, self.far = float(along.min()), float(along.max())
        self.left, self.right = float(across.min()), float(across.max())
        self.top = float(points[:, 2].max())
        self._success_result = None

    def evaluate(self, data, elapsed):
        if self._success_result is not None:
            return deepcopy(self._success_result)
        root_forward = float(data.xpos[self.pelvis] @ self.forward)
        root_lateral = float(data.xpos[self.pelvis] @ self.lateral)
        feet_beyond = [bool(foot.world(data).mean(0) @ self.forward >= self.far-self.ctx.tolerance)
                       for foot in self.feet]
        far_side = root_forward >= self.far-self.ctx.tolerance and all(feet_beyond)
        in_corridor = self.left-self.ctx.tolerance <= root_lateral <= self.right+self.ctx.tolerance
        matched = bool(far_side and in_corridor)
        result = dict(success=matched, failure=False, reason="obstacle_passed",
                      on_far_side=bool(far_side), in_obstacle_corridor=bool(in_corridor),
                      feet_on_far_side=feet_beyond, required_hold_seconds=0.,
                      require_sequence=False, require_foot_contact=False,
                      require_running_speed=False, require_stationary=False,
                      success_latched=matched, success_frame_seconds=float(elapsed) if matched else None,
                      criteria_version=CRITERIA_VERSION)
        if matched:
            self._success_result = deepcopy(result)
        return result


class KickChecker(GoalLineChecker):
    handles_fall_detection = True

    def __init__(self, model, **kwargs):
        kwargs.setdefault("position_tolerance", POSITION_TOLERANCE)
        kwargs['hold_seconds'] = 0.
        super().__init__(model, **kwargs)
        self.ctx = Context(model, kwargs['position_tolerance'], kwargs.get('max_speed', .05))
        points = Shape(model, "kick_football_goal").world(self.ctx.initial)
        local = ((points-self.ctx.initial.xpos[self.goal])
                 @ self.ctx.initial.xmat[self.goal].reshape(3, 3))
        self.back = float(local[:, 0].max())
        self._success_result = None

    def _fits(self, center):
        return bool(np.all(center[1:] >= self.low-self.tolerance)
                    and np.all(center[1:] <= self.high+self.tolerance))

    def evaluate(self, data, elapsed):
        if self._success_result is not None:
            return deepcopy(self._success_result)
        center = ((data.geom_xpos[self.ball]-data.xpos[self.goal])
                  @ data.xmat[self.goal].reshape(3, 3))
        inside = bool(self.line <= center[0] <= self.back+self.tolerance and self._fits(center))
        result = dict(success=inside, failure=False, reason="ball_in_goal", ball_inside_goal=inside,
                      within_goal_opening=self._fits(center), ball_goal_xyz=center.tolist(),
                      whole_ball_past_goal_line=bool(center[0]-self.radius >= self.line),
                      require_whole_ball=False, require_foot_contact=False, require_sequence=False,
                      success_latched=inside, success_frame_seconds=float(elapsed) if inside else None,
                      criteria_version=CRITERIA_VERSION)
        if inside:
            self._success_result = deepcopy(result)
        return result


def checker_for(task):
    name = source_task_id(task)
    source, task = task_source(name)
    if source == "sonic_0":
        class WithStepCounts(sonic0_checker(task)):
            def evaluate(self, data, elapsed):
                result = super().evaluate(data, elapsed)
                completed, total = result["completed_atomic_steps"], result["total_atomic_steps"]
                times = [stage["elapsed"] for stage in result["stage_history"]] + [self.complete_elapsed]
                steps = [dict(step=i + 1, **atom, elapsed=times[i] if atom["completed"] else None)
                         for i, atom in enumerate(result["atomic_steps"])]
                result.update(normalized_score=result["score"], score=completed, max_score=total,
                              completed_steps=completed, total_steps=total, step_results=steps)
                return result
        return WithStepCounts
    if source == "sonic_real":
        if name != "sonic_real_task1":
            raise ValueError(f"No goal for {name}")
        return type("SonicRealTask1", (SoncTaskChecker,), {"TASK": name, "task_name": name})
    if task not in SUPPORTED:
        raise ValueError(f"No SONIC 1.1 success definition for task{task}")
    base = (LongHorizonChecker if task in LONG_HORIZON else CrossingChecker if task in CROSSING else
            KickChecker if task in {51, 98} else SoncTaskChecker)
    return type(f"Sonc11Task{task}", (base,), {"TASK": task, "task_name": name})
