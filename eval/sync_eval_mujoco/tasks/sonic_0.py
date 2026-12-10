"""SONIC 0 task outcomes and ordered physical events."""
import numpy as np

from ._geometry import StableCondition, relative_speeds
from ._primitives import (
    Context, Shape, Region, Placement, Lift, Joint, AnyOf, NotYet,
    contact, ids, planes, supporting_contact,
)

EVENT_TASKS = frozenset((3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19,
                         22, 24, 25, 26, 30, 33, 35, 36, 37, 38, 40, 45, 46, 47, 51))
ATOMIC_STEPS = {
    16: ("open_microwave", "close_microwave"),
    22: ("put_hourglass_in_bottom_drawer", "close_bottom_drawer"),
    25: ("open_upper_fridge", "put_bottle_in_fridge", "close_upper_fridge"),
    30: ("open_lower_fridge", "open_middle_drawer", "put_bottle_in_drawer",
         "close_middle_drawer", "close_lower_fridge"),
    33: ("open_top_drawer", "put_block_in_drawer", "close_top_drawer"),
    46: ("put_block_in_trash", "put_bottle_in_box"),
    47: ("put_cylinder_in_trash", "put_bottle_in_box"),
    51: ("lift_stool", "carry_stool"),
}
SCORING_REVISION = "sonic0_hourglass_drawer_outcome_20261210"


def scoring_revision(task):
    return SCORING_REVISION if task == 22 else "sonic0_prompt_semantic_20261112"


class MeshBinRegion(Region):
    """Interior of a hollow mesh bin, measured from its bottom collision vertices.

CoACD pieces can join walls and bottom. Project the lowest 6 cm to obtain
the cavity footprint. A 1 cm wall allowance excludes the exterior shell;
there is no extra full-object inset or bottom-contact requirement.
"""
    def __init__(self, ctx, body, pattern):
        m, d = ctx.model, ctx.initial
        shape = Shape(m, geoms=ids(m, "geom", pattern))
        self.supports = shape.geoms
        self.body = m.body(body).id
        self.rotation = d.xmat[self.body].reshape(3, 3).T.copy()
        self.origin = d.xpos[self.body].copy()
        points = shape.world(d) - self.origin
        zmin, zmax = points[:, 2].min(), points[:, 2].max()
        bottom = points[points[:, 2] <= zmin + .06]
        self.normals, self.offsets = planes(bottom[:, :2])
        self.offsets -= .01
        self.center = (bottom[:, :2].min(0) + bottom[:, :2].max(0)) / 2
        self.height, self.bottom_lower = float(zmin + .06), float(zmin)
        self.top = float(zmax - .02)
        self.rim = self.top
        self.floor = False
        self.wall_geoms = frozenset()
        floor = m.geom("floor").id
        # Some authored bins have their thin bottom below the ground plane.
        # Ground support is valid only inside the bin's inset footprint.
        if abs(float(self.origin[2] + zmin - d.geom_xpos[floor, 2])) < .015:
            self.supports = self.supports | {floor}


class ContainerRegion(Region):
    """Attach the cavity's opening height to its moving support body."""
    def __init__(self, model, initial, supports, *, rim_geoms=None, **kwargs):
        super().__init__(model, initial, supports, **kwargs)
        geoms = ids(model, "geom", rim_geoms) if rim_geoms else self.wall_geoms
        if geoms:
            points = Shape(model, geoms=geoms).world(initial) - self.origin
            self.rim = float(points[:, 2].max())
        elif self.top is not None:
            self.rim = self.top
        else:
            raise ValueError("A container needs measured walls, a rim, or a ceiling")


class JointEvent(Joint):
    """Opening is complete when the joint reaches its target, including a kick."""
    def evaluate(self, data, elapsed):
        _, details = super().evaluate(data, elapsed)
        return bool(details["at_target"] and details["within_limits"]), details


class PickupEvent(Lift):
    def __init__(self, ctx, body, minimum_lift=.02):
        super().__init__(ctx, body)
        self.minimum_lift = minimum_lift

    def evaluate(self, data, elapsed):
        ctx = self.ctx
        lift = float(self.object.world(data)[:, 2].min() - self.start_bottom)
        held = contact(data, self.object.geoms, ctx.robot - ctx.feet)
        # Contact with a forearm/torso while carrying is not environment support.
        environment = ctx.all_geoms - self.object.geoms - ctx.robot - self.allowed
        # A side brushing a table/cabinet is not support. Only load-bearing
        # contact below the object invalidates a lift.
        clear = not supporting_contact(data, self.object.geoms, environment,
                                       np.array([0., 0., 1.]), ctx.tolerance)
        return bool(held and clear and lift >= self.minimum_lift), dict(
            lift_m=lift, required_lift_m=self.minimum_lift,
            robot_holding_contact=held, clear_of_environment=clear)


class InsertionEvent(Placement):
    """The named object has entered the named cavity, even if still held.

Use the collision envelope's centre in XY, allowing handles/edges to overhang.
Its bottom must be inside the cavity vertically: hovering over the opening,
resting on its lid, passing through the floor, or a neighbouring surface fail.
The object need not be entirely below the rim (e.g. a bottle in a shallow box).
"""
    def evaluate(self, data, elapsed):
        points = self.region.local(data, self.object)
        tolerance = self.ctx.tolerance
        center = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        inside = bool(np.all(center @ self.region.normals.T <= self.region.offsets + tolerance))
        low, high = float(points[:, 2].min()), float(points[:, 2].max())
        above_bottom = low >= self.region.bottom_lower - tolerance
        entered = low < self.region.rim - .005
        # A real roof (cabinet/drawer top) differs from an open container rim.
        below_ceiling = (isinstance(self.region, MeshBinRegion) or self.region.top is None
                         or high <= self.region.top + tolerance)
        return bool(inside and above_bottom and entered and below_ceiling), dict(
            center_inside=inside, above_bin_bottom=above_bottom, entered_cavity=entered,
            below_ceiling=bool(below_ceiling), object_bottom_m=low, object_top_m=high,
            bin_bottom_m=self.region.bottom_lower, bin_rim_m=self.region.rim,
            object_body=self.ctx.model.body(self.object.body).name)


class SurfacePlacementEvent(Placement):
    """The hand truck supports the box, allowing overhang and ongoing motion."""
    def evaluate(self, data, elapsed):
        _, details = self.region.contains(data, self.object, self.ctx.tolerance)
        supported = supporting_contact(data, self.object.geoms, self.region.supports,
                                       self.region.frame(data)[1][:, 2], self.ctx.tolerance)
        # The authored board is tilted. Its highest vertex is not the surface
        # height under the box; actual upward contact identifies that surface.
        return bool(supported), dict(
            **details, supported=supported)


class JointTarget:
    def __init__(self, ctx, name, target, tolerance, max_speed=None):
        self.ctx, self.name, self.target, self.tolerance = ctx, name, target, tolerance
        self.max_speed = max_speed
        j = ctx.model.joint(name).id
        self.q = ctx.model.jnt_qposadr[j]
        self.v = ctx.model.jnt_dofadr[j]

    def evaluate(self, data, elapsed):
        q, speed = float(data.qpos[self.q]), abs(float(data.qvel[self.v]))
        ok = bool(abs(q - self.target) <= self.tolerance
                  and (self.max_speed is None or speed < self.max_speed))
        return ok, dict(joint=self.name, position=q, target=self.target,
                        tolerance=self.tolerance, speed=speed)


class Kick:
    def __init__(self, ctx):
        self.ctx, self.object = ctx, Shape(ctx.model, "green_grasp_cylinder_mount")
        self.start = ctx.initial.xpos[self.object.body].copy()
        pelvis = ctx.model.body("pelvis").id
        self.forward = ctx.initial.xmat[pelvis].reshape(3, 3)[:2, 0].copy()
        self.forward /= np.linalg.norm(self.forward)
        self.foot_seen = False

    def evaluate(self, data, elapsed):
        self.foot_seen |= contact(data, self.object.geoms, self.ctx.feet)
        shift = data.xpos[self.object.body, :2] - self.start[:2]
        forward = float(shift @ self.forward)
        lateral = float(abs(np.cross(self.forward, shift)))
        bottom = float(self.object.world(data)[:, 2].min())
        on_floor = contact(data, self.object.geoms, {self.ctx.model.geom("floor").id})
        released = not contact(data, self.object.geoms, self.ctx.robot)
        floor_z = float(data.geom_xpos[self.ctx.model.geom("floor").id, 2])
        near_floor = floor_z - self.ctx.tolerance <= bottom <= floor_z + .04
        ok = self.foot_seen and forward >= .05 and near_floor
        return bool(ok), dict(foot_contact_seen=self.foot_seen, forward_m=forward,
                              lateral_m=lateral, bottom_m=bottom, on_floor=on_floor, released=released)


class PushChair:
    def __init__(self, ctx):
        self.ctx, self.object = ctx, Shape(ctx.model, "office_chair002_mount")
        self.start = ctx.initial.xpos[self.object.body, :2].copy()
        self.desk = ctx.model.body("study_desk_mount").id
        self.target = ctx.initial.xpos[self.desk, :2].copy()
        self.distance = float(np.linalg.norm(self.target - self.start))
        self.direction = (self.target - self.start) / self.distance
        self.seen = False

    def evaluate(self, data, elapsed):
        self.seen |= contact(data, self.object.geoms, self.ctx.robot)
        current = data.xpos[self.object.body, :2]
        shift = current - self.start
        progress = self.distance - float(np.linalg.norm(current - data.xpos[self.desk, :2]))
        lateral = float(abs(np.cross(self.direction, shift)))
        upright = float(data.xmat[self.object.body].reshape(3, 3)[2, 2]) > .8
        speed, _ = relative_speeds(self.ctx.model, data, self.object.body, 0)
        required = min(.05, .1 * self.distance)
        return bool(self.seen and progress >= required), dict(
            robot_contact_seen=self.seen, progress_toward_desk_m=progress, required_progress_m=required,
            lateral_m=lateral, upright=upright, speed_m_s=speed)


class Carry:
    def __init__(self, ctx):
        self.ctx, self.object = ctx, Shape(ctx.model, "robocasa_stool013_mount")
        self.bottom = float(self.object.world(ctx.initial)[:, 2].min())
        self.pelvis = ctx.model.body("pelvis").id
        self.start_object = self.start_robot = None

    def evaluate(self, data, elapsed):
        held = contact(data, self.object.geoms, self.ctx.robot - self.ctx.feet)
        clear = not supporting_contact(data, self.object.geoms,
                                       self.ctx.all_geoms - self.object.geoms - self.ctx.robot,
                                       np.array([0., 0., 1.]), self.ctx.tolerance)
        lift = float(self.object.world(data)[:, 2].min() - self.bottom)
        lifted = held and clear and lift >= .02
        if lifted and self.start_object is None:
            self.start_object = data.xpos[self.object.body, :2].copy()
            self.start_robot = data.xpos[self.pelvis, :2].copy()
        moved = 0. if self.start_object is None else float(np.linalg.norm(data.xpos[self.object.body, :2] - self.start_object))
        walked = 0. if self.start_robot is None else float(np.linalg.norm(data.xpos[self.pelvis, :2] - self.start_robot))
        return bool(lifted and moved >= .05 and walked >= .05), dict(
            lift_m=lift, robot_holding_contact=held, clear_of_environment=clear,
            object_carried_m=moved, robot_travel_m=walked)


def build_task(task, ctx):
    m, d = ctx.model, ctx.initial

    def region(support, **kwargs):
        return ContainerRegion(m, d, support, **kwargs)

    def put(body, target):
        return InsertionEvent(ctx, body, target)

    def closed(joint, slide=False):
        return JointTarget(ctx, joint, 0., .025 if slide else np.deg2rad(10))

    def opened(joint, slide=False):
        return JointEvent(ctx, joint, .04 if slide else np.deg2rad(15))

    def trash():
        if task == 9:
            return MeshBinRegion(ctx, "task_obj_0_063_tabletrashbin_7_body", "task_obj_0_063_tabletrashbin_7_collision_*")
        if task in (10, 11, 37, 38):
            return MeshBinRegion(ctx, "step_trash_can_body", "step_trash_can_body_coacd_*_collision")
        if task == 12:
            return region("step_trash_can_bin_bottom_collision", walls=[
                f"step_trash_can_bin_{side}_collision" for side in ("front", "back", "left", "right")])
        return region("custom_step_trash_can_bin_bottom_collision", walls="custom_step_trash_can_bin_*_wall_collision")

    if task == 3:
        return [opened("infinigen_door_1013_door_hinge_left_0")], []
    if task == 5:
        return [Kick(ctx)], []
    if task in (6, 13):
        return [PickupEvent(ctx, "hollow_rect_box_mount" if task == 6 else "comasset_watering_can_dey3_mount")], []
    if task in (9, 10, 11, 12, 37, 38, 45):
        body = {9: "bottle_base2_mount", 10: "can_base0_mount", 11: "task_obj_0_001_bottle_8_body",
                12: "task_obj_0_001_bottle_13_body", 37: "task_obj_0_001_bottle_13_body",
                38: "task_obj_0_001_bottle_8_body", 45: "task_obj_0_001_bottle_13_body"}[task]
        return [put(body, trash())], []
    if task == 14:
        return [SurfacePlacementEvent(ctx, "rectangular_cargo_box_mount",
                    Region(m, d, "comasset_hand_truck_f8gm_hand_truck_top_board_collision"))], []
    if task in (15, 19):
        return [PushChair(ctx)], []
    if task == 16:
        joint = "microwave006_door_hinge"
        return [closed(joint)], [[opened(joint)]]
    if task == 17:
        return [JointTarget(ctx, "laptop001_display_hinge", -1.25, np.deg2rad(10))], []
    if task in (22, 24, 26):
        body = {22: "task_obj_0_045_sand_clock_1_body", 24: "task_obj_0_040_rack_0_body",
                26: "task_obj_0_024_scanner_2_body"}[task]
        inside = put(body, region("workbench07_lower_drawer_body_coacd_collision_02",
                                  rim_geoms="workbench07_lower_drawer_body_coacd_collision_*"))
        if task == 22:
            joint = "workbench07_lower_drawer_slide"
            # This slide opens toward negative q. The upper limit is fully closed.
            closed_q = float(m.jnt_range[m.joint(joint).id, 1])
            return [inside, JointTarget(ctx, joint, closed_q, .10)], [[inside]]
        return [inside], []
    if task == 25:
        bottle = AnyOf(*(put("task_obj_0_001_bottle_8_body", region(
            f"fridge001_cabinet_coacd_{i:02}_collision",
            ceiling="fridge001_cabinet_coacd_04_collision")) for i in (5, 6, 10, 13)))
        door = "fridge001_upper_door_hinge"
        return [closed(door)], [[opened(door)], [bottle, NotYet(closed(door))]]
    if task == 30:
        bottle = put("task_obj_0_001_bottle_8_body", region([
            "fridge001_middle_drawer_coacd_06_collision", "fridge001_middle_drawer_coacd_03_collision"],
            rim_geoms="fridge001_middle_drawer_coacd_*_collision"))
        door, drawer = "fridge001_lower_door_hinge", "fridge001_middle_drawer_slide"
        return [closed(door)], [
            [opened(door)], [opened(drawer, True)],
            [bottle, NotYet(closed(drawer, True))], [closed(drawer, True), NotYet(closed(door))]]
    if task == 33:
        target = region("drawer_upper_bottom_collision", walls=[f"drawer_upper_{s}_collision" for s in (
            "left_wall", "right_wall", "rear_panel", "front_inner_wall")], ceiling="drawer_cabinet_top_collision")
        block = put("drawer_top_red_cuboid_mount", target)
        joint = "drawer_upper_drawer_slide"
        return [closed(joint, True)], [[opened(joint, True)], [block, NotYet(closed(joint, True))]]
    if task in (35, 36):
        return [opened("fridge001_" + ("lower" if task == 35 else "upper") + "_door_hinge")], []
    if task == 40:
        return [put("can_base0_mount", region("scaled_flat_storage_box_plasticbox_flat_bottom_collision",
                    rim_geoms="scaled_flat_storage_box_plasticbox_wall_collision_*"))], []
    if task in (46, 47):
        first = put("source_red_cuboid_mount" if task == 46 else "source_green_cylinder_mount", trash())
        second = put("task_obj_0_001_bottle_13_body", region(
            "green_box_target_container_green_box_floor_collision", walls="green_box_target_container_green_box_wall_*_collision"))
        return [second], [[first, NotYet(second)]]
    if task == 51:
        return [Carry(ctx)], [[PickupEvent(ctx, "robocasa_stool013_mount")]]
    raise ValueError(f"No Sonic 0 goal definition: task{task}")


class TaskChecker:
    def __init__(self, model, hold_seconds=1., position_tolerance=.008, max_speed=.05):
        self.ctx = Context(model, position_tolerance, max_speed)
        self.final, self.stages = build_task(self.TASK, self.ctx)
        self.stage, self.history = 0, []
        # Retain the public arguments for runner compatibility. Prompts do not
        # ask for a settling interval, so every task records completion at once.
        self.hold = StableCondition(0.)
        self.stage_hold = StableCondition(0.)
        self.atomic_names = ATOMIC_STEPS.get(self.TASK, ("complete_task",))
        assert len(self.atomic_names) == len(self.stages) + 1
        self.complete = False
        self.complete_elapsed = None

    def evaluate(self, data, elapsed):
        stage_details = {}
        if self.stage < len(self.stages):
            results = [p.evaluate(data, elapsed) for p in self.stages[self.stage]]
            stage_details = {str(i): dict(valid=bool(ok), **v) for i, (ok, v) in enumerate(results)}
            done, _ = self.stage_hold.update(all(ok for ok, _ in results), elapsed)
            if done:
                self.history.append(dict(stage=self.stage + 1, name=self.atomic_names[self.stage], elapsed=elapsed))
                self.stage += 1
                self.stage_hold = StableCondition(self.stage_hold.seconds)
        results = [p.evaluate(data, elapsed) for p in self.final]
        success, stable = self.hold.update(self.stage == len(self.stages) and all(ok for ok, _ in results), elapsed)
        if success and not self.complete:
            self.complete, self.complete_elapsed = True, elapsed
        completed = self.stage + int(self.complete)
        return dict(success=self.complete, reason=f"sonic0_task{self.TASK}_complete", stable_seconds=stable,
                    required_hold_seconds=self.hold.seconds, completed_stages=self.stage,
                    required_stages=len(self.stages), stage_history=list(self.history), current_stage=stage_details,
                    scoring_revision=scoring_revision(self.TASK), score=completed / len(self.atomic_names),
                    completed_atomic_steps=completed, total_atomic_steps=len(self.atomic_names),
                    atomic_steps=[dict(name=name, completed=i < completed) for i, name in enumerate(self.atomic_names)],
                    completion_elapsed=self.complete_elapsed,
                    conditions={str(i): dict(valid=bool(ok), **v) for i, (ok, v) in enumerate(results)})


def checker_for(task):
    if task not in EVENT_TASKS:
        raise ValueError(f"Unknown SONIC 0 task: {task}")
    return type(f"Sonic0Task{task}SuccessChecker", (TaskChecker,), {"TASK": task})
