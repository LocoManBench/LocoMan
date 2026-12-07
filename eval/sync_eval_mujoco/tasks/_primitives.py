"""Task-relative collision, support and temporal predicates.

Regions are built from named collision surfaces, never visual meshes or object
centres. All calibration is stored relative to the support body, so moving or
rotating a drawer/container moves its scoring region too.
"""
import itertools
import fnmatch

import mujoco
import numpy as np

from ._geometry import StableCondition, collision_geoms, relative_speeds


def ids(model, kind, patterns):
    if isinstance(patterns, str):
        patterns = [patterns]
    count = getattr(model, "n" + kind)
    found = {i for pattern in patterns for i in range(count)
             if fnmatch.fnmatchcase(getattr(model, kind)(i).name or "", pattern)}
    if not found:
        raise ValueError(f"Missing {kind}: {patterns}")
    return frozenset(found)


def one(model, kind, pattern):
    found = ids(model, kind, pattern)
    if len(found) != 1:
        raise ValueError(f"Ambiguous {kind}: {pattern}: {sorted(found)}")
    return next(iter(found))


def contact(data, a, b):
    return any(c.efc_address >= 0 and c.dist <= .002 and
               ((int(c.geom1) in a and int(c.geom2) in b) or
                (int(c.geom2) in a and int(c.geom1) in b)) for c in data.contact)


def supporting_contact(data, objects, supports, up, tolerance):
    for c in data.contact:
        if c.efc_address < 0 or not -tolerance <= c.dist <= .002:
            continue
        direction = (1 if c.geom1 in supports and c.geom2 in objects else
                     -1 if c.geom2 in supports and c.geom1 in objects else 0)
        if direction and float(c.frame[:3] @ up) * direction >= .5:
            return True
    return False


def geom_vertices(model, g):
    kind, s = model.geom_type[g], model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[g]
        start = model.mesh_vertadr[mesh]
        return model.mesh_vert[start:start + model.mesh_vertnum[mesh]].copy()
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array(list(itertools.product((-1., 1.), repeat=3))) * s
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        # Circumscribed polygon: never under-estimate the collision footprint.
        a = np.arange(64) * (2 * np.pi / 64)
        xy = np.c_[np.cos(a), np.sin(a)] * s[0] / np.cos(np.pi / 64)
        return np.concatenate([np.c_[xy, np.full(64, z)] for z in (-s[1], s[1])])
    if kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        # A conservative bounding box is used only for curved primitive parts.
        size = (s if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else
                np.array([s[0], s[0], s[0] + (s[1] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)]))
        return np.array(list(itertools.product((-1., 1.), repeat=3))) * size
    raise ValueError(f"Unsupported collision geometry {model.geom(g).name}: {kind}")


class Shape:
    def __init__(self, model, body=None, geoms=None):
        self.body = one(model, "body", body) if body is not None else int(model.geom_bodyid[next(iter(geoms))])
        self.geoms = (collision_geoms(model, self.body, descendants=True)
                      if geoms is None else frozenset(geoms))
        if not self.geoms:
            raise ValueError(f"No collision geometry on {body}")
        self.vertices = {g: geom_vertices(model, g) for g in self.geoms}
        # A decomposed asset may contain thousands of hulls on one rigid body.
        # Transform the cached body-local cloud once per body, not once per geom
        # on every 50 Hz scoring tick. Articulated children remain separate.
        grouped = {}
        for g, vertices in self.vertices.items():
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
            body = int(model.geom_bodyid[g])
            grouped.setdefault(body, []).append(vertices @ rotation.reshape(3, 3).T + model.geom_pos[g])
        self.body_vertices = {body: np.concatenate(points) for body, points in grouped.items()}

    def world(self, data):
        return np.concatenate([v @ data.xmat[b].reshape(3, 3).T + data.xpos[b]
                               for b, v in self.body_vertices.items()])


def hull(points):
    """Counterclockwise 2-D convex hull, without another runtime dependency."""
    points = sorted(set(map(tuple, points)))
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    halves = []
    for sequence in (points, reversed(points)):
        half = []
        for p in sequence:
            while len(half) >= 2 and cross(half[-2], half[-1], p) <= 1e-12:
                half.pop()
            half.append(p)
        halves.append(half[:-1])
    result = np.asarray(halves[0] + halves[1])
    if len(result) < 3:
        raise ValueError("Degenerate target footprint")
    return result


def planes(points):
    polygon = hull(points)
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.c_[edges[:, 1], -edges[:, 0]]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return normals, np.sum(normals * polygon, axis=1)


class Region:
    def __init__(self, model, initial, supports, *, walls=(), ceiling=None,
                 inset=0., center_geoms=None, floor=False):
        self.supports = ids(model, "geom", supports)
        self.body = int(model.geom_bodyid[next(iter(self.supports))])
        if any(model.geom_bodyid[g] != self.body for g in self.supports):
            raise ValueError("Region support geoms must share one rigid body")
        self.floor = floor
        # Start with horizontal world axes, then attach that frame to the body.
        self.rotation = initial.xmat[self.body].reshape(3, 3).T.copy()
        self.origin = initial.xpos[self.body].copy()
        self.wall_geoms = ids(model, "geom", walls) if walls else frozenset()
        if floor:
            self.height = float(initial.geom_xpos[next(iter(self.supports)), 2])
            self.bottom_lower = self.height
            self.normals, self.offsets = np.empty((0, 2)), np.empty(0)
            self.center = np.zeros(2)
            self.top = None
            return
        support = Shape(model, geoms=self.supports).world(initial) - self.origin
        self.height = float(support[:, 2].max())
        self.bottom_lower = float(support[:, 2].min())
        # Imported convex floor meshes can have bevels or non-coplanar vertices.
        # Use their footprint; contact + bottom height still verify support.
        top_points = support
        self.normals, self.offsets = planes(top_points[:, :2])
        self.offsets -= inset
        self.center = (top_points[:, :2].min(0) + top_points[:, :2].max(0)) / 2
        if center_geoms:
            centers = Shape(model, geoms=ids(model, "geom", center_geoms)).world(initial) - self.origin
            self.center = (centers[:, :2].min(0) + centers[:, :2].max(0)) / 2
        for g in sorted(self.wall_geoms):
            points = Shape(model, geoms={g}).world(initial) - self.origin
            n, b = planes(points[:, :2])
            outside = n @ self.center - b
            index = int(np.argmax(outside))
            if outside[index] <= 1e-5:
                raise ValueError(f"Target centre lies inside wall {model.geom(g).name}")
            # Interior lies on the opposite side of this wall's inward face.
            self.normals = np.vstack([self.normals, -n[index]])
            self.offsets = np.r_[self.offsets, -b[index]]
        self.top = None
        if ceiling:
            self.top = float((Shape(model, geoms=ids(model, "geom", ceiling)).world(initial)
                              - self.origin)[:, 2].min())
        if np.any(self.normals @ self.center > self.offsets + 1e-6):
            raise ValueError("Empty or inconsistent target cavity")

    def frame(self, data):
        return data.xpos[self.body], data.xmat[self.body].reshape(3, 3) @ self.rotation

    def local(self, data, shape):
        origin, rotation = self.frame(data)
        return (shape.world(data) - origin) @ rotation

    def contains(self, data, shape, tolerance, *, require_bottom=True):
        points = self.local(data, shape)
        low, high = points.min(0), points.max(0)
        xy = bool(np.all(points[:, :2] @ self.normals.T <= self.offsets + tolerance))
        height = bool(self.bottom_lower - tolerance <= low[2] <= self.height + tolerance if require_bottom
                      else low[2] >= self.height - tolerance)
        ceiling = self.top is None or high[2] <= self.top + tolerance
        upright = self.frame(data)[1][2, 2] > .85
        return bool(xy and height and ceiling and upright), dict(
            footprint_inside=xy, bottom_gap_m=float(low[2] - self.height),
            below_ceiling=bool(ceiling), target_upright=bool(upright))


class Placement:
    def __init__(self, ctx, body, region, *, insertion_geoms=None, release=True):
        self.ctx, self.region, self.release = ctx, region, release
        self.object = Shape(ctx.model, body)
        self.shape = (Shape(ctx.model, geoms=ids(ctx.model, "geom", insertion_geoms))
                      if insertion_geoms else self.object)

    def evaluate(self, data, elapsed):
        ctx = self.ctx
        inside, details = self.region.contains(data, self.shape, ctx.tolerance)
        supported = supporting_contact(data, self.object.geoms, self.region.supports,
                                       self.region.frame(data)[1][:, 2], ctx.tolerance)
        released = not contact(data, self.object.geoms, ctx.robot)
        speed, angular = relative_speeds(ctx.model, data, self.object.body, self.region.body)
        valid = inside and supported and (released or not self.release) and speed < ctx.max_speed and angular < .5
        return bool(valid), dict(**details, supported=supported, released=released,
                                 speed_m_s=speed, angular_speed_rad_s=angular,
                                 object_body=ctx.model.body(self.object.body).name,
                                 support_geoms=[ctx.model.geom(g).name for g in sorted(self.region.supports)])


class Lift:
    def __init__(self, ctx, body, *, allowed_load=()):
        self.ctx, self.object = ctx, Shape(ctx.model, body)
        self.start_bottom = float(self.object.world(ctx.initial)[:, 2].min())
        self.allowed = set().union(*(Shape(ctx.model, b).geoms for b in allowed_load))

    def evaluate(self, data, elapsed):
        ctx = self.ctx
        lift = float(self.object.world(data)[:, 2].min() - self.start_bottom)
        held = contact(data, self.object.geoms, ctx.hands)
        other = ctx.all_geoms - self.object.geoms - ctx.hands - self.allowed
        clear = not contact(data, self.object.geoms, other)
        speed, angular = relative_speeds(ctx.model, data, self.object.body, 0)
        valid = held and clear and lift >= .10 and speed < ctx.max_speed and angular < .5
        return bool(valid), dict(lift_m=lift, required_lift_m=.10, hand_contact=held,
                                 clear_of_environment=clear, speed_m_s=speed)


class Joint:
    def __init__(self, ctx, name, threshold, *, closed=False, hand=False):
        self.ctx, self.name, self.threshold, self.closed, self.hand = ctx, name, threshold, closed, hand
        j = ctx.model.joint(name).id
        self.q, self.v = int(ctx.model.jnt_qposadr[j]), int(ctx.model.jnt_dofadr[j])
        self.low, self.high = map(float, ctx.model.jnt_range[j])
        self.direction = -1 if self.low < 0 and self.high <= 0 else 1
        self.geoms = collision_geoms(ctx.model, int(ctx.model.jnt_bodyid[j]), descendants=True)

    def evaluate(self, data, elapsed):
        value = float(data.qpos[self.q])
        speed = float(abs(data.qvel[self.v]))
        at_target = abs(value) <= self.threshold if self.closed else value * self.direction >= self.threshold
        limits = self.low - self.ctx.tolerance <= value <= self.high + self.ctx.tolerance
        held = contact(data, self.geoms, self.ctx.hands)
        return bool(at_target and limits and speed < self.ctx.max_speed and (held or not self.hand)), dict(
            joint=self.name, position=value, threshold=self.threshold,
            at_target=bool(at_target), within_limits=bool(limits), speed=speed, hand_contact=held)


class AnyOf:
    def __init__(self, *predicates):
        self.predicates = predicates

    def evaluate(self, data, elapsed):
        results = [p.evaluate(data, elapsed) for p in self.predicates]
        return any(ok for ok, _ in results), {str(i): dict(valid=ok, **d) for i, (ok, d) in enumerate(results)}


class NotYet:
    """A later goal must not already be completed at the preceding stage."""
    def __init__(self, predicate):
        self.predicate = predicate

    def evaluate(self, data, elapsed):
        valid, details = self.predicate.evaluate(data, elapsed)
        return not valid, dict(later_goal_already_complete=valid, details=details)


class Pedal:
    def __init__(self, ctx, prefix):
        self.ctx = ctx
        self.lid = int(ctx.model.jnt_qposadr[ctx.model.joint(prefix + "lid_hinge_joint").id])
        self.pedal = int(ctx.model.jnt_qposadr[ctx.model.joint(prefix + "pedal_hinge_joint").id])
        self.geoms = collision_geoms(ctx.model, ctx.model.body(prefix + "pedal").id, descendants=True)
        self.mount = ctx.model.body(prefix + "mount").id
        self.rotation = ctx.initial.xmat[self.mount].reshape(3, 3).T.copy()
        self.pressed = self.opened = False

    def evaluate(self, data, elapsed):
        foot = contact(data, self.geoms, self.ctx.feet)
        upright = (data.xmat[self.mount].reshape(3, 3) @ self.rotation)[2, 2] > .85
        press, lid = -float(data.qpos[self.pedal]), float(data.qpos[self.lid])
        self.pressed |= bool(foot and upright and press >= np.deg2rad(1))
        self.opened |= bool(self.pressed and upright and lid >= np.deg2rad(20))
        return self.opened, dict(foot_contact=foot, pedal_press_seen=self.pressed,
                                 lid_opened=self.opened, lid_degrees=float(np.rad2deg(lid)))


class AirborneThrow:
    """Require hand possession, followed by a measurable unsupported flight."""
    def __init__(self, ctx, body, target):
        self.ctx, self.object, self.target = ctx, Shape(ctx.model, body), target
        self.held = self.thrown = False
        self.since = self.release_pos = None

    def evaluate(self, data, elapsed):
        ctx = self.ctx
        held = contact(data, self.object.geoms, ctx.hands)
        self.held |= held
        clear = not contact(data, self.object.geoms, ctx.all_geoms - self.object.geoms)
        pos = data.xpos[self.object.body].copy()
        # Release must occur outside the bin; dropping directly inside is not a throw.
        in_target, _ = self.target.contains(data, self.object, ctx.tolerance, require_bottom=False)
        if self.held and clear and not self.thrown:
            if self.since is None and not in_target:
                self.since, self.release_pos = elapsed, pos
            if self.since is not None and elapsed - self.since >= .08 and np.linalg.norm(pos[:2] - self.release_pos[:2]) >= .10:
                self.thrown = True
        else:
            self.since = None
        return self.thrown, dict(hand_possession_seen=self.held, thrown=self.thrown)


class Context:
    def __init__(self, model, tolerance, max_speed):
        self.model, self.tolerance, self.max_speed = model, tolerance, max_speed
        self.initial = mujoco.MjData(model)
        mujoco.mj_forward(model, self.initial)
        self.robot = collision_geoms(model, model.body("pelvis").id, descendants=True)
        self.hands = frozenset().union(*(collision_geoms(model, model.body(side + "_wrist_yaw_link").id,
                                                        descendants=True) for side in ("left", "right")))
        self.feet = frozenset().union(*(collision_geoms(model, model.body(side + "_ankle_pitch_link").id,
                                                       descendants=True) for side in ("left", "right")))
        self.all_geoms = frozenset(range(model.ngeom))


class AtStart:
    def __init__(self, ctx, body):
        self.object = Shape(ctx.model, body)
        self.position = ctx.initial.xpos[self.object.body].copy()

    def evaluate(self, data, elapsed):
        distance = float(np.linalg.norm(data.xpos[self.object.body] - self.position))
        return distance <= .03, dict(distance_from_start_m=distance)


class Removed:
    def __init__(self, ctx, body, region):
        self.ctx, self.object, self.region = ctx, Shape(ctx.model, body), region

    def evaluate(self, data, elapsed):
        points = self.region.local(data, self.object)
        # The entire object must clear at least one side of the cabinet.
        outside = bool(np.any(np.min(points[:, :2] @ self.region.normals.T,
                                     axis=0) > self.region.offsets + .02))
        held = contact(data, self.object.geoms, self.ctx.hands)
        return outside and held, dict(outside_cabinet=outside, hand_contact=held)


class Pushed:
    def __init__(self, ctx, body):
        self.ctx, self.object = ctx, Shape(ctx.model, body)
        self.start = ctx.initial.xpos[self.object.body].copy()
        self.seen = False

    def evaluate(self, data, elapsed):
        self.seen |= contact(data, self.object.geoms, self.ctx.hands)
        distance = float(np.linalg.norm(data.xpos[self.object.body, :2] - self.start[:2]))
        return self.seen and distance >= .10, dict(hand_contact_seen=self.seen, displacement_m=distance)


class TaskChecker:
    def __init__(self, model, hold_seconds=1., position_tolerance=.008, max_speed=.05):
        from ._catalog import build_task
        self.ctx = Context(model, position_tolerance, max_speed)
        self.final, self.stages = build_task(self.TASK, self.ctx)
        self.stage = 0
        self.hold = StableCondition(0. if self.TASK in (58, 62, 63, 64) else hold_seconds)
        self.stage_hold = StableCondition(min(.12, hold_seconds))
        self.history = []

    def evaluate(self, data, elapsed):
        stage_details = {}
        # Evaluate just the current stage: later events cannot be credited early.
        if self.stage < len(self.stages):
            outcomes = [p.evaluate(data, elapsed) for p in self.stages[self.stage]]
            stage_details = {str(i): dict(valid=ok, **d) for i, (ok, d) in enumerate(outcomes)}
            done, _ = self.stage_hold.update(all(ok for ok, _ in outcomes), elapsed)
            if done:
                self.history.append(dict(stage=self.stage + 1, elapsed=elapsed))
                self.stage += 1
                self.stage_hold = StableCondition(self.stage_hold.seconds)
        outcomes = [p.evaluate(data, elapsed) for p in self.final]
        valid = self.stage == len(self.stages) and all(ok for ok, _ in outcomes)
        success, stable = self.hold.update(valid, elapsed)
        return dict(success=success, reason=f"task{self.TASK}_complete",
                    completed_stages=self.stage, required_stages=len(self.stages),
                    stage_history=list(self.history), current_stage=stage_details,
                    conditions={str(i): dict(valid=ok, **d) for i, (ok, d) in enumerate(outcomes)},
                    stable_seconds=stable, required_hold_seconds=self.hold.seconds)


def checker_for(task):
    return type(f"Task{task}SuccessChecker", (TaskChecker,), {"TASK": task})
