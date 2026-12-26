"""Geometric recognition of semantic task states in a single frame.

These predicates describe raised, on, inside, open and closed. Contacts and
velocities are diagnostics, not gates. Task checkers latch the first matching
frame except persistent placement tasks, which use a short window ending
at the deadline. Shared PI05 predicates and their stricter behavior are unchanged.
"""
import mujoco
import numpy as np

from eval.sync_eval_mujoco.tasks._primitives import (
    AirborneThrow, AnyOf, AtStart, Joint, Lift, NotYet, Pedal, Placement,
    Pushed, Removed, Shape, contact,
)

CRITERIA_VERSION = "sonc11_semantic_frame_v2"
POSITION_TOLERANCE = .03
# Small recognition deadbands, not required motion amplitude/quality targets.
PICKUP_HEIGHT = .005
DRAWER_OPENING = .01


class RelaxedLift(Lift):
    def evaluate(self, data, elapsed):
        _, details = super().evaluate(data, elapsed)
        points = self.object.world(data)
        low, high = points.min(0), points.max(0)
        hands = data.geom_xpos[list(self.ctx.hands)]
        gap = np.maximum(np.maximum(low-hands, hands-high), 0.)
        distance = float(np.linalg.norm(gap, axis=1).min())
        held = details['hand_contact'] or distance <= .10
        raised = details['lift_m'] > PICKUP_HEIGHT
        return bool(raised and held), dict(details, raised=bool(raised), near_hand=bool(held),
                                          hand_distance_m=distance, required_lift_m=PICKUP_HEIGHT,
                                          require_contact=False, require_stationary=False)


class RelaxedPlacement(Placement):
    def evaluate(self, data, elapsed):
        _, details = super().evaluate(data, elapsed)
        region, tolerance = self.region, self.ctx.tolerance
        points = region.local(data, self.shape)
        low, high = points.min(0), points.max(0)
        center = (low+high)/2
        centered = bool(np.all(center[:2] @ region.normals.T <= region.offsets+tolerance))
        cavity = bool(getattr(region, 'cavity', False) or region.wall_geoms or region.top is not None)
        if cavity:
            if not hasattr(self, '_semantic_rim'):
                rim = getattr(region, 'rim_height', None)
                if rim is None and region.wall_geoms:
                    walls = Shape(self.ctx.model, geoms=region.wall_geoms)
                    rim = float(region.local(self.ctx.initial, walls)[:, 2].max())
                if region.top is not None:
                    rim = region.top if rim is None else min(rim, region.top)
                self._semantic_rim = region.height if rim is None else rim
            vertical = region.bottom_lower-tolerance <= low[2] <= self._semantic_rim+tolerance
            valid = centered and vertical
        else:
            # A supported overhang still looks "on the table". Use footprint
            # overlap, rather than requiring the whole object or its center in it.
            projection = points[:, :2] @ region.normals.T
            overlap = bool(np.all(projection.min(axis=0) <= region.offsets+tolerance))
            vertical = abs(low[2]-region.height) <= tolerance
            valid = overlap and vertical
        return bool(valid), dict(details, semantic_relation='inside' if cavity else 'on',
                                 center_inside=centered, at_target_surface=bool(vertical),
                                 require_support_contact=False, require_release=False,
                                 require_stationary=False, require_full_support_footprint=False)


class RelaxedJoint(Joint):
    def evaluate(self, data, elapsed):
        value = float(data.qpos[self.q])
        matched = abs(value) <= self.threshold if self.closed else value*self.direction >= self.threshold
        return bool(matched), dict(joint=self.name, position=value, threshold=self.threshold,
                                   at_target=bool(matched), semantic_state='closed' if self.closed else 'open',
                                   speed=float(abs(data.qvel[self.v])), require_contact=False,
                                   require_stationary=False)


class RelaxedPedal(Pedal):
    def evaluate(self, data, elapsed):
        # The visible result of pressing this pedal is an open lid. No exact
        # foot contact, pedal angle, simultaneous posture or prior trace is needed.
        lid = float(data.qpos[self.lid])
        opened = lid > np.deg2rad(5)
        return bool(opened), dict(lid_opened=bool(opened), lid_degrees=float(np.rad2deg(lid)),
                                  foot_contact=contact(data, self.geoms, self.ctx.feet),
                                  require_contact=False, require_sequence=False)


REPLACEMENTS = {Lift: RelaxedLift, Placement: RelaxedPlacement,
                Joint: RelaxedJoint, Pedal: RelaxedPedal}
PROCESS_ONLY = (AirborneThrow, AtStart, Pushed, Removed, NotYet)


def relax_definitions(final, stages):
    """Reuse catalog geometry while discarding procedural prerequisites.

    The long-horizon checker selects the predicates for each prompt subtask.
    """
    memo = {}

    def adapt(predicate):
        if id(predicate) in memo:
            return memo[id(predicate)]
        target = REPLACEMENTS.get(type(predicate))
        if target is None and not isinstance(predicate, AnyOf):
            return predicate
        cls = target or type(predicate)
        result = cls.__new__(cls)
        result.__dict__.update(predicate.__dict__)
        memo[id(predicate)] = result
        if isinstance(predicate, AnyOf):
            result.predicates = tuple(adapt(p) for p in predicate.predicates)
        elif isinstance(predicate, Joint):
            joint = predicate.ctx.model.joint(predicate.name).id
            slide = predicate.ctx.model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE
            result.threshold = (max(predicate.threshold, .03 if slide else np.deg2rad(15))
                                if predicate.closed else
                                min(predicate.threshold, DRAWER_OPENING if slide else np.deg2rad(5)))
        return result

    return ([adapt(p) for p in final if not isinstance(p, PROCESS_ONLY)],
            [[adapt(p) for p in stage if not isinstance(p, PROCESS_ONLY)] for stage in stages])
