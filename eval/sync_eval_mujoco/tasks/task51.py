"""Score once the whole ball passes through the goal mouth from the front."""
import mujoco
import numpy as np


class SuccessChecker:
    def __init__(self, model, hold_seconds=1., position_tolerance=.008, max_speed=.05):
        # A goal is an event: neither a stationary ball nor a hold is required.
        self.tolerance = position_tolerance
        self.ball = model.geom("football_football_collision").id
        self.goal = model.body("kick_football_goal").id
        if model.geom_type[self.ball] not in (mujoco.mjtGeom.mjGEOM_SPHERE,
                                               mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            raise ValueError("task51: expected a spherical or ellipsoidal ball")
        # Use the enclosing sphere of the almost spherical collision ellipsoid.
        self.radius = float(np.max(model.geom_size[self.ball]))
        left, right = sorted((model.geom("kick_football_left_post").id,
                              model.geom("kick_football_right_post").id),
                             key=lambda geom: model.geom_pos[geom, 1])
        bar = model.geom("kick_football_crossbar").id
        for geom in (left, right, bar):
            if (model.geom_bodyid[geom] != self.goal
                    or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CYLINDER):
                raise ValueError("task51: expected cylindrical posts and crossbar on the goal body")
        self.line = float((model.geom_pos[left, 0] + model.geom_pos[right, 0]) / 2)
        self.low = np.array([
            model.geom_pos[left, 1] + model.geom_size[left, 0],
            min(model.geom_pos[g, 2] - model.geom_size[g, 1] for g in (left, right)),
        ])
        self.high = np.array([
            model.geom_pos[right, 1] - model.geom_size[right, 0],
            model.geom_pos[bar, 2] - model.geom_size[bar, 0],
        ])
        self.previous = None
        self.previous_time = None
        self.entered_through_mouth = False
        self.scored = False
        self.crossing_time = None
        self.crossing_center = None

    def _fits(self, center):
        return bool(np.all(center[1:] - self.radius >= self.low - self.tolerance)
                    and np.all(center[1:] + self.radius <= self.high + self.tolerance))

    def evaluate(self, data, elapsed):
        center = ((data.geom_xpos[self.ball] - data.xpos[self.goal])
                  @ data.xmat[self.goal].reshape(3, 3))
        previous = self.previous
        if previous is not None and not self.scored:
            dx = center[0] - previous[0]

            def at_plane(x):
                fraction = float((x - previous[0]) / dx)
                return previous + fraction * (center - previous), fraction

            # Interpolate crossings between 50 Hz checks so fast kicks are not
            # missed. Starting behind the goal, going around it or dropping
            # down behind the crossbar cannot create a valid entry.
            if previous[0] <= self.line < center[0]:
                entry, _ = at_plane(self.line)
                self.entered_through_mouth = self._fits(entry)
            finish = self.line + self.radius
            if self.entered_through_mouth and previous[0] < finish <= center[0]:
                crossing, fraction = at_plane(finish)
                if self._fits(crossing):
                    self.scored = True
                    self.crossing_time = float(self.previous_time + fraction * (elapsed - self.previous_time))
                    self.crossing_center = crossing.tolist()
                else:
                    self.entered_through_mouth = False
            elif center[0] <= self.line or not self._fits(center):
                self.entered_through_mouth = False

        self.previous, self.previous_time = center.copy(), float(elapsed)
        return dict(success=self.scored, reason="ball_entered_goal",
                    goal_scored=self.scored, entered_through_mouth=self.entered_through_mouth,
                    within_goal_opening=self._fits(center),
                    whole_ball_past_goal_line=bool(center[0] - self.radius >= self.line),
                    ball_goal_xyz=center.tolist(), ball_radius_m=self.radius,
                    goal_line_x_m=self.line, goal_opening_yz_min=self.low.tolist(),
                    goal_opening_yz_max=self.high.tolist(),
                    goal_crossing_seconds=self.crossing_time,
                    goal_crossing_ball_xyz=self.crossing_center)
