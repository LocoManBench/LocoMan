"""Measure support planes and cavity interiors of substituted collision meshes.

Only the named target assembly is ray-tested. The resulting region is attached
to that body's frame for geometric recognition of on/inside states every tick.
"""
import mujoco
import numpy as np

from eval.sync_eval_mujoco.tasks._primitives import Region, Shape, planes


def ray_distance(model, data, geoms, origin, direction):
    distances = []
    for g in geoms:
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            distance = mujoco.mj_rayMesh(model, data, g, origin, direction)
        else:
            distance = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g],
                                          origin, direction, int(model.geom_type[g]))
        if distance >= 0:
            distances.append(float(distance))
    return min(distances) if distances else None


class AssetRegion(Region):
    def __init__(self, model, initial, body, *, cavity=False):
        shape = Shape(model, body)
        self.body, self.supports = shape.body, shape.geoms
        self.cavity = cavity
        self.floor, self.top = False, None
        self.rotation = initial.xmat[self.body].reshape(3, 3).T.copy()
        self.origin = initial.xpos[self.body].copy()
        points = shape.world(initial)
        low, high = points.min(0), points.max(0)
        self.rim_height = float(high[2]-self.origin[2]) if cavity else None
        center = (low+high)/2
        origin = np.r_[center[:2], high[2]+.05]
        distance = ray_distance(model, initial, self.supports, origin, np.array([0., 0., -1.]))
        if distance is None:
            raise ValueError(f"No central support surface in {body}")
        surface = origin[2]-distance
        self.height = self.bottom_lower = float(surface-self.origin[2])
        if cavity:
            depth = high[2]-surface
            if depth < .025:
                raise ValueError(f"No open cavity in {body}: depth={depth}")
            # Use the lower interior cross section, above the floor and below
            # rim/handles. Taking the convex hull of first wall hits gives an
            # inscribed footprint, rather than the outer box including walls.
            origin[2] = surface+min(.025,depth*.4)
            boundary = []
            for angle in np.arange(96)*(2*np.pi/96):
                direction = np.array([np.cos(angle), np.sin(angle), 0.])
                distance = ray_distance(model, initial, self.supports, origin, direction)
                if distance is None or distance <= .005:
                    raise ValueError(f"Unbounded or obstructed cavity in {body} at {angle}")
                boundary.append(origin[:2]+direction[:2]*distance)
            footprint = np.asarray(boundary)-self.origin[:2]
        else:
            # Restrict footprint to the tabletop band, excluding legs/bases.
            footprint = points[np.abs(points[:,2]-surface) <= .008, :2]-self.origin[:2]
            if len(footprint) < 3:
                raise ValueError(f"No tabletop footprint on {body}")
        self.normals, self.offsets = planes(footprint)
        self.center = center[:2]-self.origin[:2]
        self.wall_geoms = frozenset()
        if np.any(self.normals@self.center > self.offsets+1e-6):
            raise ValueError(f"Empty interior/support footprint in {body}")
