"""Collision geometry and contact helpers for task-relative success checks."""
import itertools

import mujoco
import numpy as np


def collision_geoms(model, body, *, descendants=False):
    bodies = {body}
    if descendants:
        for candidate in range(body + 1, model.nbody):
            if int(model.body_parentid[candidate]) in bodies:
                bodies.add(candidate)
    return frozenset(g for g in range(model.ngeom)
                     if int(model.geom_bodyid[g]) in bodies
                     and (model.geom_contype[g] or model.geom_conaffinity[g]))


def touching(data, first, second, distance=.002):
    return any(contact.dist <= distance and (
        (int(contact.geom1) in first and int(contact.geom2) in second)
        or (int(contact.geom2) in first and int(contact.geom1) in second))
        for contact in data.contact)


def relative_speeds(model, data, body, support):
    velocities = []
    for identifier in (body, support):
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, identifier, velocity, 0)
        velocities.append(velocity)
    difference = velocities[0] - velocities[1]
    return float(np.linalg.norm(difference[3:])), float(np.linalg.norm(difference[:3]))


class BodyShape:
    """Exact collision-mesh vertices, cached in a rigid body's local frame."""
    def __init__(self, model, name):
        self.body = model.body(name).id
        self.geoms = collision_geoms(model, self.body)
        vertices = []
        for geom in sorted(self.geoms):
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                points = np.array(list(itertools.product((-1., 1.), repeat=3))) * model.geom_size[geom]
            else:
                raise ValueError(f"Unsupported collision shape on {name}: {model.geom_type[geom]}")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            vertices.append(points @ rotation.reshape(3, 3).T + model.geom_pos[geom])
        if not vertices:
            raise ValueError(f"No collision geometry on {name}")
        self.vertices = np.concatenate(vertices)

    def world(self, data):
        return self.vertices @ data.xmat[self.body].reshape(3, 3).T + data.xpos[self.body]

    def in_body(self, data, body):
        return (self.world(data) - data.xpos[body]) @ data.xmat[body].reshape(3, 3)

    def in_geom(self, data, geom):
        return (self.world(data) - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)


def box_bounds(model, data, geom_name, body):
    """Bounds of an axis-aligned box in the requested task body's frame."""
    geom = model.geom(geom_name).id
    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError(f"Expected a box collision geom: {geom_name}")
    points = np.array(list(itertools.product((-1., 1.), repeat=3))) * model.geom_size[geom]
    world = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    return local.min(axis=0), local.max(axis=0)


class StableCondition:
    def __init__(self, seconds):
        self.seconds, self.since = seconds, None

    def update(self, valid, elapsed):
        self.since = (elapsed if self.since is None else self.since) if valid else None
        stable = 0. if self.since is None else max(0., elapsed - self.since)
        success = self.since is not None and stable + 1e-8 >= self.seconds
        return bool(success), float(stable)
