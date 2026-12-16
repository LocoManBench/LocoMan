"""Left-camera optical depth for the benchmark's NuRec scenes and RTX meshes."""
import gzip
from pathlib import Path
import zipfile

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit


def scene_to_camera(cam_xmat, cam_xpos, binding):
    """Transform GS-local metres to the current left optical frame (right, down, forward)."""
    # The camera pose in MuJoCo uses OpenGL axes. Use the same XYZ rotation as spawn_background.
    view = np.diag([1., -1., -1.]) @ cam_xmat.reshape(3, 3).T
    angles = binding.get("rotation_xyz_deg") or [0, 0, binding["gs_yaw_deg"]]
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    return np.column_stack((view @ rotation, view @ (binding["position_m"] - cam_xpos))).astype(np.float32)


def load_gaussians(path):
    """Decode positions, opacity and scaled principal axes from the release's FP16 NuRec data."""
    with zipfile.ZipFile(path) as archive, archive.open("scene.nurec") as compressed:
        with gzip.GzipFile(fileobj=compressed) as stream:
            package = msgpack.unpack(stream, raw=False)["nre_data"]
    layer = package["config"]["layers"]["gaussians"]
    expected = dict(precision=16, density_activation="sigmoid", scale_activation="exp",
                    rotation_activation="normalize")
    if any(layer.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unsupported NuRec Gaussian encoding in {path}")
    state = package["state_dict"]

    def array(key, width):
        name = ".gaussians_nodes.gaussians." + key
        values = np.frombuffer(state[name], dtype="<f2").reshape(state[name + ".shape"])
        if values.ndim != 2 or values.shape[1] != width:
            raise ValueError(f"Unexpected NuRec {key} shape {values.shape} in {path}")
        return values

    opacity = expit(array("densities", 1)[:, 0].astype(np.float32))
    active = opacity > 1. / 255.
    centers = np.column_stack((array("positions", 3)[active], opacity[active]))
    quats = array("rotations", 4)[active].astype(np.float32)
    rotations = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)
    scales = np.exp(array("scales", 3)[active].astype(np.float32))
    axes = rotations.transpose(0, 2, 1) * scales[:, :, None]
    if not len(centers) or not np.isfinite(centers).all() or not np.isfinite(axes).all():
        raise ValueError(f"Invalid NuRec Gaussians in {path}")
    return centers, np.ascontiguousarray(axes)


def compose_depth(background, foreground, view, x_rays, y_rays):
    """Resolve the GS floor and depth-test RTX surfaces in the same optical frame."""
    import cv2

    # The room's local Z=0 plane removes reflections below the floor. A pixel ray is
    # (x, y, 1), so the ray parameter is optical Z, not the Euclidean range.
    up = view[:, 2]
    height = -np.dot(up, view[:, 3])
    slope = up[0] * x_rays + up[1] * y_rays + up[2]
    floor = height / np.maximum(-slope, 1.e-6)
    supported = ((slope < 0) & (floor >= .01) & (floor < 100.)
                 & ((background <= 0) | (background * slope + height <= .015)))
    room = cv2.medianBlur(np.where(supported, floor, background), 3)
    # Preserve sharp robot/object edges. Allow 23 mm of noise at the GS surface.
    hit = np.isfinite(foreground) & (foreground >= .01) & (foreground <= 100.)
    visible = hit & ((room <= 0) | (foreground <= room + .023))
    full = np.where(visible, foreground, room)
    full[~np.isfinite(full) | (full < .01) | (full > 100.)] = 0.
    return full


class SceneDepth:
    """Load one background on the renderer GPU, only if a depth observation is requested."""

    def __init__(self, setup, device):
        self.asset = Path(setup["asset_root"]) / setup["binding"]["gs_asset"]
        self.device = device
        camera = setup["camera"]
        self.width, self.height = camera["width"], camera["height"]
        matrix = camera["intrinsic_matrix"]
        fx, fy, cx, cy = matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2]
        self.intrinsics = fx, fy, cx, cy
        self.x_rays = ((np.arange(self.width, dtype=np.float32) + .5 - cx) / fx)[None, :]
        self.y_rays = ((np.arange(self.height, dtype=np.float32) + .5 - cy) / fy)[:, None]
        self.rasterizer = None

    def render(self, view, foreground):
        if self.rasterizer is None:
            from .splat import OpacityDepth
            centers, axes = load_gaussians(self.asset)
            self.rasterizer = OpacityDepth(centers, axes, self.intrinsics, self.width, self.height, self.device)
        background = self.rasterizer.render(view)
        return compose_depth(background, foreground, view, self.x_rays, self.y_rays)
