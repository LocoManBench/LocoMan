"""Camera alignment, NuRec decoding and depth compositing without starting Kit."""
import gzip
import zipfile

import msgpack
import numpy as np
import pytest

from eval.isaacsim.depth import compose_depth, load_gaussians, scene_to_camera
from eval.sync_eval_mujoco.render import depth_rgb, replay


def test_background_follows_left_eye_and_scene_transform():
    eye = np.array([3., 5., 1.])
    binding = dict(position_m=[1., 2., 0.], rotation_xyz_deg=[0, 0, 90])
    view = scene_to_camera(np.eye(3), eye, binding)
    # GS-local [4, -2, 0] is world [3, 6, 0], one metre below and one metre above image centre.
    np.testing.assert_allclose(view @ [4, -2, 0, 1], [0, -1, 1], atol=1.e-6)
    moved = scene_to_camera(np.eye(3), eye + [1, 0, 0], binding)
    np.testing.assert_allclose(moved @ [4, -2, 0, 1], [-1, -1, 1], atol=1.e-6)
    old = dict(position_m=binding["position_m"], gs_yaw_deg=90)
    np.testing.assert_allclose(scene_to_camera(np.eye(3), eye, old), view)


def test_floor_occlusion_and_invalid_depth():
    # Camera at height 1, looking horizontally. Upper rows see the room and lower rows see the floor.
    view = np.array([[1, 0, 0, 0], [0, 0, -1, 1], [0, 1, 0, 0]], np.float32)
    x = np.zeros((1, 7), np.float32)
    y = np.array([[-1., -1., -1., 0., .5, .5, .5]], np.float32).T
    room = np.full((7, 7), 3., np.float32)
    room[:3, :3] = 0
    room[4:, :3] = 0
    mesh = np.full_like(room, np.inf)
    mesh[1] = [0., .75, np.nan, 1., 4., 3.02, 3.03]
    mesh[5, 3:5] = [1.5, 3.]
    depth = compose_depth(room, mesh, view, x, y)
    assert depth.dtype == np.float32 and np.isfinite(depth).all()
    np.testing.assert_allclose(depth[1], [0., .75, 0., 1., 3., 3.02, 3.])
    np.testing.assert_allclose(depth[5], [2., 2., 2., 1.5, 2., 2., 2.])


def test_decode_nurec_opacity_and_axes(tmp_path):
    state = {}
    for key, array in dict(positions=[[1, 2, 3], [4, 5, 6]], densities=[[0], [-20]],
                           rotations=[[1, 0, 0, 0], [1, 0, 0, 0]], scales=[[0, 0, 0], [0, 0, 0]]).items():
        name = ".gaussians_nodes.gaussians." + key
        value = np.array(array, dtype="<f2")
        state[name] = value.tobytes()
        state[name + ".shape"] = value.shape
    layer = dict(precision=16, density_activation="sigmoid", scale_activation="exp", rotation_activation="normalize")
    package = dict(nre_data=dict(config=dict(layers=dict(gaussians=layer)), state_dict=state))
    path = tmp_path / "scene.usdz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scene.nurec", gzip.compress(msgpack.packb(package)))
    centers, axes = load_gaussians(path)
    np.testing.assert_allclose(centers, [[1., 2., 3., .5]])
    np.testing.assert_allclose(axes, np.eye(3)[None])


def test_depth_preview_has_fixed_scale_and_invalid_mask(tmp_path, monkeypatch):
    colors = depth_rgb(np.array([[0., np.inf, .1, .15, 6., 30.]], np.float32))[0]
    assert not colors[:2].any()
    np.testing.assert_array_equal(colors[2], colors[3])
    np.testing.assert_array_equal(colors[4], colors[5])
    assert colors[2, 0] > colors[2, 2] and colors[4, 2] > colors[4, 0]
    monkeypatch.delenv("LOCOMAN_GS_ROOT", raising=False)
    with pytest.raises(ValueError, match="requires Isaac Sim GS replay"):
        replay(tmp_path, depth_video=True)
