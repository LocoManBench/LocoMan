from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from eval.sync_eval_mujoco.render import Camera


@pytest.mark.parametrize("extent", [2, 21])
def test_legacy_model_replay_uses_metric_clipping_and_eye_aligned_light(monkeypatch, extent):
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <statistic extent="{extent}"/>
          <worldbody><body pos="0.2 -0.3 1">
            <freejoint/><geom size="0.1"/>
            <camera name="head_camera_left" pos="0.06 0.06 0.45" euler="30 0 0"/>
          </body></worldbody>
        </mujoco>""")
    # Exercise MuJoCo's real scene and lights without an OpenGL context.
    scene = mujoco.MjvScene(model, maxgeom=10)
    free = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, free)
    renderer = Mock(scene=scene)
    renderer.update_scene.side_effect = lambda data: mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, free, mujoco.mjtCatBit.mjCAT_ALL, scene)
    monkeypatch.setattr(mujoco, "Renderer", lambda *args, **kwargs: renderer)

    camera = Camera(model)
    assert model.vis.map.znear * extent == pytest.approx(.025)
    assert model.vis.map.zfar * extent == pytest.approx(100.)
    data = mujoco.MjData(model)
    # With no saved sensor size the focal length comes from the original MJB's fovy.
    focal = camera.height / (2 * np.tan(np.deg2rad(model.cam_fovy[0]) / 2))
    near = np.float32(.025)
    for yaw in (0., 1.1):
        data.qpos[3:7] = (np.cos(yaw / 2), 0., 0., np.sin(yaw / 2))
        mujoco.mj_forward(model, data)
        camera.render(data)
        position = data.cam_xpos[0]
        rotation = data.cam_xmat[0].reshape(3, 3)
        assert scene.stereo == mujoco.mjtStereo.mjSTEREO_NONE
        for eye in scene.camera:
            np.testing.assert_allclose(eye.pos, position, atol=1e-7)
            np.testing.assert_allclose(eye.forward, -rotation[:, 2], atol=1e-7)
            np.testing.assert_allclose(eye.up, rotation[:, 1], atol=1e-7)
            assert (eye.frustum_near, eye.frustum_far) == (near, 100.)
            assert eye.frustum_center == pytest.approx(-.5 * near / focal)
            assert eye.frustum_top == pytest.approx(188.5 * near / focal)
            assert eye.frustum_bottom == pytest.approx(-187.5 * near / focal)
        light, = [light for light in scene.lights[:scene.nlight] if light.headlight]
        np.testing.assert_allclose(light.pos, position, atol=1e-6)
        np.testing.assert_allclose(light.dir, -rotation[:, 2], atol=1e-6)
