from concurrent.futures import ThreadPoolExecutor

import mujoco

from eval.sync_eval_mujoco.recording import save_model


def test_shared_snapshots_preserve_native_models(tmp_path, monkeypatch):
    xml = '<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    native = tmp_path / "native.mjb"
    mujoco.mj_saveModel(model, str(native), None)
    monkeypatch.setenv("LOCOMAN_MJB_CACHE", str(tmp_path / "cache"))

    def snapshot(index):
        path = tmp_path / f"episode_{index}.mjb"
        save_model(mujoco.MjModel.from_xml_string(xml), path)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(snapshot, range(4)))
    assert len({path.stat().st_ino for path in paths}) == 1
    assert paths[0].read_bytes() == native.read_bytes()
    assert mujoco.MjModel.from_binary_path(str(paths[0])).ngeom == model.ngeom

    model.opt.timestep *= 2
    changed = tmp_path / "changed.mjb"
    save_model(model, changed)
    assert changed.stat().st_ino != paths[0].stat().st_ino
    assert mujoco.MjModel.from_binary_path(str(changed)).opt.timestep == model.opt.timestep
