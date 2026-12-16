"""Build one visual-only benchmark stage. Import after Kit has started."""
import math
from pathlib import Path

import carb
import omni.kit.app
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors import Camera, CameraCfg

from .materials import MATERIAL_TINT_VERSION, install_mjcf_material_fixes
from .mjcf import GROUND, visual_mjcf


ROOT = "/World/envs/env_0"
LEFT, RIGHT = "head_camera_left", "head_camera_right"
DEPTH = "distance_to_image_plane"
DOME = "/World/SharedDomeLight"
BACKGROUND = "/World/SharedGS"


def spawn_background(stage, assets, binding):
    rotation = binding.get("rotation_xyz_deg", [0, 0, binding["gs_yaw_deg"]])
    orientation = Gf.Rotation(Gf.Vec3d(1, 0, 0), rotation[0])
    orientation *= Gf.Rotation(Gf.Vec3d(0, 1, 0), rotation[1])
    orientation *= Gf.Rotation(Gf.Vec3d(0, 0, 1), rotation[2])
    q = orientation.GetQuat()
    gs = sim_utils.UsdFileCfg(usd_path=str(assets / binding["gs_asset"]))
    gs.func(BACKGROUND, gs, translation=tuple(binding["position_m"]),
            orientation=(q.GetReal(), *q.GetImaginary()))
    fields = volumes = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(BACKGROUND)):
        if prim.GetAttribute("omni:nurec:isNuRecVolume").Get():
            volumes += 1
        attr = prim.GetAttribute("omni:nurec:exposure")
        if not attr and prim.GetAttribute("fieldRole").Get() == "emissiveColor":
            attr = prim.CreateAttribute("omni:nurec:exposure", Sdf.ValueTypeNames.Float, custom=True)
        if attr:
            attr.Set(binding["gs_exposure_ev"])
            fields += 1
    if volumes != 1 or not fields:
        raise ValueError(f"Expected one NuRec volume with emissive fields in {gs.usd_path}")

    light = sim_utils.DomeLightCfg(intensity=binding["dome_intensity"], color=(1., 1., 1.),
                                  texture_file=str(assets / binding["environment_hdr"]))
    light.func(DOME, light)
    prim = stage.GetPrimAtPath(DOME)
    dome = UsdLux.DomeLight(prim)
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateEnableColorTemperatureAttr(False)
    prim.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    # Align the panorama pole to +Z before applying the scene yaw.
    transform = UsdGeom.Xformable(prim)
    transform.ClearXformOpOrder()
    tilt = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
    yaw = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), rotation[2]))
    transform.AddTransformOp(opSuffix="sceneProbe").Set(tilt * yaw)


def robot_palette(stage):
    """Reproduce the G1 materials used to render the training videos."""
    palette = {
        "silver": ((0.75, 0.75, 0.76), 0.75, 1.0),
        "dark": ((0.05, 0.06, 0.05), 0.58, 0.42),
        "logo": ((0.498, 0.498, 0.498), 0.55, 0.0),
    }
    materials = {}
    for name, (color, roughness, metallic) in palette.items():
        path = f"{ROOT}/RobotLooks/G1_{name.title()}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    dark = {"left_hip_pitch_link", "right_hip_pitch_link", "left_ankle_roll_link", "right_ankle_roll_link",
            "waist_yaw_link", "head_link"}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROOT + "/Robot")):
        if prim.IsA(UsdGeom.Mesh) and prim.GetName() == "visuals":
            link = prim.GetParent().GetName()
            key = "logo" if link == "logo_link" else "dark" if link in dark or "_hand_" in link else "silver"
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key])


def create_cameras(stage, camera, baseline):
    """Use two standard RTX products. Both eyes share the calibrated torso orientation."""
    torso, = [p for p in Usd.PrimRange(stage.GetPrimAtPath(ROOT + "/Robot"))
              if p.GetName() == camera["parent_body"] and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    width, height = camera["width"], camera["height"]
    matrix = camera["intrinsic_matrix"]
    fx, fy = matrix[0][0], matrix[1][1]
    if (fx != fy or matrix[0][2] != width / 2 or matrix[1][2] != height / 2
            or (width, height) != (672, 376)):
        raise ValueError("Expected the calibrated centered 672x376 pinhole camera")
    cameras = {}
    for name in (LEFT, RIGHT):
        position = list(camera["position_in_parent_m"])
        if name == RIGHT:
            position[1] -= baseline
        path = f"{torso.GetPath()}/{name}"
        cfg = sim_utils.PinholeCameraCfg(focal_length=24., horizontal_aperture=24. * width / fx,
                                         vertical_aperture=24. * height / fy, clipping_range=(.01, 100.))
        cfg.func(path, cfg, translation=tuple(position), orientation=tuple(camera["quaternion_wxyz_in_parent"]))
        stage.GetPrimAtPath(path).CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set("env_0")
        cameras[name] = Camera(CameraCfg(
            prim_path=path, update_period=0., height=height, width=width, spawn=None,
            data_types=["rgb", DEPTH] if name == LEFT else ["rgb"], update_latest_camera_pose=False))
    return cameras


def spawn_task(stage, setup, directory):
    xml = visual_mjcf(setup["xml"], directory)
    cfg = sim_utils.MjcfFileCfg(asset_path=str(xml), usd_dir=str(directory / "usd"), fix_base=False,
                                make_instanceable=False, import_sites=False, import_inertia_tensor=True,
                                self_collision=False)
    cfg.func(ROOT + "/Task", cfg)
    # Only MuJoCo owns the task transforms, including nested joints.
    task = stage.GetPrimAtPath(ROOT + "/Task")
    for prim in list(Usd.PrimRange(task)):
        if prim.IsA(UsdPhysics.Joint) or (prim.GetName().lower() in GROUND and
                                        (prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Xform))):
            prim.SetActive(False)
            continue
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.ArticulationRootAPI):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
    # The importer may wrap a body in a same-named Xform. Use its deepest match.
    prims = {}
    for prim in Usd.PrimRange(task):
        name = prim.GetName()
        if name not in prims or prim.GetPath().pathElementCount > prims[name].GetPath().pathElementCount:
            prims[name] = prim
    return [prims[Tf.MakeValidIdentifier(name)] for name in setup["body_names"]]


def set_world_pose(prim, position, quaternion):
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
    world = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(*quaternion)), Gf.Vec3d(*position))
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(world * parent.GetInverse())


def build_scene(device, directory, setup):
    install_mjcf_material_fixes()
    binding = setup["binding"]
    assets = Path(setup["asset_root"])
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/60, device=device, gravity=(0., 0., 0.)))
    stage = sim.stage
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    prims = spawn_task(stage, setup, directory)
    spawn_background(stage, assets, binding)
    robot = Articulation(ArticulationCfg(
        prim_path=ROOT + "/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(assets / binding.get("robot", "ours_g1.usd"))),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., 0.)), actuators={}))
    robot_palette(stage)
    UsdGeom.PrimvarsAPI(root).CreatePrimvar(
        "omni:scenePartition", Sdf.ValueTypeNames.Token, UsdGeom.Tokens.constant).Set("env_0")
    cameras = create_cameras(stage, setup["camera"], binding.get("stereo_baseline_m", .12))
    sim.reset()
    ids = [robot.joint_names.index(name) for name in setup["joint_names"]]
    if len(set(ids)) != 43:
        raise ValueError("Incomplete G1 joint mapping")
    settings = carb.settings.get_settings()
    for key, value in {
        "/rtx/rendermode": "RaytracedLighting", "/rtx/post/histogram/enabled": False,
        "/rtx/post/tonemap/op": 2, "/rtx/post/registeredCompositing/invertToneMap": True,
        "/rtx/post/registeredCompositing/invertColorCorrection": True,
        "/rtx/matteObject/enabled": False, "/rtx/post/matteObject/enableShadowCatcher": False,
    }.items():
        settings.set(key, value)
    return dict(sim=sim, robot=robot, cameras=cameras, prims=prims, set_pose=set_world_pose,
                joint_ids=torch.tensor(ids, device=device, dtype=torch.long))


def scene_info(scene, setup):
    stage = scene["sim"].stage
    binding = setup["binding"]
    dome = UsdLux.DomeLight(stage.GetPrimAtPath(DOME))
    settings = carb.settings.get_settings()
    modes = {stage.GetPrimAtPath(camera.render_product_paths[0]).GetAttribute("omni:rtx:rendermode").Get()
             for camera in scene["cameras"].values()}
    if (len(modes) != 1 or not modes <= {"RaytracedLighting", "RealTimePathTracing"}
            or settings.get("/rtx/post/histogram/enabled") is not False or settings.get("/rtx/post/tonemap/op") != 2
            or list(dome.GetColorAttr().Get()) != [1., 1., 1.]
            or not math.isclose(dome.GetIntensityAttr().Get(), binding["dome_intensity"], rel_tol=1e-6)
            or Path(dome.GetTextureFileAttr().Get().path).resolve() != (Path(setup["asset_root"]) / binding["environment_hdr"]).resolve()):
        raise RuntimeError(f"Unexpected RTX mode or dome settings for {binding['scene_id']}: {modes}")
    return dict(kit_version=omni.kit.app.get_app().get_build_version(), material_tint_version=MATERIAL_TINT_VERSION,
                renderer=modes.pop(), task_bodies=setup["body_names"], warmup_frames=64, tonemap_op=2,
                auto_exposure=False, material_jitter=False, image_postprocess=False,
                rgb_cameras=[LEFT, RIGHT], depth_camera=LEFT, depth_type=DEPTH, depth_unit="m", invalid_depth=0.,
                depth_method="3DGS opacity depth + scene floor + Isaac Sim RTX foreground")
