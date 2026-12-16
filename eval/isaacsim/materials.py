"""Preserve MJCF colors and live material bindings during USD conversion.

The Sim 6 converter leaves its linearized material color only in the diffuse
texture's missing-file fallback.  A valid texture therefore loses the MJCF
material tint.  Restore that factor on the diffuse texture without changing
texture color-space handling, other maps, opacity, or runtime randomization.

The subsequent asset transformer relocates mesh materials and deletes their
old definitions even when non-mesh primitives still bind to them. Keep those
live definitions for the material-routing pass that follows geometry routing.
"""

from functools import wraps


# Shared-GS appearance version: texture tint (1), live material bindings (2),
# and exclusion of explicitly transparent replay geometry before import (3),
# native texture mapping (4), instance-aware material jitter (5), and resolved
# MJCF alpha visibility including inherited collision defaults (6).
MATERIAL_TINT_VERSION = 6
_TEXTURE_TINT_VERSION = 1
_VERSION_KEY = "groot:materialTintVersion"


def preserve_diffuse_texture_tint(material):
    """Apply the converter's already-linear fallback color exactly once.

    UsdUVTexture scales both loaded texels and its fallback. Make the fallback
    white before adding the RGB scale so a missing texture retains the original
    constant color instead of multiplying it twice. Alpha is handled separately
    by the existing PreviewSurface opacity graph.
    """
    import usdex.core
    from pxr import Gf, Sdf, UsdShade

    surface = usdex.core.computeEffectivePreviewSurfaceShader(material)
    if not surface:
        return False
    connection = surface.GetInput("diffuseColor").GetConnectedSource()
    if not connection or connection[1] != "rgb":
        return False
    texture = UsdShade.Shader(connection[0].GetPrim())
    if texture.GetIdAttr().Get() != "UsdUVTexture":
        return False
    if texture.GetPrim().GetCustomDataByKey(_VERSION_KEY) == _TEXTURE_TINT_VERSION:
        return False
    fallback = texture.GetInput("fallback").Get()
    if fallback is None or tuple(fallback[:3]) == (1.0, 1.0, 1.0):
        return False
    # Do not silently multiply a newer converter's existing tint a second time.
    scale = texture.GetInput("scale").Get()
    bias = texture.GetInput("bias").Get()
    if scale is not None and tuple(scale) != (1.0, 1.0, 1.0, 1.0):
        raise RuntimeError("MJCF diffuse texture already has non-default scale; review tint compatibility")
    if bias is not None and tuple(bias) != (0.0, 0.0, 0.0, 0.0):
        raise RuntimeError("MJCF diffuse texture already has non-default bias; review tint compatibility")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(float(fallback[0]), float(fallback[1]), float(fallback[2]), 1.0))
    texture.GetInput("fallback").Set(Gf.Vec4f(1.0, 1.0, 1.0, float(fallback[3])))
    texture.GetPrim().SetCustomDataByKey(_VERSION_KEY, _TEXTURE_TINT_VERSION)
    return True


def install_mjcf_diffuse_tint():
    """Install once after Kit initializes, before any MJCF assets are imported."""
    from mujoco_usd_converter._impl import material as converter

    original = converter.convert_material
    if getattr(original, "_groot_material_tint_version", None) == MATERIAL_TINT_VERSION:
        return

    @wraps(original)
    def convert_material(*args, **kwargs):
        result = original(*args, **kwargs)
        preserve_diffuse_texture_tint(result)
        return result

    convert_material._groot_material_tint_version = MATERIAL_TINT_VERSION
    converter.convert_material = convert_material


def referenced_material_paths(stage):
    """Include bindings on primitives, ancestors and instance proxies.

    Mesh routing can move a shared material while leaving Cube/Sphere bindings
    at the original path. Those bindings must remain valid until the later
    material-routing pass processes all geometry types.
    """
    from pxr import Usd

    paths = set()
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        for relationship in prim.GetRelationships():
            name = relationship.GetName()
            if name == 'material:binding' or name.startswith('material:binding:'):
                paths.update(str(path) for path in relationship.GetForwardedTargets())
    return paths


def install_live_material_preservation(rule_class=None):
    """Keep relocated source materials that surviving geometry still uses."""
    if rule_class is None:
        from isaacsim.asset.transformer.rules.perf.geometries import GeometriesRoutingRule
        rule_class = GeometriesRoutingRule
    original = rule_class._delete_relocated_material_sources
    if getattr(original, '_groot_live_material_preservation', False):
        return

    @wraps(original)
    def delete_unreferenced_sources(rule):
        candidates = getattr(rule, '_relocated_material_sources', None)
        if candidates:
            live = referenced_material_paths(rule.source_stage)
            rule._relocated_material_sources = set(candidates).difference(live)
        return original(rule)

    delete_unreferenced_sources._groot_live_material_preservation = True
    rule_class._delete_relocated_material_sources = delete_unreferenced_sources


def install_mjcf_material_fixes():
    """Called only by the shared-GS renderer after Kit startup."""
    import omni.kit.app

    # The upstream scene helper enables this later, immediately before import.
    # Enable it here so the guard is installed before its first conversion.
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
        'isaacsim.asset.importer.mjcf', True)
    install_mjcf_diffuse_tint()
    from .textures import install_texture_mapping
    install_texture_mapping()
    install_live_material_preservation()
