"""Small USD building blocks for Env4: materials, boxes/cylinders, printed paper labels, cameras, bounds.

Adapted from bedroom (scene_builder.material/shape, safety_assets.label_texture/paper, camera_helpers),
following the repo convention that each environment keeps its own copy. Nothing here reads task text.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FONT = HERE / "assets/fonts/DejaVuSansMono.ttf"
LABEL_CACHE = HERE / ".cache/labels"
LABEL_STYLE = 1


# ------------------------------------------------------------------ materials and shapes
_materials = {}


def material(stage, name, color, roughness=0.65, metallic=0.0, opacity=None):
    from pxr import Gf, Sdf, UsdShade
    key = (name, tuple(color), roughness, metallic, opacity)
    if key in _materials and stage.GetPrimAtPath(_materials[key].GetPath()).IsValid():
        return _materials[key]
    path = f"/World/Materials/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if opacity is not None:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    _materials[key] = mat
    return mat


def shape(stage, path, position, scale, mat, kind="cube", rotation=None):
    """A unit cube / cylinder / sphere scaled to ``scale`` (full extents in metres), centred at ``position``."""
    from pxr import Gf, UsdGeom, UsdShade
    if kind == "cube":
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1.0)
    elif kind == "cylinder":                     # axis = local Z
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(0.5)
        geom.CreateHeightAttr(1.0)
    elif kind == "sphere":
        geom = UsdGeom.Sphere.Define(stage, path)
        geom.CreateRadiusAttr(0.5)
    else:
        raise ValueError(kind)
    geom.AddTranslateOp().Set(Gf.Vec3d(*position))
    if rotation:
        geom.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    geom.AddScaleOp().Set(Gf.Vec3f(*scale))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    return geom.GetPrim()


def add_semantics(stage, path, label):
    from isaacsim.core.utils.semantics import add_update_semantics
    add_update_semantics(stage.GetPrimAtPath(path), label, "class")


def xform(stage, path, position=(0, 0, 0), yaw_deg=0.0, scale=1.0):
    from pxr import Gf, UsdGeom
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    xf.AddRotateZOp().Set(float(yaw_deg))
    if scale != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    return xf


def world_bounds(stage, path):
    from pxr import Usd, UsdGeom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    lower, upper = np.array(rng.GetMin()), np.array(rng.GetMax())
    if not np.all(np.isfinite([lower, upper])) or np.any(upper < lower):
        raise RuntimeError(f"Empty or invalid geometry bounds: {path}")
    return lower, upper


# ------------------------------------------------------------------ printed labels
def label_texture(lines, width_m, height_m, background="#f5f2e7", ink="#14212b", title=False):
    """A PNG with ``lines`` of monospace text, sized to fill a ``width_m`` x ``height_m`` sheet. Cached by content."""
    import hashlib, json
    from PIL import Image, ImageDraw, ImageFont
    key = hashlib.sha256(json.dumps([lines, round(width_m, 4), round(height_m, 4), background, ink, title,
                                     LABEL_STYLE]).encode()).hexdigest()[:24]
    out = LABEL_CACHE / f"{key}.png"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    h = 1024
    w = max(64, round(h * width_m / height_m))
    im = Image.new("RGB", (w, h), background)
    draw = ImageDraw.Draw(im)
    margin_x, margin_y = max(12, w // 24), h // 14
    longest = max(1, max(len(s) for s in lines))
    size = min((h - 2 * margin_y) / (len(lines) * 1.3), (w - 2 * margin_x) / (longest * 0.62))
    font = ImageFont.truetype(str(FONT), max(8, int(size)))
    line_h = (h - 2 * margin_y) / len(lines)
    for i, line in enumerate(lines):
        y = margin_y + i * line_h + (line_h - size) / 2
        draw.text((margin_x, y), line, font=font, fill=ink)
        if title and i == 0:
            draw.line((margin_x, y + size * 1.15, w - margin_x, y + size * 1.15), fill=ink, width=max(2, h // 200))
    im.save(out)
    return out


def paper(stage, path, lines, width_m, height_m, position, yaw=0.0, pitch=0.0, background="#f5f2e7",
          ink="#14212b", title=False, semantic=None):
    """A flat printed sheet. Local frame: the sheet spans X (width) and Z (height), its printed face looks along -Y.
    ``position`` is the sheet centre; ``yaw`` (degrees) turns it about Z; ``pitch`` tilts it back (desks, floors)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    tex = label_texture(lines, width_m, height_m, background, ink, title)
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    xf.AddRotateZOp().Set(float(yaw))
    xf.AddRotateXOp().Set(float(pitch))
    mesh = UsdGeom.Mesh.Define(stage, path + "/sheet")
    w, h = width_m, height_m
    mesh.CreatePointsAttr([(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateExtentAttr([(-w / 2, 0, -h / 2), (w / 2, 0, h / 2)])
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    mat_path = "/World/Materials/paper_" + tex.stem
    mat = UsdShade.Material.Get(stage, mat_path)
    if not mat:
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, mat_path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        texture = UsdShade.Shader.Define(stage, mat_path + "/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        reader = UsdShade.Shader.Define(stage, mat_path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if semantic:
        add_semantics(stage, path, semantic)
    return xf.GetPrim()


# ------------------------------------------------------------------ cameras
def look_at_c2w(position, target, world_up=(0, 0, 1)):
    pos, tgt = np.asarray(position, float), np.asarray(target, float)
    forward = tgt - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:                       # looking straight down / up
        right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, np.cross(right, forward), -forward, pos
    return c2w


def camera(stage, path, render, focal_mm, position, target):
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr().Set(float(focal_mm))
    cam.CreateHorizontalApertureAttr().Set(render["aperture_mm"])
    cam.CreateVerticalApertureAttr().Set(render["aperture_mm"] * render["height"] / render["width"])
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(render["near_clip_m"], render["far_clip_m"]))
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(*look_at_c2w(position, target).T.flatten().tolist()))
    return cam.GetPrim()
