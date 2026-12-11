"""Deterministic physical labels and bedroom care supplies (no Isaac at import)."""
from pathlib import Path
import math

from configuration import HERE, digest, file_digest

FONT = HERE / "assets/fonts/DejaVuSansMono.ttf"
STYLE_VERSION = 3


def validate_spec(obj):
    size = obj.get("size_m")
    if not isinstance(size, list) or len(size) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in size):
        raise ValueError("Procedural objects need three positive dimensions")
    for key in ("lines", "front_lines"):
        if key in obj and (not isinstance(obj[key], list) or not obj[key] or
                           any(not isinstance(s, str) or not s.isascii() or len(s) > 32 for s in obj[key])):
            raise ValueError(f"Invalid physical label {key}")
    if not 0 <= obj.get("hood_m", 0) <= .5:
        raise ValueError("Invalid label hood depth")


def label_texture(lines, width, height):
    from PIL import Image, ImageDraw, ImageFont
    key = digest({"lines": lines, "aspect": [width, height], "font": file_digest(FONT), "style": STYLE_VERSION})
    output = HERE / ".cache/labels" / (key + ".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        h, w = 1536, round(1536 * width / height)
        im = Image.new("RGB", (w, h), "#f5f2e7")
        draw = ImageDraw.Draw(im)
        margin = max(14, w // 10)
        vertical = h // 24
        size = min((h - 2 * vertical) // max(2, len(lines) * 1.35),
                   (w - 2 * margin) // max(1, max(map(len, lines))) / .62)
        font = ImageFont.truetype(str(FONT), max(8, int(size)))
        line_h = (h - 2 * vertical) / len(lines)
        for i, line in enumerate(lines):
            draw.text((margin, vertical + i * line_h), line, font=font, fill="#14212b")
        im.save(output)
    return output


def text_regions(lines, width, height):
    """Texture-space glyph bounding rectangles, matching label_texture exactly."""
    from PIL import ImageFont
    h, w = 1536, round(1536 * width / height)
    margin = max(14, w // 10)
    vertical = h // 24
    size = min((h - 2 * vertical) // max(2, len(lines) * 1.35),
               (w - 2 * margin) // max(1, max(map(len, lines))) / .62)
    font = ImageFont.truetype(str(FONT), max(8, int(size)))
    result = []
    for i, line in enumerate(lines):
        if not line:
            continue
        x0, y0, x1, y1 = font.getbbox(line)
        y = vertical + i * (h - 2 * vertical) / len(lines)
        result.append({"text": line, "uv": [(margin+x0)/w, (y+y0)/h, (margin+x1)/w, (y+y1)/h]})
    return result


def measure_text(obj, label, camera, seg_data):
    import numpy as np
    from camera_helpers import project_world_point, segmentation_ids
    is_card = "lines" in obj
    w, d, h = obj["size_m"]
    if not is_card:
        w, h = w*.85, h*.72
    y = -d/2-(.0005 if is_card else .001)
    matrix = np.asarray(label["local_to_world"])
    ids = segmentation_ids(seg_data["info"]["idToLabels"], label["semantic_label"], label["prim_path"])
    mask = np.isin(seg_data["data"], ids).squeeze()
    def point(u,v):
        world = matrix @ np.array([(u-.5)*w,y,(1-v)*h,1.])
        return project_world_point(camera["world_to_camera"], camera["intrinsics"], world[:3])
    result = []
    for region in text_regions(obj["lines" if is_card else "front_lines"], w, h):
        u0,v0,u1,v1 = region["uv"]
        visible = []
        for u in np.linspace(u0,u1,40):
            for v in np.linspace(v0,v1,5):
                xy = point(u,v)
                if xy is None:
                    visible.append(False)
                else:
                    x,z = map(round,xy)
                    visible.append(0 <= x < mask.shape[1] and 0 <= z < mask.shape[0] and bool(mask[z,x]))
        p0,p1 = point((u0+u1)/2,v0), point((u0+u1)/2,v1)
        result.append({"text":region["text"], "visible_fraction": sum(visible)/len(visible),
                       "height_px": float(np.linalg.norm(np.array(p0)-p1)) if p0 and p1 else 0.})
    return result


def paper(stage, path, name, lines, w, h, y):
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    from scene_builder import add_semantics
    texture = label_texture(lines, w, h)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(-w/2, y, 0), (w/2, y, 0), (w/2, y, h), (-w/2, y, h)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(False)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    mat = UsdShade.Material.Define(stage, f"/World/Materials/paper_{name}")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Texture"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    add_semantics(stage, path, f"label_{name}")


def build_object(stage, path, name, obj, kind):
    from scene_builder import material, shape
    w, d, h = obj["size_m"]
    palette = material(stage, f"supply_{name}", obj.get("color", [.25, .38, .40]), .8)
    ivory = material(stage, f"cap_{name}", [.87, .86, .79], .9)
    if kind == "card":
        shape(stage, path + "/back", [0, 0, h/2], [w+.008, d, h+.008], palette)
        paper(stage, path + "/label", name, obj["lines"], w, h, -d/2-.0005)
        hood = obj.get("hood_m", 0)
        if hood:
            for side in (-1, 1):
                shape(stage, path + f"/side_{side+1}", [side*(w/2+.004), -hood/2, h/2], [.008, hood, h], palette)
            shape(stage, path + "/roof", [0, -hood/2, h+.004], [w+.016, hood, .008], palette)
            shape(stage, path + "/base", [0, -hood/2, 0], [w+.016, hood, .008], palette)
            from pxr import Gf, UsdLux
            light = UsdLux.RectLight.Define(stage, path + "/reading_light")
            light.CreateWidthAttr(w*.75)
            light.CreateHeightAttr(.018)
            light.CreateIntensityAttr(6500.)
            light.CreateColorAttr(Gf.Vec3f(1., .94, .82))
            light.AddTranslateOp().Set(Gf.Vec3d(0, -hood+.015, h-.018))
            light.AddRotateXOp().Set(math.degrees(math.atan2(hood, h*.5)))
            shape(stage, path + "/reading_strip", [0, -hood+.012, h-.009], [w*.8, .008, .006], ivory)
    elif kind in ("carton", "bottle"):
        shape(stage, path + "/body", [0, 0, h*.45], [w, d, h*.9], palette,
              "cube" if kind == "carton" else "cylinder")
        shape(stage, path + "/seal", [0, 0, h*.95], [w*.95, d*.95, h*.1], ivory)
        paper(stage, path + "/label", name, obj["front_lines"], w*.85, h*.72, -d/2-.001)
    else:
        shape(stage, path + "/base", [0, 0, .008], [w, d, .016], palette)
        shape(stage, path + "/riser", [0, .04, h/2], [w-.04, d-.20, h], palette)
        for x in (-w/2, 0, w/2):
            shape(stage, path + f"/divider_{str(x).replace('.', '_').replace('-', 'n')}", [x, 0, h/2], [.008, d, h], palette)
