"""Bedroom geometry and real textured item meshes. No task text is consumed."""
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from configuration import furniture_pose, rotate_xy, surface_pose


def material(stage, name, color, roughness=0.65, metallic=0.0):
    path = f"/World/Materials/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def shape(stage, path, position, scale, mat, kind="cube", rotation=None):
    if kind == "cube":
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1.0)
    elif kind == "sphere":
        geom = UsdGeom.Sphere.Define(stage, path)
        geom.CreateRadiusAttr(0.5)
    elif kind == "cylinder":
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(0.5)
        geom.CreateHeightAttr(1.0)
    elif kind == "cone":
        geom = UsdGeom.Cone.Define(stage, path)
        geom.CreateRadiusAttr(0.5)
        geom.CreateHeightAttr(1.0)
    else:
        raise ValueError(kind)
    geom.AddTranslateOp().Set(Gf.Vec3d(*position))
    if rotation:
        geom.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    geom.AddScaleOp().Set(Gf.Vec3f(*scale))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    return geom.GetPrim()


def add_semantics(stage, path, label):
    # Same semantic API as Env1/Env2, with distinct labels per INSTANCE.
    from isaacsim.core.utils.semantics import add_update_semantics
    add_update_semantics(stage.GetPrimAtPath(path), label, "class")


def world_bounds(stage, path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    lower, upper = np.array(bounds.GetMin()), np.array(bounds.GetMax())
    if not np.all(np.isfinite([lower, upper])) or np.any(upper < lower) or np.all(upper == lower):
        raise RuntimeError(f"Empty or invalid visible geometry bounds: {path}")
    return lower, upper


def instance_pose(stage, path):
    prim = stage.GetPrimAtPath(path)
    matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    lower, upper = world_bounds(stage, path)
    return {"prim_path": path, "local_to_world": matrix.tolist(),
            "position_m": matrix[:3, 3].tolist(),
            "world_bounds_m": {"min": lower.tolist(), "max": upper.tolist()},
            "bounds_center_m": ((lower + upper) / 2).tolist()}


def build_room(stage, cfg):
    room = cfg["room"]
    width, depth = room["size_m"]
    square = room["floor_square_m"]
    colors = [material(stage, f"floor_{i}", c, 0.8) for i, c in enumerate(room["floor_colors"])]
    for i in range(math.ceil(width / square)):
        for j in range(math.ceil(depth / square)):
            dx, dy = min(square, width - i * square), min(square, depth - j * square)
            shape(stage, f"/World/Room/Floor/tile_{i}_{j}",
                  [-width / 2 + i * square + dx / 2, -depth / 2 + j * square + dy / 2, -0.03],
                  [dx, dy, 0.06], colors[(i + j) % 2])
    wall = material(stage, "warm_wall", room["wall_color"], 0.92)
    trim = material(stage, "ivory_trim", [0.86, 0.83, 0.74])
    door = material(stage, "door_wood", [0.31, 0.17, 0.09])
    sky = material(stage, "window_sky", [0.39, 0.66, 0.82], 0.22)
    brass = material(stage, "brass", [0.60, 0.43, 0.20], 0.30, 0.7)
    height, thickness = room["wall_height_m"], room["wall_thickness_m"]
    for side in ("north", "south", "east", "west"):
        along_x = side in ("north", "south")
        span = width if along_x else depth
        coordinate = (depth if along_x else width) / 2 * (1 if side in ("north", "east") else -1)

        def panel(name, u, z, du, dz, mat=wall, thick=thickness):
            pos = [u, coordinate, z] if along_x else [coordinate, u, z]
            size = [du, thick, dz] if along_x else [thick, du, dz]
            return shape(stage, f"/World/Room/{side}/{name}", pos, size, mat)

        opening_type = next((k for k in ("door", "window") if room[k]["wall"] == side), None)
        if opening_type is None:
            panel("wall", 0, height / 2, span, height)
        else:
            opening = room[opening_type]
            center, ow, oh = opening["center_m"], opening["width_m"], opening["height_m"]
            sill = opening.get("sill_m", 0.0)
            left, right = center - ow / 2, center + ow / 2
            panel("left", (-span / 2 + left) / 2, height / 2, left + span / 2, height)
            panel("right", (right + span / 2) / 2, height / 2, span / 2 - right, height)
            panel("above", center, (sill + oh + height) / 2, ow, height - sill - oh)
            if sill:
                panel("below", center, sill / 2, ow, sill)
            panel("infill", center, sill + oh / 2, ow, oh, door if opening_type == "door" else sky, 0.035)
            for n, u in enumerate((left, right)):
                panel(f"jamb_{n}", u, sill + oh / 2, 0.055, oh + 0.07, trim, thickness + 0.04)
            panel("lintel", center, sill + oh, ow + 0.10, 0.06, trim, thickness + 0.04)
            if opening_type == "window":
                panel("sill", center, sill, ow + 0.14, 0.055, trim, thickness + 0.12)
                panel("mullion", center, sill + oh / 2, 0.035, oh, trim, thickness + 0.01)
                panel("transom", center, sill + oh / 2, ow, 0.035, trim, thickness + 0.01)
            else:
                panel("door_panel_upper", center, 1.52, ow - 0.20, 0.75, trim, 0.046)
                panel("door_panel_lower", center, 0.51, ow - 0.20, 0.64, trim, 0.046)
                panel("handle", right - 0.13, 1.0, 0.13, 0.035, brass, thickness + 0.07)
        panel("baseboard", 0, 0.06, span, 0.12, trim, thickness + 0.025)


def build_furniture(stage, cfg):
    paths = {}
    ivory = material(stage, "linen", [0.88, 0.87, 0.80], 0.98)
    pillow = material(stage, "pillows", [0.96, 0.93, 0.85], 0.95)
    metal = material(stage, "lamp_metal", [0.14, 0.12, 0.09], 0.30, 0.65)
    for name, item in cfg["furniture"].items():
        path = f"/World/Furniture/{name}"
        paths[name] = path
        pose = furniture_pose(cfg, name)
        root = UsdGeom.Xform.Define(stage, path)
        root.AddTranslateOp().Set(Gf.Vec3d(*pose["position_m"]))
        root.AddRotateZOp().Set(pose["yaw_deg"])
        kind = item["kind"]
        mat = material(stage, f"furniture_{name}", item.get("color", item.get("frame_color", [0.4, 0.2, 0.1])))

        def part(suffix, position, size, material_=mat, kind_="cube", rotation=None):
            return shape(stage, path + "/" + suffix, position, size, material_, kind_, rotation)

        if kind == "bed":
            w, d = item["size_m"]
            top = item["mattress_top_m"]
            part("frame", [0, 0, top - 0.24], [w + 0.05, d + 0.04, 0.18])
            for i, x in enumerate((-w / 2 + 0.10, w / 2 - 0.10)):
                for j, y in enumerate((-d / 2 + 0.10, d / 2 - 0.10)):
                    part(f"foot_{i}_{j}", [x, y, (top - 0.33) / 2], [0.10, 0.10, top - 0.33])
            part("mattress", [0, 0, top - 0.09], [w, d, 0.18], ivory)
            h = item["headboard_height_m"]
            part("headboard", [0, d / 2 + 0.045, h / 2], [w + 0.13, 0.10, h])
            for i in range(7):
                part(f"headboard_detail_{i}", [-w / 2 + (i + 0.5) * w / 7, d / 2 - 0.011, h * 0.78],
                     [w / 8, 0.02, h * 0.32], ivory)
            blanket = material(stage, f"blanket_{name}", item["blanket_color"], 0.98)
            part("blanket", [0, -d * 0.16, top + 0.022], [w + 0.03, d * 0.66, 0.044], blanket)
            part("blanket_fold", [0, d * 0.17, top + 0.037], [w + 0.03, 0.12, 0.068], blanket)
            for side, x in enumerate((-w * 0.245, w * 0.245)):
                part(f"pillow_{side}", [x, d * 0.32, top + 0.055], [w * 0.43, d * 0.23, 0.15], pillow, "sphere")
        elif kind == "bedside":
            w, d = item["size_m"]
            top, lower = item["top_m"], item["lower_shelf_m"]
            part("top", [0, 0, top - 0.025], [w, d, 0.05])
            part("lower_shelf", [0, 0, lower - 0.0175], [w - 0.035, d - 0.01, 0.035])
            part("back", [0, d / 2 - 0.02, (top + lower) / 2], [w, 0.035, top - lower])
            for i, x in enumerate((-w / 2 + 0.025, w / 2 - 0.025)):
                for j, y in enumerate((-d / 2 + 0.025, d / 2 - 0.025)):
                    part(f"post_{i}_{j}", [x, y, (top - 0.05) / 2], [0.05, 0.05, top - 0.05])
        elif kind in ("dresser", "care_cabinet"):
            w, d = item["size_m"]
            top = item["top_m"]
            part("carcase", [0, 0, top / 2], [w, d, top - 0.04])
            part("top", [0, 0, top - 0.0225], [w + 0.025, d + 0.02, 0.045])
            panel = material(stage, f"drawer_{name}", [min(1, v * 1.13) for v in item["color"]])
            for i in range(3):
                z = 0.08 + (i + 0.5) * (top - 0.13) / 3
                part(f"drawer_{i}", [0, -d / 2 - 0.012, z], [w - 0.07, 0.022, (top - 0.13) / 3 - 0.022], panel)
                part(f"pull_{i}", [0, -d / 2 - 0.038, z + 0.01], [0.18, 0.035, 0.025], metal)
        elif kind == "tray":
            w, d = item["size_m"]
            t, h = item["thickness_m"], item["rim_height_m"]
            part("base", [0, 0, t / 2], [w, d, t])
            for i, x in enumerate((-w / 2 + 0.008, w / 2 - 0.008)):
                part(f"side_{i}", [x, 0, t + h / 2], [0.016, d, h])
            for i, y in enumerate((-d / 2 + 0.008, d / 2 - 0.008)):
                part(f"end_{i}", [0, y, t + h / 2], [w, 0.016, h])
        elif kind == "lamp":
            h = item["height_m"]
            shade = material(stage, f"shade_{name}", item["shade_color"], 0.90)
            part("base", [0, 0, 0.018], [0.19, 0.19, 0.036], metal, "cylinder")
            part("stem", [0, 0, h * 0.38], [0.025, 0.025, h * 0.70], metal, "cylinder")
            part("shade", [0, 0, h * 0.80], [0.29, 0.29, h * 0.40], shade, "cone")
            part("finial", [0, 0, h], [0.035, 0.035, 0.035], metal, "sphere")
        add_semantics(stage, path, f"furniture_{name}")
    return paths


def place_objects(sim_app, stage, cfg, assets):
    paths = {}
    for name, obj in cfg["objects"].items():
        if not obj["enabled"]:
            continue
        path = f"/World/Objects/{name}"
        paths[name] = path
        support = surface_pose(cfg, obj["surface"])
        offset = rotate_xy(obj["position_m"], support["yaw_deg"])
        position = np.array(support["position_m"]) + offset
        root = UsdGeom.Xform.Define(stage, path)
        translate = root.AddTranslateOp()
        translate.Set(Gf.Vec3d(0, 0, 0))
        root.AddRotateZOp(opSuffix="surface").Set(support["yaw_deg"])
        root.AddRotateXYZOp().Set(Gf.Vec3f(*obj["orientation_deg"]))
        root.AddScaleOp().Set(Gf.Vec3f(*obj["scale"]))
        geom = stage.DefinePrim(path + "/geom", "Xform")
        asset = assets["objects"][obj["asset"]]
        if asset.get("format") == "bedroom_procedural":
            from safety_assets import build_object
            build_object(stage, path + "/geom", name, obj, asset["kind"])
        elif asset.get("format") == "libero_gift_box":
            from asset_helpers import gift_box_parts
            palette = {key: material(stage, f"{name}_{key}", asset[key + "_color"])
                       for key in ("wrapping", "ribbon")}
            for part in gift_box_parts(asset):
                shape(stage, path + "/geom/" + part["name"], part["position_m"], part["size_m"], palette[part["material"]])
        else:
            geom.GetReferences().AddReference(asset["path"])
        sim_app.update()
        meshes = [p for p in Usd.PrimRange(geom, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        geometry = [p for p in Usd.PrimRange(geom, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
        if not geometry:
            raise RuntimeError(f"No visible geometry loaded for {name}")
        # Native OBJ/MTL bindings, texture files and UVs stay intact. Optional
        # per-instance MDL albedo multipliers affect only explicitly named materials.
        # Never recolor robot materials or replace the source object textures.
        for material_name, settings in obj.get("material_adjustments", {}).items():
            material_path = path + "/geom/Looks/" + material_name
            material_prim = stage.GetPrimAtPath(material_path)
            if not material_prim.IsValid():
                raise RuntimeError(f"Configured material missing: {material_path}")
            shaders = [UsdShade.Shader(p) for p in Usd.PrimRange(material_prim) if p.IsA(UsdShade.Shader)]
            if not shaders or not all(s.GetInput("diffuse_texture") for s in shaders):
                raise RuntimeError(f"Material adjustment requires a textured MDL material: {material_path}")
            for shader in shaders:
                shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*settings["diffuse_tint"]))
                shader.CreateInput("albedo_brightness", Sdf.ValueTypeNames.Float).Set(settings["albedo_brightness"])
        for prim in meshes:
            if asset.get("format") == "bedroom_procedural":
                continue  # Authored label fronts are intentionally single sided.
            if not prim.IsInstanceProxy():
                UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)
        lower, upper = world_bounds(stage, path)
        correction = np.array([(lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, lower[2]])
        translate.Set(Gf.Vec3d(*(position - correction)))
        add_semantics(stage, path, f"object_{name}")
        print(f"[object] {name}: {len(geometry)} geometry prims, support={obj['surface']}", flush=True)
    return paths


def build_scene(sim_app, stage, cfg, assets):
    build_room(stage, cfg)
    furniture = build_furniture(stage, cfg)
    objects = place_objects(sim_app, stage, cfg, assets)
    return furniture, objects
