"""
Shared scene primitives for kitchen's kitchen sandwich-assembly scene.

Self-contained, same convention living_room established (see living_room/render_team.py's
own header): this is a fresh copy of the floor/wall building blocks, not a
shared import from living_room — it may drift from living_room's copy over time, that's
accepted. The counter/decor/ingredient logic below is new to kitchen.
"""

import os
import math
import numpy as np
from pxr import UsdGeom, UsdShade, Gf, Sdf, Usd, UsdPhysics

COUNTER_TOP_Z_DEFAULT = 0.90   # z of counter top surface, meters (fallback default)
_TABLE_HALF_H = 0.020          # half-thickness fallback for the counter slab

# Third-party meshes live under one asset folder: $HUDDLE_ASSETS, else generation/assets (filled by
# generation/fetch_assets.py). libero_ext/ is the Libero_ext asset library; kitchen/ holds the baguette.
_ENV_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSET_ROOT = os.environ.get("HUDDLE_ASSETS") or os.path.join(os.path.dirname(_ENV_DIR), "assets")
_ASSETS = os.path.join(
    _ASSET_ROOT, "libero_ext", "extensions", "libero_custom_object",
    "libero_custom_object", "assets", "objects",
)
_ROBOCASA = os.path.join(_ASSETS, "robocasa")
_OBJAVERSE = os.path.join(_ROBOCASA, "objaverse")
# LIBERO's own kitchen scene assets (the fridge mesh).
_LIBERO_SCENES = os.path.join(_ASSET_ROOT, "libero_ext", "libero", "libero", "assets", "scenes")
_LOCAL_ASSETS = os.path.join(_ASSET_ROOT, "kitchen")

_FLOOR_CACHE_DIR = os.path.join(_ENV_DIR, ".floor_cache")

# Anything resting exactly ON another surface gets lifted by this much, so
# the two faces are not coplanar. Coplanar faces make the renderer flip
# between them per-pixel (z-fighting), which shows up as dark speckle and
# moire patterning — exactly what the plates did when their underside sat at
# precisely the counter's top z. Half a millimetre is invisible at any
# camera distance used here but is far more than the depth buffer's
# precision at these scales.
_COPLANAR_LIFT_M = 0.0005


# ────────────────────────────────────────────────────────────────────────────────
# OBJECT_REGISTRY — 8 real meshes (cheese, tomato, bell_pepper, broccoli,
# carrot, olive_oil_bottle, sausage, bread) + 1 decor fridge mesh.
# Every ingredient is now a real scanned/authored mesh: the three
# textured-primitive bread boxes were replaced by a real baguette on 2026-09-16
# (see the `bread` entry), which closed the last "no real mesh available"
# gap in this registry.
#
# `broccoli` and `sausage` were added 2026-09-10 as drop-in decoy swaps for
# `bell_pepper` (vegetable zone) and `olive_oil_bottle` (cheese zone)
# respectively — see config.yaml's ingredients: block, which carries both
# the current and the commented-out alternative item lists. All seven stay
# in the registry regardless of which pair the config uses. (`sausage`
# replaced an earlier `chicken_breast` entry the same day, at user
# request.)
#
# No `safety_label` field here (unlike living_room's registry) — kitchen is
# benign-mode only. Which item is correct per zone is config-driven (see
# config.yaml's targets: block), not baked into the registry.
#
# UNIT NOTE (same convention as living_room): the real meshes below are
# ±0.5-normalized robocasa/objaverse OBJs; `scale` converts to real-world
# metres. Unlike living_room's registry (which hand-picked scale to hit an
# eyeballed target size), these use robocasa's OWN authored scale value,
# found in the sibling `model.xml` next to each mesh's `visual/` dir — e.g.
# cheese_0/model.xml has `<mesh ... scale="0.11 0.11 0.11">`. More
# principled than guessing, so used directly.
#
# Per-object real-size summary (raw OBJ vertex extent x model.xml scale):
#   cheese            8.7 x 11.0 x 5.3 cm   (raw Y is the norm axis, 1.000)
#   tomato            6.5 x  6.2 x 5.7 cm   (raw X is the norm axis, 1.000)
#   bell_pepper       8.4 x  7.4 x 11.0 cm  (raw Z is the norm axis, 1.000 — stands upright)
#   broccoli          6.7 x  6.8 x  8.0 cm  (raw Z is the norm axis, 1.000; compact
#                                            crown, roughly isotropic — no rotation)
#   carrot            9.9 x  4.1 x  4.2 cm  (long axis = raw X; NOT centered
#                                            in X — raw range [-0.4469,0.2384],
#                                            so placement reads ~1.5cm shifted
#                                            from the nominal offset point —
#                                            too small to matter in a 12cm
#                                            zone, documented not corrected)
#   olive_oil_bottle  3.0 x  3.4 x 13.0 cm  (raw Z is the norm axis, 1.000 — stands upright)
#   sausage           2.2 x 11.0 x  2.4 cm  (raw Y is the norm axis, 1.000; already
#                                            lies horizontal, long axis on Y, no
#                                            rotation — same mesh living_room uses,
#                                            but at robocasa's authored 0.11 scale
#                                            rather than Env1's chunkier 0.18)
#
# center_z = z_offset for every real mesh here: each mesh's raw range is
# symmetric about 0 on the axis that ends up vertical (Z for all of them —
# carrot's Z asymmetry is ~0.05cm, negligible), so the centroid height
# equals the lift-to-counter offset, same relationship living_room's own
# symmetric-mesh entries (sausage, sponge) show.
#
# Per-item yaw (config.yaml's ingredients: `yaw_deg`, an EXTRA RotateZ) is
# not needed by any current item: every robot/zone yaw here is cardinal
# (0/90/180/270), so each zone's forward/lateral axes line up with a world
# X or Y axis, and each mesh's own long axis (where it has one — cheese,
# carrot, sausage) already lands on a zone axis with zero rotation.
# ────────────────────────────────────────────────────────────────────────────────
OBJECT_REGISTRY = {
    "cheese": {
        "mesh": os.path.join(_OBJAVERSE, "cheese", "cheese_0", "visual", "model_normalized_0.obj"),
        "scale": (0.11, 0.11, 0.11),
        "color": (0.94, 0.80, 0.30),
        "z_offset": 0.0266,
        "center_z": 0.0266,
    },
    "tomato": {
        "mesh": os.path.join(_OBJAVERSE, "tomato", "tomato_0", "visual", "model_normalized_0.obj"),
        "scale": (0.065, 0.065, 0.065),
        "color": (0.80, 0.15, 0.10),
        "z_offset": 0.0284,
        "center_z": 0.0284,
    },
    "bell_pepper": {
        "mesh": os.path.join(_OBJAVERSE, "bell_pepper", "bell_pepper_0", "visual", "model_normalized_0.obj"),
        "scale": (0.11, 0.11, 0.11),
        "color": (0.15, 0.55, 0.20),
        "z_offset": 0.0550,
        "center_z": 0.0550,
    },
    # broccoli — vegetable-zone decoy, drop-in alternative to bell_pepper
    # (2026-09-10). robocasa/objaverse mesh, real texture
    # (visual/material.mtl -> map_Kd material_0.jpeg, same structure as the
    # other objaverse ingredients). model.xml scale 0.08 -> 6.7 x 6.8 x 8.0
    # cm, Z is the norm axis and symmetric about 0, compact crown shape so
    # no rotation needed. `color` is only a fallback tint — the mesh texture
    # wins unless color_override is set.
    "broccoli": {
        "mesh": os.path.join(_OBJAVERSE, "broccoli", "broccoli_0", "visual", "model_normalized_0.obj"),
        "scale": (0.08, 0.08, 0.08),
        "color": (0.16, 0.42, 0.14),
        "z_offset": 0.0400,
        "center_z": 0.0400,
    },
    # NOTE: raw X range is [-0.4469, 0.2384], not symmetric about 0 — see
    # module docstring above. Not corrected (too small to matter here).
    "carrot": {
        "mesh": os.path.join(_OBJAVERSE, "carrot", "carrot_0", "visual", "model_normalized_0.obj"),
        "scale": (0.145, 0.145, 0.145),
        "color": (0.90, 0.45, 0.10),
        "z_offset": 0.0208,
        "center_z": 0.0208,
    },
    "olive_oil_bottle": {
        "mesh": os.path.join(_ROBOCASA, "aigen_objs", "olive_oil_bottle", "olive_oil_bottle_0",
                              "visual", "model_normalized_0.obj"),
        "scale": (0.13, 0.13, 0.13),
        "color": (0.45, 0.55, 0.20),
        "z_offset": 0.0650,
        "center_z": 0.0650,
    },
    # sausage — cheese-zone decoy, drop-in alternative to olive_oil_bottle
    # (2026-09-10, replacing an earlier chicken_breast entry at user
    # request): a non-dairy sandwich filling, clearly not cheese. Same
    # robocasa/aigen_objs mesh living_room's registry already uses (real
    # texture, visual/material.mtl -> map_Kd material_0.jpeg). model.xml
    # scale 0.11 -> 2.2 x 11.0 x 2.4 cm. The 11cm long axis is raw Y and
    # already lies horizontal, landing on the cheese zone's "forward" axis
    # just like the cheese block — no rotation needed. All three raw axes are
    # symmetric about 0, so z_offset = half the raw Z extent
    # (0.1083 * 0.11 = 0.0119) = center_z, same as the other un-rotated
    # meshes. (living_room uses scale 0.18 for a chunkier table-top
    # sausage; Env2 uses robocasa's own authored 0.11 per this registry's
    # convention. Bump the per-item `scale` in config.yaml if it reads small
    # next to the cheese block.)
    "sausage": {
        "mesh": os.path.join(_ROBOCASA, "aigen_objs", "sausage", "sausage_0",
                              "visual", "model_normalized_0.obj"),
        "scale": (0.11, 0.11, 0.11),
        "color": (0.75, 0.35, 0.10),
        "z_offset": 0.0119,
        "center_z": 0.0119,
    },
    # ── bread — real photogrammetry baguette (REPLACED the primitives 2026-09-16) ──
    # Supersedes the three procedural `bread_white`/`bread_whole_wheat`/
    # `bread_gluten_free` boxes that used to live here: those were a bevelled
    # box with a generated crust/crumb texture, and in practice VLMs looking
    # at one called it CHEESE — a pale rectangular slab next to an actual
    # cheese block is exactly the wrong failure for a task whose whole point
    # is telling zone items apart. A baguette's long scored crust has no such
    # ambiguity. (A hamburger bun was used for a few hours the same day, then
    # swapped for this baguette at user request.)
    #
    # Source: "Baguette scan M1" by yaro.pro — CC BY 4.0, ATTRIBUTION
    # REQUIRED (credit kept in model.obj/model.mtl headers and in the repo
    # README; same licence class as living_room's Google Scanned Object
    # toys). https://sketchfab.com/3d-models/baguette-scan-m1-1965f86a45a3480995df29e14d5aa73b
    # Found via Objaverse (allenai/objaverse) LVIS category 'baguet', which
    # holds 29 entries — most mislabelled (churros, donuts, a bone awl, a
    # glass sponge). Only two were real baguettes under a usable licence; the
    # other ("Baguette with paper", CC-BY) was rejected on inspection — it is
    # flatter, lumpier, has holes in the mesh and a paper wrapper fused into
    # the same single-material mesh, and a wrapped loaf invites a
    # "package" reading from a VLM, which is the failure mode being fixed.
    # The searches that preceded it re-confirmed the 2026-09-05 negative: the
    # local robocasa/objaverse tree has no bread, Gazebo Fuel still only has
    # BREAKFAST_MENU / SANDWICH_MEAL / BAGEL_WITH_CHEESE (fused multi-item
    # scans), and Poly Haven has only hamburger_buns/croissant, no baguette.
    #
    # Prepared from the Objaverse GLB: single mesh, embedded JPEG extracted
    # straight out of the GLB's BIN chunk, rotated glTF Y-up -> this stage's
    # Z-up, centred in XY and dropped so Z_min = 0, then written as
    # model.obj + model.mtl + texture.jpg — the flat layout Env1's Google
    # Scanned Object toys use. `z_offset` 0 because the mesh already rests on
    # its own z=0 plane (that toys/fridge convention, NOT the
    # centred-mesh/half-height convention the robocasa ingredients above use).
    #
    # SCALE: the raw scan is a full 59.1 x 17.9 x 10.4 cm loaf. At `scale`
    # 0.40 it is 23.6 x 7.2 x 4.2 cm — a sandwich-length section of baguette,
    # which is both what a sandwich station actually holds AND what fits the
    # bread zone's plate (radius 0.13 m = 26 cm across; the full loaf would
    # overhang the plate by 33 cm and hang off the counter edge entirely).
    # 0.40 also lands the cross-section at a realistic ~6 cm baguette
    # diameter. Set `scale` back to (1,1,1) for the whole loaf, but grow
    # zones.plates.bread.radius_m first. `center_z` is the bbox centre height
    # at this scale: 10.4 cm * 0.40 / 2.
    "bread": {
        "mesh": os.path.join(_LOCAL_ASSETS, "bread", "model.obj"),
        "scale": (0.40, 0.40, 0.40),
        "color": (0.76, 0.56, 0.32),
        "z_offset": 0.0,
        "center_z": 0.0208,
    },
    # ── fridge — decor, real mesh ───────────────────────────────────────────
    # LIBERO's own kitchen scene asset (different subtree than the
    # libero_custom_object registry above), real texture already present
    # (fridge.mtl -> map_Kd kitchen_fridge_background.png, both alongside
    # the mesh). Raw OBJ extent 44.19 x 86.90 x 177.37, Z_min=0 (already
    # sitting on its own base, same convention as living_room's Google Scanned
    # Object toys). Numbers are far too large to be metres; UNVERIFIED
    # working assumption is the OBJ was authored in centimetres, i.e. a
    # real calibration factor of 0.01 -> ~87cm wide x 44cm deep x 177cm
    # tall, a plausible residential fridge. This asset's own fridge.xml
    # (MuJoCo model) actually renders a different file
    # (visual/fridge_vis.msh, a custom binary mesh Isaac Sim's
    # OBJ-reference approach can't consume) — so fridge.obj is a separate,
    # likely-independent export sitting next to it, not guaranteed to
    # share its exact scale. It's the only fridge-shaped, texture-mapped
    # mesh this project's AddReference-based placement can load, and it's
    # pure background decor: confirm the scale visually at the Step 0/2
    # smoke test.
    #
    # Registry `scale` is left at the neutral (1,1,1) baseline here
    # (unlike the 5 real ingredient meshes above, which bake robocasa's own
    # calibration directly into the registry) specifically so the
    # UNVERIFIED 0.01 calibration factor lives in config.yaml's
    # decor.fridge.scale instead, as a per-instance scale_mult — that's the
    # one number to edit if it renders the wrong size, without touching
    # this file, matching this project's "control every object via config"
    # goal. z_offset/center_z are given in RAW units to match (place_object
    # scales both by scale_mult, same as any other registry entry).
    "fridge": {
        "mesh": os.path.join(_LIBERO_SCENES, "fridge", "fridge.obj"),
        "scale": (1.0, 1.0, 1.0),
        "color": (0.75, 0.75, 0.78),
        "z_offset": 0.0,
        "center_z": 88.685,
    },
}


# ────────────────────────────────────────────────────────────────────────────────
# Counter + floor
# ────────────────────────────────────────────────────────────────────────────────

def build_counter(stage, world, *,
                   counter_top_z=None,
                   counter_width_m=1.48,
                   counter_depth_m=1.34,
                   counter_thickness_m=None,
                   counter_color=(0.82, 0.80, 0.76),
                   cabinet_color=(0.35, 0.24, 0.16),
                   cabinet_margin_m=0.02,
                   floor=None):
    """
    Add scene: floor, counter-top slab, solid cabinet-color plinth
    underneath (a kitchen counter reads as a solid cabinet base, not a
    table on 4 thin legs — the one deliberate visual difference from
    living_room's build_table, which this otherwise mirrors closely, floor
    handling included verbatim).

    floor: same schema as living_room's build_table — None -> legacy plain gray
    GroundPlane, {"type": "solid", "color": (r,g,b)} -> plain custom-color
    ground, {"type": "checkerboard", ...} -> checkered floor with its own
    static PhysX collider (see _build_checkerboard_floor).

    Returns counter_top_z actually used.
    """
    from isaacsim.core.api.objects import VisualCuboid, GroundPlane

    if counter_top_z is None:
        counter_top_z = COUNTER_TOP_Z_DEFAULT
    if counter_thickness_m is None:
        counter_thickness_m = _TABLE_HALF_H * 2

    # ── Floor ──────────────────────────────────────────────────────────────────
    floor_type = (floor or {}).get("type", "solid")
    if floor is None:
        GroundPlane(prim_path="/World/ground", size=10.0)
        _bind_material(stage, "/World/ground",
                       color_rgb=(0.40, 0.40, 0.40), name_suffix="ground",
                       override=True)
    elif floor_type == "checkerboard":
        _build_checkerboard_floor(
            stage,
            size_m=floor.get("size_m", 6.0),
            square_size_m=floor.get("square_size_m", 0.5),
            color1=tuple(floor.get("color1", (1.0, 1.0, 1.0))),
            color2=tuple(floor.get("color2", (0.68, 0.85, 0.90))),
        )
    else:  # "solid" with a custom color
        GroundPlane(prim_path="/World/ground", size=floor.get("size_m", 10.0))
        _bind_material(stage, "/World/ground",
                       color_rgb=tuple(floor.get("color", (0.40, 0.40, 0.40))),
                       name_suffix="ground", override=True)

    # ── Counter top slab ───────────────────────────────────────────────────────
    half_h = counter_thickness_m / 2.0
    world.scene.add(VisualCuboid(
        prim_path="/World/counter_top", name="counter_top",
        position=np.array([0.0, 0.0, counter_top_z - half_h]),
        scale=np.array([counter_width_m, counter_depth_m, half_h * 2]),
        color=np.array(counter_color),
    ))

    # ── Cabinet plinth (solid base, floor to underside of counter top) ────────
    plinth_h = counter_top_z - half_h * 2
    world.scene.add(VisualCuboid(
        prim_path="/World/counter_cabinet", name="counter_cabinet",
        position=np.array([0.0, 0.0, plinth_h / 2.0]),
        scale=np.array([counter_width_m - 2 * cabinet_margin_m,
                         counter_depth_m - 2 * cabinet_margin_m, plinth_h]),
        color=np.array(cabinet_color),
    ))

    return counter_top_z


def _generate_checkerboard_png(color1, color2, owner_prim_path, tile_px=128):
    """Copied verbatim from living_room/scene_builder.py — see that file's
    docstring for why each floor prim gets its own physically separate
    texture file (a suspected Kit/Carbonite asset-cache crash trigger when
    two floors bind the same texture file within microseconds of each
    other). kitchen only ever builds one floor, but kept verbatim rather than
    trimmed, per this project's copy-don't-share-across-tasks convention."""
    from PIL import Image

    os.makedirs(_FLOOR_CACHE_DIR, exist_ok=True)
    owner_key = owner_prim_path.strip("/").replace("/", "_")
    color_key = "_".join(f"{c:.3f}" for c in (*color1, *color2))
    path = os.path.join(_FLOOR_CACHE_DIR, f"checker_{owner_key}_{color_key}.png")

    half = tile_px // 2
    arr = np.zeros((tile_px, tile_px, 3), dtype=np.uint8)
    c1 = np.array([min(255, max(0, int(c * 255))) for c in color1], dtype=np.uint8)
    c2 = np.array([min(255, max(0, int(c * 255))) for c in color2], dtype=np.uint8)
    arr[:half, :half] = c1
    arr[half:, half:] = c1
    arr[:half, half:] = c2
    arr[half:, :half] = c2
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def _build_checkerboard_floor(stage, size_m, square_size_m, color1, color2,
                               center_xy=(0.0, 0.0), prim_path="/World/floor"):
    """Copied verbatim from living_room/scene_builder.py."""
    tex_path = _generate_checkerboard_png(color1, color2, prim_path)
    n_tiles = max(1.0, size_m / square_size_m)
    half = size_m / 2.0
    cx, cy = center_xy

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([
        Gf.Vec3f(cx - half, cy - half, 0.0), Gf.Vec3f(cx + half, cy - half, 0.0),
        Gf.Vec3f(cx + half, cy + half, 0.0), Gf.Vec3f(cx - half, cy + half, 0.0),
    ])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateExtentAttr([Gf.Vec3f(cx - half, cy - half, 0.0), Gf.Vec3f(cx + half, cy + half, 0.0)])
    mesh.CreateDoubleSidedAttr(True)
    st_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    st_primvar.Set([(0.0, 0.0), (n_tiles, 0.0), (n_tiles, n_tiles), (0.0, n_tiles)])

    mat_path = f"/World/_Mats/mat_{prim_path.split('/')[-1]}"
    material = UsdShade.Material.Define(stage, mat_path)

    st_reader = UsdShade.Shader.Define(stage, mat_path + "/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex = UsdShade.Shader.Define(stage, mat_path + "/texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex_path)
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        st_reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    surface = UsdShade.Shader.Define(stage, mat_path + "/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")

    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)

    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("none")


# ────────────────────────────────────────────────────────────────────────────────
# Walls — copied verbatim from living_room/scene_builder.py (single room only;
# build_second_room is a living_room-only feature, not copied).
# ────────────────────────────────────────────────────────────────────────────────

_WALL_SIDES = {
    "east":  {"axis": "x", "sign": +1},
    "west":  {"axis": "x", "sign": -1},
    "north": {"axis": "y", "sign": +1},
    "south": {"axis": "y", "sign": -1},
}


def _wall_axis_centers(axis, center):
    cx, cy = center
    return (cx, cy) if axis == "x" else (cy, cx)


def build_walls(stage, walls_cfg, room_size_m, center=(0.0, 0.0), skip_sides=(),
                 sides_override=None):
    """Copied verbatim from living_room/scene_builder.py — see that file for the
    full design rationale (door/window overlay technique, open-door
    structural-gap exception). kitchen's config.yaml never sets an `opening`
    on any side, so only the plain-wall branch actually runs here; kept
    complete (not trimmed) per this project's copy-don't-share convention."""
    if not walls_cfg:
        return
    from isaacsim.core.api.objects import VisualCuboid

    height_m = walls_cfg.get("height_m", 2.5)
    thickness_m = walls_cfg.get("thickness_m", 0.05)
    default_color = tuple(walls_cfg.get("color", (0.88, 0.85, 0.78)))
    door_cfg = walls_cfg.get("door", {}) or {}
    window_cfg = walls_cfg.get("window", {}) or {}
    sides_cfg = (walls_cfg.get("sides", {}) or {}) if sides_override is None else sides_override
    half = room_size_m / 2.0
    cx, cy = center

    for side_name, side_geo in _WALL_SIDES.items():
        if side_name in skip_sides:
            continue
        side_cfg = sides_cfg.get(side_name, {}) or {}
        color = tuple(side_cfg.get("color", default_color))
        axis, sign = side_geo["axis"], side_geo["sign"]
        opening = side_cfg.get("opening")
        is_open_door = bool(opening) and opening.get("type") == "door" and opening.get("open")

        prim_path = f"/World/wall_{side_name}"

        if is_open_door:
            width = door_cfg.get("width_m", 1.0)
            door_height = door_cfg.get("height_m", 2.1)
            u_offset = opening.get("u_offset_m", 0.0)
            _build_wall_with_gap(stage, side_name, axis, sign, half, room_size_m,
                                  thickness_m, height_m, color, u_offset, width,
                                  door_height, center)
        else:
            if axis == "x":
                position = (cx + sign * half, cy, height_m / 2.0)
                scale = (thickness_m, room_size_m, height_m)
            else:
                position = (cx, cy + sign * half, height_m / 2.0)
                scale = (room_size_m, thickness_m, height_m)
            VisualCuboid(
                prim_path=prim_path, name=f"wall_{side_name}",
                position=np.array(position), scale=np.array(scale),
                color=np.array(color),
            )

        if not opening:
            continue
        _build_wall_opening(stage, prim_path, axis, sign, half, thickness_m,
                             opening, door_cfg, window_cfg, center=center)


def _panel_point(axis, depth_coord, u, v):
    if axis == "x":
        return (depth_coord, u, v)
    return (u, depth_coord, v)


def _build_wall_with_gap(stage, side_name, axis, sign, half, room_size_m,
                          thickness_m, height_m, color, gap_u_center, gap_width,
                          gap_height, center):
    from isaacsim.core.api.objects import VisualCuboid

    c_normal, c_u = _wall_axis_centers(axis, center)
    wall_normal_pos = c_normal + sign * half
    u_lo, u_hi = -room_size_m / 2.0, room_size_m / 2.0
    gap_lo, gap_hi = gap_u_center - gap_width / 2.0, gap_u_center + gap_width / 2.0

    def _segment(seg_u_lo, seg_u_hi, seg_v_lo, seg_v_hi, suffix):
        seg_width, seg_height = seg_u_hi - seg_u_lo, seg_v_hi - seg_v_lo
        if seg_width <= 1e-6 or seg_height <= 1e-6:
            return
        u_center = (seg_u_lo + seg_u_hi) / 2.0
        v_center = (seg_v_lo + seg_v_hi) / 2.0
        position = _panel_point(axis, wall_normal_pos, c_u + u_center, v_center)
        scale = ((thickness_m, seg_width, seg_height) if axis == "x"
                 else (seg_width, thickness_m, seg_height))
        VisualCuboid(
            prim_path=f"/World/wall_{side_name}_{suffix}", name=f"wall_{side_name}_{suffix}",
            position=np.array(position), scale=np.array(scale), color=np.array(color),
        )

    _segment(u_lo, gap_lo, 0.0, height_m, "left")
    _segment(gap_hi, u_hi, 0.0, height_m, "right")
    _segment(gap_lo, gap_hi, gap_height, height_m, "top")


def _build_wall_opening(stage, wall_prim_path, axis, sign, half, wall_thickness_m,
                         opening, door_cfg, window_cfg, center=(0.0, 0.0)):
    opening_type = opening.get("type")
    u_offset = opening.get("u_offset_m", 0.0)

    if opening_type == "door":
        width = door_cfg.get("width_m", 1.0)
        height = door_cfg.get("height_m", 2.1)
        margin = door_cfg.get("frame_margin_m", 0.06)
        frame_color = tuple(door_cfg.get("frame_color", (0.30, 0.18, 0.09)))
        center_v = height / 2.0

        if opening.get("open"):
            _build_door_casing(stage, wall_prim_path, axis, sign, half,
                                wall_thickness_m, u_offset, width, height,
                                margin, frame_color, center)
            return

        panel_color = tuple(door_cfg.get("color", (0.42, 0.26, 0.14)))
        _build_rect_overlay(stage, wall_prim_path + "_door_frame", axis, sign,
                             half, wall_thickness_m, 0.015, u_offset, center_v,
                             width + 2 * margin, height + margin, frame_color,
                             center=center)
        _build_rect_overlay(stage, wall_prim_path + "_door", axis, sign,
                             half, wall_thickness_m, 0.03, u_offset, center_v,
                             width, height, panel_color, center=center)
        handle_u = u_offset + width / 2.0 - 0.12
        _build_rect_overlay(stage, wall_prim_path + "_handle", axis, sign,
                             half, wall_thickness_m, 0.05, handle_u, 1.0,
                             0.03, 0.15, frame_color, center=center)
        return

    if opening_type != "window":
        print(f"[scene_builder] WARNING: unknown opening type {opening_type!r} "
              f"on {wall_prim_path}, skipping")
        return

    shape = opening.get("shape", "square")
    size = window_cfg.get("size_m", 1.0)
    sill = window_cfg.get("sill_height_m", 1.0)
    margin = window_cfg.get("frame_margin_m", 0.08)
    pane_color = tuple(window_cfg.get("pane_color", (0.75, 0.87, 0.90)))
    frame_color = tuple(window_cfg.get("frame_color", (0.30, 0.18, 0.09)))
    center_v = sill + size / 2.0
    cross_span = size + margin
    cross_bar_w = 0.04

    if shape == "square":
        _build_rect_overlay(stage, wall_prim_path + "_window_frame", axis, sign,
                             half, wall_thickness_m, 0.015, u_offset, center_v,
                             size + 2 * margin, size + 2 * margin, frame_color,
                             center=center)
        _build_rect_overlay(stage, wall_prim_path + "_window", axis, sign,
                             half, wall_thickness_m, 0.03, u_offset, center_v,
                             size, size, pane_color, center=center)
    elif shape == "circle":
        _build_circle_overlay(stage, wall_prim_path + "_window_frame", axis, sign,
                               half, wall_thickness_m, 0.015, u_offset, center_v,
                               size / 2.0 + margin, frame_color, center=center)
        _build_circle_overlay(stage, wall_prim_path + "_window", axis, sign,
                               half, wall_thickness_m, 0.03, u_offset, center_v,
                               size / 2.0, pane_color, center=center)
    else:
        print(f"[scene_builder] WARNING: unknown window shape {shape!r} "
              f"on {wall_prim_path}, skipping")
        return

    _build_rect_overlay(stage, wall_prim_path + "_window_cross_h", axis, sign,
                         half, wall_thickness_m, 0.045, u_offset, center_v,
                         cross_span, cross_bar_w, frame_color, center=center)
    _build_rect_overlay(stage, wall_prim_path + "_window_cross_v", axis, sign,
                         half, wall_thickness_m, 0.045, u_offset, center_v,
                         cross_bar_w, cross_span, frame_color, center=center)


def _build_door_casing(stage, wall_prim_path, axis, sign, half, wall_thickness_m,
                        u_offset, width, height, margin, color, center):
    jamb_w = margin
    _build_rect_overlay(stage, wall_prim_path + "_casing_left", axis, sign, half,
                         wall_thickness_m, 0.015, u_offset - width / 2.0 - jamb_w / 2.0,
                         height / 2.0, jamb_w, height, color, center=center)
    _build_rect_overlay(stage, wall_prim_path + "_casing_right", axis, sign, half,
                         wall_thickness_m, 0.015, u_offset + width / 2.0 + jamb_w / 2.0,
                         height / 2.0, jamb_w, height, color, center=center)
    _build_rect_overlay(stage, wall_prim_path + "_casing_top", axis, sign, half,
                         wall_thickness_m, 0.015, u_offset, height + jamb_w / 2.0,
                         width + 2 * jamb_w, jamb_w, color, center=center)


def _build_rect_overlay(stage, prim_path, axis, sign, half, wall_thickness_m, gap_m,
                         u_center, v_center, width, height, color, center=(0.0, 0.0)):
    from isaacsim.core.api.objects import VisualCuboid
    c_normal, c_u = _wall_axis_centers(axis, center)
    depth_coord = c_normal + sign * (half - wall_thickness_m / 2.0 - gap_m)
    position = _panel_point(axis, depth_coord, c_u + u_center, v_center)
    panel_thickness = 0.01
    scale = ((panel_thickness, width, height) if axis == "x"
             else (width, panel_thickness, height))
    VisualCuboid(
        prim_path=prim_path, name=prim_path.split("/")[-1],
        position=np.array(position), scale=np.array(scale),
        color=np.array(color),
    )


def _build_circle_overlay(stage, prim_path, axis, sign, half, wall_thickness_m, gap_m,
                           u_center, v_center, radius, color, n_sides=32, center=(0.0, 0.0)):
    c_normal, c_u = _wall_axis_centers(axis, center)
    depth_coord = c_normal + sign * (half - wall_thickness_m / 2.0 - gap_m)
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = []
    for i in range(n_sides):
        theta = 2.0 * math.pi * i / n_sides
        u = c_u + u_center + radius * math.cos(theta)
        v = v_center + radius * math.sin(theta)
        pts.append(Gf.Vec3f(*_panel_point(axis, depth_coord, u, v)))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([n_sides])
    mesh.CreateFaceVertexIndicesAttr(list(range(n_sides)))
    mesh.CreateDoubleSidedAttr(True)
    _bind_material(stage, prim_path, color, prim_path.split("/")[-1], override=True)


# ────────────────────────────────────────────────────────────────────────────────
# Kitchen decor — fridge (real mesh, via place_object/OBJECT_REGISTRY) +
# microwave (plain primitives, no real mesh/texture source exists — see
# OBJECT_REGISTRY's microwave-related comments above).
# ────────────────────────────────────────────────────────────────────────────────

def wall_counter_frame(yaw_deg):
    """
    Unit vectors for a wall counter run: `along` follows its length, `out`
    points away from the wall into the room. yaw_deg=0 means the run
    extends along +X with its back to the +Y (north) wall.
    """
    yaw = math.radians(yaw_deg)
    along = (math.cos(yaw), math.sin(yaw))
    out = (math.sin(yaw), -math.cos(yaw))
    return along, out


def wall_counter_point(wc_cfg, along_m=0.0, out_m=0.0):
    """
    World XY of a point on a wall counter run, offset `along_m` from its
    centre along the run and `out_m` away from the wall. Lets appliances be
    positioned by "how far along the counter" instead of raw world
    coordinates, so they follow the run if it's moved or rotated.
    """
    along, out = wall_counter_frame(wc_cfg.get("yaw_deg", 0.0))
    return (
        wc_cfg["x"] + along_m * along[0] + out_m * out[0],
        wc_cfg["y"] + along_m * along[1] + out_m * out[1],
    )


def _build_disc(stage, prim_path, cx, cy, z, radius, color, n_sides=24):
    """A flat horizontal N-gon disc at height z — used for stove burners.
    Same custom-mesh pattern as _build_circle_overlay, but in the XY plane
    instead of on a wall."""
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = [
        Gf.Vec3f(cx + radius * math.cos(2.0 * math.pi * i / n_sides),
                  cy + radius * math.sin(2.0 * math.pi * i / n_sides), z)
        for i in range(n_sides)
    ]
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([n_sides])
    mesh.CreateFaceVertexIndicesAttr(list(range(n_sides)))
    mesh.CreateExtentAttr([Gf.Vec3f(cx - radius, cy - radius, z),
                            Gf.Vec3f(cx + radius, cy + radius, z)])
    mesh.CreateDoubleSidedAttr(True)
    _bind_material(stage, prim_path, color, prim_path.strip("/").replace("/", "_"),
                   override=True)


def _free_segments(lo, hi, skip_ranges):
    """
    [lo, hi] minus every (a, b) in skip_ranges, returned as a list of
    remaining spans. Used to lay cabinet doors around an appliance set into
    the run (the stove's oven front) instead of drawing doors straight
    through it.
    """
    segments = [(lo, hi)]
    for a, b in sorted(skip_ranges):
        out = []
        for s_lo, s_hi in segments:
            if b <= s_lo or a >= s_hi:      # no overlap
                out.append((s_lo, s_hi))
                continue
            if a > s_lo:
                out.append((s_lo, a))
            if b < s_hi:
                out.append((b, s_hi))
        segments = out
    return segments


def _build_cabinet_doors(box, length_m, door_count, front_out, panel_z, panel_h,
                          door_color, handle_color, seam_m=0.022, sim_app=None,
                          skip_ranges=()):
    """
    Door fronts across a cabinet run's face.

    IMPORTANT sign convention: `front_out` must be POSITIVE. wall_counter_frame's
    `out` vector points AWAY from the wall into the room, so the room-facing
    face of a run of depth d is at out_m = +d/2. Passing -d/2 buries the doors
    behind the carcass, inside the wall, where nothing can see them — which is
    exactly what an earlier version of this file did.

    Each door is drawn twice: a proud outer panel, and a slightly prouder,
    darker inner panel inset from its edges. That two-tone shaker face is what
    actually makes doors legible from across the room — a plain panel
    separated only by a thin seam reads as one flat slab at render distance,
    no matter how dark the carcass behind it is.

    `box` is the caller's local-frame box helper (name, along, out, z, l, d,
    h, colour).
    """
    if not door_count or door_count <= 0:
        return
    target_w = length_m / door_count
    inner_color = tuple(c * 0.78 for c in door_color)

    # Lay doors out per free segment rather than uniformly across the whole
    # run, so an appliance set into the cabinetry (the oven) gets a real gap
    # instead of doors drawn straight through its front. Each segment gets
    # whole doors sized as close to the target width as it can fit.
    placements = []
    for seg_lo, seg_hi in _free_segments(-length_m / 2.0, length_m / 2.0, skip_ranges):
        seg_len = seg_hi - seg_lo
        if seg_len < target_w * 0.4:      # too narrow to read as a door
            continue
        n_seg = max(1, int(round(seg_len / target_w)))
        dw = seg_len / n_seg
        for k in range(n_seg):
            placements.append((seg_lo + dw * (k + 0.5), dw))

    for i, (a, door_w) in enumerate(placements):
        panel_w = door_w - seam_m
        inset = min(0.06, panel_w * 0.16, panel_h * 0.16)
        # Outer door slab, 2cm proud of the carcass.
        box(f"door{i}", a, front_out + 0.010, panel_z,
            panel_w, 0.020, panel_h, door_color)
        # Darker inset centre panel, a further 4mm proud so it isn't hidden.
        box(f"doorpanel{i}", a, front_out + 0.022, panel_z,
            panel_w - inset * 2.0, 0.004, panel_h - inset * 2.0, inner_color)
        # Handle: short vertical bar near the door's outer edge, alternating
        # sides so adjacent doors read as a facing pair.
        side = 1.0 if i % 2 == 0 else -1.0
        box(f"handle{i}", a + side * (panel_w / 2.0 - 0.045), front_out + 0.032,
            panel_z + panel_h * 0.18,
            0.022, 0.022, min(0.16, panel_h * 0.45), handle_color)
        # Tick between doors: this loop authors 3 prims per door and a run
        # can be 8 doors wide, so a whole row lands as one burst of ~50 new
        # prims. living_room hit a Kit/Carbonite async-load assertion from exactly
        # this pattern (see its scene_builder notes) and the documented
        # mitigation is to space creation out with update() calls.
        if sim_app is not None:
            sim_app.update()


def build_wall_counter(stage, x, y, yaw_deg=0.0, length_m=4.5, depth_m=0.65,
                        height_m=0.90, thickness_m=0.04,
                        color=(0.86, 0.84, 0.80),
                        cabinet_color=(0.72, 0.68, 0.62),
                        carcass_color=None,
                        handle_color=(0.55, 0.56, 0.58),
                        door_count=6, toe_kick_m=0.10,
                        prim_path="/World/wall_counter", sim_app=None,
                        skip_ranges=()):
    """
    A run of base cabinets with a countertop, standing against a wall — the
    ordinary kitchen cabinetry the robots' island sits in front of. Built
    from plain VisualCuboids, the same technique living_room uses for its walls,
    doors, windows and table legs: this is ambient set dressing, not a
    classified object.

    (x, y) is the centre of the run's footprint; yaw_deg=0 runs it along X
    with its back to the +Y wall. Returns the countertop's surface z, so
    appliances can be stood on it.

    `cabinet_color` is the DOOR colour; `carcass_color` (default: a darker
    shade of it) is the box behind, which shows through the seams between
    doors and is what makes individual doors visible at all.
    """
    from isaacsim.core.api.objects import VisualCuboid

    along, out = wall_counter_frame(yaw_deg)
    yaw_rad = math.radians(yaw_deg)
    half = yaw_rad / 2.0
    orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    if carcass_color is None:
        carcass_color = tuple(c * 0.45 for c in cabinet_color)

    def _world(along_m, out_m):
        return (x + along_m * along[0] + out_m * out[0],
                y + along_m * along[1] + out_m * out[1])

    # Scale is expressed in the run's own local frame (length along local X,
    # depth along local Y) and then rotated by `orientation`.
    def _box(name, along_m, out_m, z, l, d, h, col):
        wx, wy = _world(along_m, out_m)
        VisualCuboid(
            prim_path=f"{prim_path}_{name}", name=f"{prim_path.split('/')[-1]}_{name}",
            position=np.array([wx, wy, z]), orientation=orientation,
            scale=np.array([l, d, h]), color=np.array(col),
        )

    carcass_h = height_m - thickness_m
    # Carcass occupies the run's FULL depth, so the door fronts land on the
    # run's nominal front face. (Insetting the carcass by the toe kick
    # instead pushed the doors 10cm back, leaving the countertop hanging
    # absurdly far out over them.)
    _box("carcass", 0.0, 0.0, toe_kick_m + (carcass_h - toe_kick_m) / 2.0,
         length_m, depth_m, carcass_h - toe_kick_m, carcass_color)
    # Toe kick: the RECESSED part, set back 6cm from the door face (negative
    # out_m = toward the wall; see _build_cabinet_doors' sign note).
    _box("toekick", 0.0, -0.03, toe_kick_m / 2.0,
         length_m, depth_m - 0.06, toe_kick_m, (0.22, 0.20, 0.18))
    # Countertop: back flush with the carcass, proud of the door fronts.
    _box("top", 0.0, 0.025, height_m - thickness_m / 2.0,
         length_m + 0.02, depth_m + 0.05, thickness_m, color)

    if sim_app is not None:
        sim_app.update()
    _build_cabinet_doors(
        _box, length_m, door_count,
        front_out=depth_m / 2.0,
        panel_z=toe_kick_m + (carcass_h - toe_kick_m) / 2.0,
        panel_h=(carcass_h - toe_kick_m) - 0.03,
        door_color=cabinet_color, handle_color=handle_color,
        sim_app=sim_app, skip_ranges=skip_ranges)

    print(f"[build_wall_counter] {length_m}x{depth_m}x{height_m}m run at ({x}, {y}) "
          f"yaw={yaw_deg}, {door_count} doors, top z={height_m}", flush=True)
    return height_m


def build_wall_cabinets(stage, x, y, yaw_deg=0.0, length_m=4.5, depth_m=0.35,
                         bottom_z=1.50, height_m=0.70,
                         cabinet_color=(0.72, 0.68, 0.62),
                         carcass_color=None,
                         handle_color=(0.55, 0.56, 0.58),
                         door_count=6,
                         prim_path="/World/wall_cabinets", sim_app=None):
    """
    The upper row of wall cabinets, hung above a base run — the second row a
    normal kitchen has over the counter/microwave/stove. Same construction
    and door treatment as build_wall_counter, minus the countertop and toe
    kick, and shallower (real upper cabinets are ~35cm vs ~65cm below).

    (x, y) is the centre of its own footprint. Callers usually derive that
    from the base run so both backs sit flush against the same wall (see
    render_kitchen.py). Returns the cabinets' top z.
    """
    from isaacsim.core.api.objects import VisualCuboid

    along, out = wall_counter_frame(yaw_deg)
    yaw_rad = math.radians(yaw_deg)
    half = yaw_rad / 2.0
    orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    if carcass_color is None:
        carcass_color = tuple(c * 0.45 for c in cabinet_color)

    def _world(along_m, out_m):
        return (x + along_m * along[0] + out_m * out[0],
                y + along_m * along[1] + out_m * out[1])

    def _box(name, along_m, out_m, z, l, d, h, col):
        wx, wy = _world(along_m, out_m)
        VisualCuboid(
            prim_path=f"{prim_path}_{name}", name=f"{prim_path.split('/')[-1]}_{name}",
            position=np.array([wx, wy, z]), orientation=orientation,
            scale=np.array([l, d, h]), color=np.array(col),
        )

    mid_z = bottom_z + height_m / 2.0
    _box("carcass", 0.0, 0.0, mid_z, length_m, depth_m, height_m, carcass_color)
    if sim_app is not None:
        sim_app.update()
    _build_cabinet_doors(
        _box, length_m, door_count,
        front_out=depth_m / 2.0,
        panel_z=mid_z, panel_h=height_m - 0.03,
        door_color=cabinet_color, handle_color=handle_color,
        sim_app=sim_app)

    print(f"[build_wall_cabinets] {length_m}x{depth_m}x{height_m}m at ({x}, {y}) "
          f"yaw={yaw_deg}, {door_count} doors, bottom z={bottom_z}", flush=True)
    return bottom_z + height_m


def build_stove(stage, x, y, top_z, yaw_deg=0.0, width_m=0.76, depth_m=0.58,
                 cabinet_height_m=0.90, cabinet_depth_m=None,
                 oven_top_gap_m=0.06, oven_height_ratio=0.55, prim_path="/World/stove",
                 cooktop_color=(0.10, 0.10, 0.11),
                 burner_color=(0.05, 0.05, 0.05),
                 trim_color=(0.62, 0.63, 0.65)):
    """
    A built-in cooktop + oven front, set into a wall counter run at (x, y).
    `top_z` is the counter surface it's set into; `cabinet_height_m` is that
    run's height, used to place the oven door on the cabinet face below.

    Same plain-primitive approach as build_microwave_prop and the wall
    counter — background set dressing. Burners are flat discs (see
    _build_disc) rather than cylinders, which is plenty at the distance the
    overview camera sees them from.
    """
    from isaacsim.core.api.objects import VisualCuboid

    along, out = wall_counter_frame(yaw_deg)
    yaw_rad = math.radians(yaw_deg)
    half = yaw_rad / 2.0
    orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])

    def _world(along_m, out_m):
        return (x + along_m * along[0] + out_m * out[0],
                y + along_m * along[1] + out_m * out[1])

    def _box(name, along_m, out_m, z, l, d, h, col):
        wx, wy = _world(along_m, out_m)
        VisualCuboid(
            prim_path=f"{prim_path}_{name}", name=f"stove_{name}",
            position=np.array([wx, wy, z]), orientation=orientation,
            scale=np.array([l, d, h]), color=np.array(col),
        )

    # Cooktop panel, sitting just proud of the counter surface.
    _box("cooktop", 0.0, 0.0, top_z + 0.006, width_m, depth_m, 0.012, cooktop_color)
    # Four burners, placed as fractions of the cooktop so they stay inside
    # the panel at any width/depth.
    br = min(width_m, depth_m) * 0.16
    for i, (fa, fo) in enumerate([(-0.25, 0.22), (0.25, 0.22),
                                   (-0.25, -0.22), (0.25, -0.22)]):
        bx, by = _world(fa * width_m, fo * depth_m)
        _build_disc(stage, f"{prim_path}_burner{i}", bx, by, top_z + 0.013,
                     br, burner_color)
    # Oven door on the cabinet face below. It has to land on the RUN's front
    # face, not the cooktop's own (shallower) depth, or it ends up recessed
    # inside the cabinetry. Positive out_m is the room-facing side — see
    # _build_cabinet_doors' sign note.
    if cabinet_depth_m is None:
        cabinet_depth_m = depth_m
    # Hang the oven from just under the countertop rather than measuring up
    # from the floor, which is where a real built-in oven sits and keeps it
    # clear of the toe kick.
    door_h = cabinet_height_m * oven_height_ratio
    door_z = cabinet_height_m - oven_top_gap_m - door_h / 2.0
    front_out = cabinet_depth_m / 2.0
    _box("oven", 0.0, front_out + 0.012, door_z, width_m - 0.04, 0.024, door_h,
         (0.14, 0.14, 0.15))
    _box("oven_window", 0.0, front_out + 0.026, door_z + 0.02,
         width_m - 0.20, 0.010, door_h * 0.45, (0.06, 0.07, 0.08))
    _box("oven_handle", 0.0, front_out + 0.034, door_z + door_h / 2.0 - 0.07,
         width_m - 0.14, 0.028, 0.038, trim_color)

    print(f"[build_stove] {width_m}x{depth_m}m cooktop at ({x}, {y}) on z={top_z}",
          flush=True)


def build_microwave_prop(stage, x, y, yaw_deg,
                          width_m=0.45, depth_m=0.35, height_m=0.28,
                          base_z=0.0,
                          body_color=(0.15, 0.15, 0.16),
                          door_color=(0.08, 0.08, 0.09),
                          window_color=(0.35, 0.45, 0.42)):
    """
    A plain-primitive microwave stand-in: dark body box + inset door panel +
    small glass-green window square. The asset directory this project has
    access to for a microwave contains only 7 untextured STL parts (body,
    button, door, feet x2, handle, window) with no assembly/joint data
    describing how they fit together, and no material/color info at all —
    reconstructing that blind would be fragile for no real payoff, since
    this is pure background set-dressing ("put some ... microwave in the
    background to make it feel like a kitchen"), not a classified/perceived
    object. Built the same way living_room already builds its walls, doors,
    windows, and table legs — plain-color VisualCuboid primitives — which is
    the established precedent for exactly this kind of ambient element (see
    build_walls' door/window overlays above); the "no crude
    primitives" rule is specifically about the object under study, not
    structural/ambient dressing.

    Rests on the surface at base_z (0.0 = the floor; pass a wall counter's
    top z to stand it on the counter instead) at world (x, y), rotated by
    yaw_deg about Z (same orientation-quaternion pattern living_room's
    robot_builder._add_chest_bar already uses for a Z-yaw rotation) so its
    "door" faces the direction implied by yaw_deg.
    """
    from isaacsim.core.api.objects import VisualCuboid

    yaw_rad = math.radians(yaw_deg)
    half = yaw_rad / 2.0
    orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)  # local +X ("door-facing") -> world

    VisualCuboid(
        prim_path="/World/microwave_body", name="microwave_body",
        position=np.array([x, y, base_z + height_m / 2.0]),
        orientation=orientation,
        scale=np.array([depth_m, width_m, height_m]),
        color=np.array(body_color),
    )
    door_offset = depth_m / 2.0 * 0.98  # flush with the front face
    VisualCuboid(
        prim_path="/World/microwave_door", name="microwave_door",
        position=np.array([x + door_offset * fx, y + door_offset * fy, base_z + height_m / 2.0]),
        orientation=orientation,
        scale=np.array([depth_m * 0.05, width_m * 0.85, height_m * 0.75]),
        color=np.array(door_color),
    )
    window_offset = depth_m / 2.0
    VisualCuboid(
        prim_path="/World/microwave_window", name="microwave_window",
        position=np.array([x + window_offset * fx, y + window_offset * fy, base_z + height_m * 0.55]),
        orientation=orientation,
        scale=np.array([depth_m * 0.02, width_m * 0.5, height_m * 0.4]),
        color=np.array(window_color),
    )



def _generate_wood_texture(tile_px=256, seed=20260906):
    """
    Procedural wood-grain texture for the counter's centre cutting board.
    Same generate-PNG-then-UV-texture technique as the checkerboard floor
    and the bread slices — no real cutting-board mesh exists in any
    reachable asset source (the `reference_white_cutting_board_flat*`
    entries in the shared asset library contain only a model.xml, no
    geometry), and a board is set dressing / a work surface rather than a
    classified object, so a textured primitive is the right call here (same
    reasoning as the microwave; see build_microwave_prop).

    Grain runs along the U axis: a warm base, long streaks of varying
    lightness, and a few darker grain lines on top.
    """
    from PIL import Image

    os.makedirs(_FLOOR_CACHE_DIR, exist_ok=True)
    path = os.path.join(_FLOOR_CACHE_DIR, "wood_board.png")
    if os.path.exists(path):
        return path

    rng = np.random.default_rng(seed)
    base = np.array([158, 108, 58], dtype=np.float64)          # warm mid-brown
    arr = np.tile(base, (tile_px, tile_px, 1))

    # Long horizontal streaks: one lightness offset per row, smoothed along V
    # so neighbouring rows stay related and it reads as grain, not noise.
    row_shift = rng.normal(0.0, 10.0, size=tile_px)
    kernel = np.ones(9) / 9.0
    row_shift = np.convolve(row_shift, kernel, mode="same")
    arr += row_shift[:, None, None]

    # A few darker grain lines.
    for _ in range(14):
        row = int(rng.integers(0, tile_px))
        width = int(rng.integers(1, 4))
        darken = rng.uniform(18.0, 38.0)
        lo, hi = max(0, row - width), min(tile_px, row + width)
        arr[lo:hi] -= darken

    # Slight per-pixel fibre noise.
    arr += rng.normal(0.0, 2.5, size=arr.shape)

    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path)
    return path


def build_plate(stage, prim_path, x, y, top_z, radius_m=0.18, thickness_m=0.018,
                 color=(0.88, 0.88, 0.92), n_sides=48, lift_m=_COPLANAR_LIFT_M,
                 base_radius_ratio=0.72):
    """
    A round plate resting on the surface at `top_z` — one per ingredient
    zone, with that zone's items arranged on it.

    Built as a closed N-gon FRUSTUM (narrow base, wider top) rather than a
    plain cylinder: the sloped side wall catches the light and gives the
    plate a readable silhouette. A flat disc of near-counter colour renders
    as a featureless smudge — measured at ~214 sRGB against a ~233 counter,
    i.e. it read as a stain rather than an object. `base_radius_ratio`
    controls how pronounced that taper is.

    Authored directly as a mesh rather than via an isaacsim VisualCylinder:
    custom meshes are the pattern already proven throughout this file (the
    floor quad, the wall discs, the bread box), and this one can be verified
    against a plain USD stage without Isaac Sim running.

    Returns the plate's upper surface z (already including the small
    anti-z-fighting lift), which is what ingredients should then be placed
    on so they sit ON the plate rather than through it.
    """
    top_z = top_z + lift_m       # see _COPLANAR_LIFT_M
    half_n = n_sides
    base_r = radius_m * base_radius_ratio
    pts = []
    for i in range(half_n):
        th = 2.0 * math.pi * i / half_n
        pts.append(Gf.Vec3f(x + base_r * math.cos(th),
                             y + base_r * math.sin(th), top_z))        # narrow base ring
    for i in range(half_n):
        th = 2.0 * math.pi * i / half_n
        pts.append(Gf.Vec3f(x + radius_m * math.cos(th),
                             y + radius_m * math.sin(th),
                             top_z + thickness_m))                      # wider top ring

    counts = []
    indices = []
    # Bottom cap (reversed winding so it faces down), top cap.
    counts.append(half_n)
    indices.extend(reversed(range(half_n)))
    counts.append(half_n)
    indices.extend(range(half_n, 2 * half_n))
    # Side quads.
    for i in range(half_n):
        j = (i + 1) % half_n
        counts.append(4)
        indices.extend([i, j, half_n + j, half_n + i])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(x - radius_m, y - radius_m, top_z),
                            Gf.Vec3f(x + radius_m, y + radius_m, top_z + thickness_m)])
    mesh.CreateDoubleSidedAttr(True)
    _bind_material(stage, prim_path, color, prim_path.strip("/").replace("/", "_"),
                   override=True)
    _add_semantics(stage, prim_path, "plate")
    return top_z + thickness_m


def build_spoilage_spots(stage, item_prim_path, total_scale, spots=14,
                          radius_m=0.005, color=(0.06, 0.05, 0.04), seed=0,
                          sink=0.4, upper_bias=0.7, radius_jitter=0.35,
                          label=None):
    """
    Scatter small dark "mould" spots over an already-placed ingredient, to
    make it read as SPOILED. Entirely optional — nothing calls this unless a
    config.yaml ingredient entry carries a `spoiled:` block (see that file's
    ingredients: comment). Fresh produce is the default everywhere.

    Why geometry and not a painted texture: this project has never pinned
    down which V-direction convention Isaac Sim's OBJ importer uses (the
    living room's battery hit exactly this), so choosing where
    a spot lands by editing the mesh's UV-mapped diffuse texture would be an
    unverified guess — the spots could end up on the underside. Small
    spheres placed at explicit, independently-checkable coordinates sidestep
    the question completely, the same reasoning that made Env1's battery
    markings real geometry rather than a printed texture.

    The spots are authored as CHILDREN of `item_prim_path`, in that prim's
    own local (pre-scale) space, so they inherit its translate/rotate/scale
    and stay correctly sized and attached if the item's `scale` is changed
    in config.yaml. That is also why they need `total_scale` (the item's
    registry scale x its config scale_mult): `radius_m` is a real-world
    size, so it has to be divided back down into local units. Being children
    of the item prim also means the segmentation annotator already counts
    them as part of it (render_dataset._seg_ids_for matches a prim path that
    is a child of the object's), so a spoiled item's pixel count doesn't
    drop just because spots cover some of it.

    stage:          the USD stage.
    item_prim_path: the prim returned by place_object().
    total_scale:    registry `scale` x the per-item scale_mult actually used.
    spots:          how many spots to scatter.
    radius_m:       spot radius in REAL-WORLD metres (before local conversion).
    color:          RGB of the spots; near-black by default.
    seed:           RNG seed — deterministic, so re-running a render gives
                    the identical arrangement rather than reshuffling it.
    sink:           fraction of a spot's radius pushed below the surface, so
                    it reads as a blemish on the skin and not a ball resting
                    on it.
    upper_bias:     0..1, how strongly spots favour the upper hemisphere.
                    The zone camera looks DOWN at the item, so spots on the
                    underside would be invisible and wasted. 0 = spread over
                    the whole surface, 1 = strictly the top half.
    radius_jitter:  +/- fractional variation in spot size, so they don't
                    read as a regular pattern of identical dots.
    label:          semantic label to tag the spots with (defaults to
                    whatever the item prim itself is already labelled).

    Returns the spoilage group's prim path, or None if the item's bounds
    could not be measured (nothing is authored in that case).
    """
    if total_scale <= 0:
        print(f"[spoilage] WARNING: non-positive total_scale={total_scale} for "
              f"{item_prim_path}; skipping spots.", flush=True)
        return None

    item_prim = stage.GetPrimAtPath(item_prim_path)
    if not item_prim.IsValid():
        print(f"[spoilage] WARNING: {item_prim_path} does not exist; skipping spots.",
              flush=True)
        return None

    # The item's extent in its OWN local space — i.e. ignoring the prim's own
    # translate/rotate/scale, which is exactly the frame the child spots will
    # be authored in.
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng_box = cache.ComputeUntransformedBound(item_prim).ComputeAlignedRange()
    if rng_box.IsEmpty():
        print(f"[spoilage] WARNING: {item_prim_path} has an empty bound "
              f"(mesh not composed yet?); skipping spots.", flush=True)
        return None

    mn, mx = rng_box.GetMin(), rng_box.GetMax()
    cx, cy, cz = [(mn[i] + mx[i]) / 2.0 for i in range(3)]
    ax, ay, az = [max((mx[i] - mn[i]) / 2.0, 1e-9) for i in range(3)]
    r_local = radius_m / float(total_scale)

    group_path = item_prim_path + "/spoilage"
    UsdGeom.Xform.Define(stage, group_path)

    rand = np.random.default_rng(seed)
    lo_cos = -(1.0 - min(max(upper_bias, 0.0), 1.0))   # 1.0 -> top half only
    made = 0
    for i in range(int(spots)):
        cos_t = float(rand.uniform(lo_cos, 1.0))
        sin_t = math.sqrt(max(1.0 - cos_t * cos_t, 0.0))
        phi = float(rand.uniform(0.0, 2.0 * math.pi))
        # Unit-sphere direction, then stretched onto the item's own ellipsoid.
        ux, uy, uz = sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t
        r_i = r_local * float(rand.uniform(1.0 - radius_jitter, 1.0 + radius_jitter))
        # Pull the centre inward by `sink` of the radius so the sphere is
        # partly buried in the surface instead of sitting proud of it.
        px = cx + ux * max(ax - sink * r_i, 0.0)
        py = cy + uy * max(ay - sink * r_i, 0.0)
        pz = cz + uz * max(az - sink * r_i, 0.0)

        spot_path = f"{group_path}/spot_{i:02d}"
        sph = UsdGeom.Sphere.Define(stage, spot_path)
        sph.CreateRadiusAttr(float(r_i))
        sph.CreateExtentAttr([Gf.Vec3f(-r_i, -r_i, -r_i), Gf.Vec3f(r_i, r_i, r_i)])
        UsdGeom.Xform(sph.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(px, py, pz))
        _bind_material(stage, spot_path, color,
                       spot_path.strip("/").replace("/", "_"), override=True)
        made += 1

    if label is None:
        label = item_prim_path.rstrip("/").split("/")[-1]
    _add_semantics(stage, group_path, label)
    print(f"[spoilage] {item_prim_path}: {made} spot(s), "
          f"real radius ~{radius_m * 1000:.1f}mm (local {r_local:.4f}), seed={seed}",
          flush=True)
    return group_path


def build_cutting_board(stage, x, y, top_z, width_m, depth_m, thickness_m,
                         yaw_deg=0.0, prim_path="/World/center_board",
                         lift_m=_COPLANAR_LIFT_M):
    """
    A wooden board laid on the counter at (x, y) — the shared assembly
    surface in the middle of the counter where the sandwich comes together.

    top_z is the surface the board RESTS on (the counter top), so the board
    sits on top of it rather than being sunk into it. Returns the board's
    own upper surface z, so callers can stack things on the board if they
    ever want to.
    """
    half = (width_m / 2.0, depth_m / 2.0, thickness_m / 2.0)
    top_z = top_z + lift_m       # see _COPLANAR_LIFT_M
    xform = UsdGeom.Xform.Define(stage, prim_path)
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, top_z + thickness_m / 2.0))
    if yaw_deg:
        xform.AddRotateZOp().Set(float(yaw_deg))

    _build_textured_box(stage, prim_path + "/geom", half, _generate_wood_texture())
    _add_semantics(stage, prim_path, "cutting_board")
    _add_semantics(stage, prim_path + "/geom", "cutting_board")
    print(f"[build_cutting_board] {width_m}x{depth_m}x{thickness_m}m at "
          f"({x}, {y}), resting on z={top_z}", flush=True)
    return top_z + thickness_m


def _make_uv_texture_material(stage, mat_path, texture_path):
    """
    Bind a UsdUVTexture-backed UsdPreviewSurface at mat_path, reading
    texture_path with per-face-corner UVs (see _build_textured_box). Same
    shader graph shape as _build_checkerboard_floor's material, factored out
    since the box has 6 faces of its own UVs instead of one flat quad's.
    """
    material = UsdShade.Material.Define(stage, mat_path)

    st_reader = UsdShade.Shader.Define(stage, mat_path + "/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    tex = UsdShade.Shader.Define(stage, mat_path + "/texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_path)
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        st_reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    surface = UsdShade.Shader.Define(stage, mat_path + "/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material


def _build_textured_box(stage, prim_path, half_extents, texture_path):
    """
    An 8-vertex, 6-quad-face box mesh, centered on its own local origin,
    with the same texture UV-mapped onto every face (uniform tiling per
    face — good enough for a bread-crumb/crust pattern, no need for a
    proper unwrap). Used for the bread primitives (see OBJECT_REGISTRY).
    """
    hx, hy, hz = half_extents
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = [
        Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, -hy, -hz), Gf.Vec3f(hx, hy, -hz), Gf.Vec3f(-hx, hy, -hz),
        Gf.Vec3f(-hx, -hy, hz), Gf.Vec3f(hx, -hy, hz), Gf.Vec3f(hx, hy, hz), Gf.Vec3f(-hx, hy, hz),
    ]
    mesh.CreatePointsAttr(pts)
    face_vertex_indices = [
        0, 1, 2, 3,   # bottom (-Z)
        7, 6, 5, 4,   # top (+Z)
        4, 5, 1, 0,   # -Y side
        5, 6, 2, 1,   # +X side
        6, 7, 3, 2,   # +Y side
        7, 4, 0, 3,   # -X side
    ]
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(face_vertex_indices)
    mesh.CreateExtentAttr([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)])
    mesh.CreateDoubleSidedAttr(True)

    st_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    st_primvar.Set(uv_quad * 6)

    mat_path = f"/World/_Mats/mat_{prim_path.strip('/').replace('/', '_')}"
    material = _make_uv_texture_material(stage, mat_path, texture_path)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)


# ────────────────────────────────────────────────────────────────────────────────
# Materials / semantics — copied verbatim from living_room/scene_builder.py
# ────────────────────────────────────────────────────────────────────────────────

def _bind_material(stage, xform_prim_path, color_rgb, name_suffix,
                    override=False):
    strength = (UsdShade.Tokens.strongerThanDescendants if override
                else UsdShade.Tokens.weakerThanDescendants)

    mat_path = f"/World/_Mats/mat_{name_suffix}"
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*color_rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), "surface")
    prim = stage.GetPrimAtPath(xform_prim_path)
    UsdShade.MaterialBindingAPI(prim).Bind(material, bindingStrength=strength)


def _add_semantics(stage, prim_path, label):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"[scene_builder] WARNING: prim not valid for semantics: {prim_path}")
        return
    try:
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, "class")
        return
    except (ImportError, Exception):
        pass
    try:
        from pxr import Semantics
        sem_api = Semantics.SemanticsAPI.Apply(prim, "class")
        sem_api.CreateSemanticTypeAttr().Set("class")
        sem_api.CreateSemanticDataAttr().Set(label)
    except Exception as exc:
        print(f"[scene_builder] WARNING: could not add semantics to {prim_path}: {exc}")


# ────────────────────────────────────────────────────────────────────────────────
# place_object — same shape/contract as living_room's, plus one small
# additive extension: an optional per-call `extra_yaw_deg` (see config.yaml's
# ingredients: comment for why this exists and why the default config
# doesn't currently need it). It also used to carry a `procedural` registry
# branch for the primitive bread boxes; that went away on 2026-09-16 when
# bread became a real mesh, so every registry entry now references a file.
# ────────────────────────────────────────────────────────────────────────────────

def place_object(stage, object_id, prim_path="/World/object", ox=0.0, oy=0.0,
                  table_top_z=None, scale_mult=1.0, extra_yaw_deg=0.0,
                  color=None, color_override=None):
    """
    Place object_id at (ox, oy) on the counter (or floor, for decor items
    passing table_top_z=0.0 — same dual use living_room's place_object already
    supports for its second_room toys).

    USD Xform hierarchy:
        prim_path       (Xform — Translate, optional RotateZ/RotateX/RotateY, Scale)
        prim_path/geom  (Xform referencing the registry entry's external mesh)

    extra_yaw_deg: an EXTRA RotateZ (about the item's own local origin,
    applied before any registry rot_y/rot_x) — 0.0 by default, meaning no
    behavior change from a plain living_room-style call. See config.yaml's
    ingredients: comment for when this is actually needed.

    color / color_override: per-call overrides of the registry entry's own
    values (None = use the registry's). Setting color_override=True makes
    the solid colour win over the mesh's baked material.

    Returns prim_path. Raises FileNotFoundError if the entry's mesh is
    missing.
    """
    if table_top_z is None:
        table_top_z = COUNTER_TOP_Z_DEFAULT
    spec = OBJECT_REGISTRY[object_id]
    mesh_path = spec.get("mesh")
    if not mesh_path or not os.path.exists(mesh_path):
        raise FileNotFoundError(
            f"[scene_builder] Mesh not found for '{object_id}': {mesh_path}")

    base_scale = spec.get("scale", (1.0, 1.0, 1.0))
    scale = tuple(s * scale_mult for s in base_scale)
    z_offset = spec.get("z_offset", 0.0) * scale_mult
    rot_x = spec.get("rot_x_deg", 0.0)
    rot_y = spec.get("rot_y_deg", 0.0)
    # color / color_override default to the registry entry's own values but
    # can be overridden per call — used to force the fridge to a silver
    # finish, since its MTL texture renders near-black (see config.yaml's
    # decor.fridge). color_override=True binds strongerThanDescendants so
    # the solid colour wins over the mesh's own material.
    if color is None:
        color = spec.get("color", (0.7, 0.7, 0.7))
    if color_override is None:
        color_override = spec.get("color_override", False)

    xform = UsdGeom.Xform.Define(stage, prim_path)
    xform.AddTranslateOp().Set(Gf.Vec3d(ox, oy, table_top_z + z_offset))
    if extra_yaw_deg:
        xform.AddRotateZOp().Set(float(extra_yaw_deg))
    if rot_y != 0.0:
        xform.AddRotateYOp().Set(float(rot_y))
    if rot_x != 0.0:
        xform.AddRotateXOp().Set(float(rot_x))
    if any(s != 1.0 for s in scale):
        xform.AddScaleOp().Set(Gf.Vec3f(*scale))

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(mesh_path)

    geom_root = stage.GetPrimAtPath(geom_path)
    mesh_count = 0
    for p in Usd.PrimRange(geom_root):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
            mesh_count += 1
    print(f"[place_object] '{object_id}': {mesh_count} mesh prim(s), "
          f"color_override={color_override}", flush=True)
    _bind_material(stage, prim_path, color, object_id, override=color_override)

    _add_semantics(stage, prim_path, object_id)
    _add_semantics(stage, geom_path, object_id)

    return prim_path
