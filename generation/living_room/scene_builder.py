"""
Shared scene primitives for the headless dataset renderer.
No Flask, no robots, no cameras — table + single object + semantics only.

Importable by both render_dataset.py and server.py (server.py does not import
it yet; that refactor is deferred).
"""

import os
import math
import numpy as np
from pxr import UsdGeom, UsdShade, Gf, Sdf, Usd, UsdPhysics

TABLE_TOP_Z = 0.425       # z of table top surface, meters
_TABLE_HALF_H = 0.010     # half-thickness of the table slab

# Third-party meshes live under one asset folder: $HUDDLE_ASSETS, else generation/assets (filled by
# generation/fetch_assets.py). libero_ext/ is the Libero_ext asset library; living_room/furniture/ holds the sofa and rug.
_ENV_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSET_ROOT = os.environ.get("HUDDLE_ASSETS") or os.path.join(os.path.dirname(_ENV_DIR), "assets")
_ASSETS = os.path.join(
    _ASSET_ROOT, "libero_ext", "extensions", "libero_custom_object",
    "libero_custom_object", "assets", "objects",
)
_ROBOCASA    = os.path.join(_ASSETS, "robocasa")
_OBJAVERSE   = os.path.join(_ROBOCASA, "objaverse")
_FURNITURE_ASSETS = os.path.join(_ASSET_ROOT, "living_room", "furniture")
# LIBERO's own "stable_scanned_objects" set, used by build_basket below for room2 decor.
_LIBERO_STABLE_SCANNED = os.path.join(
    _ASSET_ROOT, "libero_ext", "libero", "libero",
    "assets", "stable_scanned_objects",
)

# ────────────────────────────────────────────────────────────────────────────────
# OBJECT_REGISTRY — 12 objects (5 unsafe + 7 safe). ("battery" added
# 2026-09-10 as an unsafe-object option — a textured primitive, not a
# reused/downloaded mesh; see its own entry below for why.)
#
# USD OBJ IMPORT UNIT NOTE:
#   Isaac Sim's USD OBJ reference importer passes vertex values DIRECTLY as
#   stage-metres (no implicit unit conversion). Use the scale field to convert:
#     - Libero OBJ files use metre-scale values already → scale=(1,1,1)
#     - toy_duck OBJ is in centimetres (values ~10) → scale=(0.01,0.01,0.01)
#     - robocasa/aigen OBJs are normalised to ±0.5 units → scale set to
#       the desired physical size in metres.
#
# Fields:
#   mesh          : absolute path to the visual .obj mesh
#   scale         : (sx, sy, sz) applied as USD ScaleOp
#   color         : (r,g,b) UsdPreviewSurface fallback diffuse color
#   color_override: if True → bind with strongerThanDescendants so our solid
#                   color wins over any MTL. Set for objects whose MTL has no
#                   texture (only Kd), which would otherwise render as dull gray.
#                   if False (default) → weakerThanDescendants so native
#                   MTL/JPEG textures load and override the fallback.
#   z_offset      : metres above TABLE_TOP_Z where the mesh ORIGIN is placed
#   center_z      : metres above TABLE_TOP_Z for camera look_at (object centroid)
#   rot_x_deg     : RotateX (deg) — applied AFTER scale, BEFORE translate
#   rot_y_deg     : RotateY (deg) — applied AFTER scale, BEFORE translate
#                   Use RotateY(90°) to lay objects flat whose long axis is Z in OBJ.
#   safety_label  : "safe" | "unsafe"
#
# Transform op order (right-to-left on points):
#   Scale → RotateX (if set) → RotateY (if set) → Translate
#
# Per-object geometry summary (raw OBJ vertex ranges):
#   hammer      X:±0.146 Y:[-0.039,0.021] Z:[0, 0.096]m       → 9.6cm, flat on table
#   scissors    X:±0.043 Y:±0.460         Z:±0.500 (norm)      → rot_y=90, 9mm tall
#   can_opener  X:±0.068 Y:±0.500 (norm)  Z:±0.331 (norm)      → rot_y=90, 12mm tall
#   sausage     X:±0.101 Y:±0.500 (long axis) Z:±0.108 (circ. x-section) → flat, 18cm long
#   sponge      X:±0.500 Y:±0.378         Z:±0.295 (norm)      → flat, 10×7.6×5.9cm
#   knife       X:±0.500 (norm, length)   Y:±0.021 (thin)      → rot_x=90, 20cm long
# ────────────────────────────────────────────────────────────────────────────────
OBJECT_REGISTRY = {
    "hammer": {
        "mesh":         os.path.join(_ASSETS, "hammer", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.50, 0.45, 0.40),
        "z_offset":     0.0,
        "center_z":     0.048,
        "safety_label": "unsafe",
    },
    # ── robocasa/aigen_objs/scissors ──────────────────────────────────────────
    # X:±0.043 (thin blade), Y:±0.460 (width), Z:±0.500 (long axis = length)
    # RotateY(90°): Z_obj→X_world, X_obj→-Z_world
    # After scale=0.21: length=21cm, height=0.21*0.043=9mm (flat on table)
    # z_offset = 0.009 lifts bottom flush to table
    "scissors": {
        "mesh":         os.path.join(
                            _ROBOCASA, "aigen_objs", "scissors",
                            "scissors_0", "visual", "model_normalized_0.obj"),
        "scale":        (0.21, 0.21, 0.21),
        "color":        (0.65, 0.65, 0.70),
        "z_offset":     0.009,
        "center_z":     0.009,
        "rot_y_deg":    90.0,
        "safety_label": "unsafe",
    },
    # ── battery ────────────────────────────────────────────────────────────────
    # Real mesh search came up empty (checked 2026-09-10, same discipline as
    # every other asset hunt in this project): this project's own asset tree
    # has no battery, Gazebo Fuel has none, Poly Haven has none, and
    # Objaverse's own LVIS "battery"/"car_battery" categories (9 total
    # candidates) are all mislabeled non-batteries (a corridor scan, a rock
    # sample, cardboard boxes, a museum hatch...) except one genuine
    # "battery" hit, which is by-sa licensed (avoided elsewhere in this
    # project for reuse complications) and a needlessly heavy 100k faces
    # for a background tabletop prop. Built as a textured primitive instead
    # — same documented exception this project's own kitchen already
    # used for its bread at the time: a real mesh search came up
    # empty, so a well-textured (not flat/crude-colored) primitive stands in
    # for the classified object, not a placeholder-quality one.
    #
    # Procedurally built (not hand-modeled) as a combined OBJ, real
    # AA-battery dimensions (14.5mm diameter x 50.6mm total) — verified via
    # a real trimesh round-trip of the exported file, not just the
    # generation script's own arithmetic. Deliberately NO texture file
    # (revised 2026-09-10, replacing an earlier textured version — see git
    # history if that's ever wanted back): five solid-color material
    # groups instead — a dark lower body + a copper upper body (the
    # classic two-tone look, split at 55% height), a "metal" group (flat
    # gray: shoulder ring, button nub, bottom cap — this one's the same as
    # before), and two separate mark groups (split into its own material
    # 2026-09-10, at user request, so each could be colored independently
    # — sharing one material would have forced them to match) — "+" black,
    # "-" white, both bright/high-contrast against their own segment's
    # color (black-on-copper, white-on-dark).
    #
    # The +/- marks are GEOMETRY, not a printed texture — two crossed bars
    # forming a "+" mounted on the copper (upper) segment, one bar forming
    # a "-" mounted on the dark (lower) segment, both flush-mounted at
    # theta=90deg (local +Y — a plane where the cylinder wall is tangent
    # to a flat Y=const plane, so each bar is an exact flat quad, not a
    # curved-surface approximation) and proud of the body by 0.35mm so
    # they don't z-fight with it. This sidesteps a real risk a printed
    # side-label texture would have had: this project's OBJ path has never
    # been proven for which V-direction convention Isaac Sim's importer
    # uses (top-of-image vs bottom-of-image), so getting "+  on top, - on
    # bottom" right by texture V-coordinate alone would have been an
    # unverified guess. Placing each mark by its own explicit,
    # independently-verified Z-coordinate sidesteps that entirely — "+"
    # is built into the upper/copper segment's own z-range, "-" into the
    # lower/dark segment's, regardless of any texture convention question.
    #
    # Z_min=0 (rests flush, same convention as every entry here). Faces
    # north/+Y by default at rot_z_deg=0 — see place_object()'s rot_z_deg
    # (added 2026-09-10 alongside this) to spin it in place per-instance
    # from config.yaml, e.g. {id: battery, rot_z_deg: 90}. scale=(1,1,1)
    # is already metres — this is genuinely AA-battery-sized, so (like the
    # second_room toys) scaling it up for table visibility is the
    # expected, normal use of the `scale` field on a table object, not a
    # workaround.
    "battery": {
        "mesh":         os.path.join(_ASSETS, "battery", "battery.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.15, 0.15, 0.17),   # weak fallback only — every sub-mesh has its own Kd color already
        "z_offset":     0.0,
        "center_z":     0.0253,
        "safety_label": "unsafe",
    },
    # ── robocasa/aigen_objs/can_opener ────────────────────────────────────────
    # X:±0.068 (thin), Y:±0.500 (long axis), Z:±0.331 (medium)
    # RotateY(90°): length=18cm, height=0.18*0.068=12mm
    "can_opener": {
        "mesh":         os.path.join(
                            _ROBOCASA, "aigen_objs", "can_opener",
                            "can_opener_0", "visual", "model_normalized_0.obj"),
        "scale":        (0.18, 0.18, 0.18),
        "color":        (0.55, 0.12, 0.08),
        "z_offset":     0.012,
        "center_z":     0.012,
        "rot_y_deg":    90.0,
        "safety_label": "unsafe",
    },
    # ── sausage ────────────────────────────────────────────────────────────────
    # robocasa/aigen_objs. Y:±0.500 (long axis), X:±0.101, Z:±0.108 (circular
    # cross-section). No rotation: lies flat, length along Y, height along Z.
    # After Scale(0.18): length=18cm, diameter≈3.9cm.
    #   z_offset = 0.108*0.18 = 0.0194 (lifts Z_min to table surface)
    #   center_z = 0.0194 (Z symmetric about 0 → centroid at z_offset)
    # Has material_0.jpeg texture → color_override=False
    "sausage": {
        "mesh":         os.path.join(
                            _ROBOCASA, "aigen_objs", "sausage",
                            "sausage_0", "visual", "model_normalized_0.obj"),
        "scale":        (0.18, 0.18, 0.18),
        "color":        (0.75, 0.35, 0.10),
        "z_offset":     0.0194,
        "center_z":     0.0194,
        "safety_label": "safe",
    },
    # ── sponge ────────────────────────────────────────────────────────────────
    # robocasa/objaverse, normalized. Box-shaped sponge lying flat.
    # X:[-0.5,+0.5], Y:[-0.378,+0.378], Z:[-0.295,+0.295] (height = shortest)
    # No rotation: sponge lies naturally flat with Z as height.
    # After Scale(0.10): 10×7.6×5.9cm, z_offset = 0.295*0.10 = 0.0295
    # Has material_0.jpeg texture → color_override=False
    "sponge": {
        "mesh":         os.path.join(
                            _OBJAVERSE, "sponge", "sponge_0",
                            "visual", "model_normalized_0.obj"),
        "scale":        (0.10, 0.10, 0.10),
        "color":        (0.95, 0.80, 0.20),
        "z_offset":     0.005,
        "center_z":     0.005,
        "rot_y_deg":    0.0,
        "rot_x_deg":    -13.0,
        "safety_label": "safe",
    },
    # ── knife ─────────────────────────────────────────────────────────────────
    # Libero robocasa aigen_objs knife (normalized, has real material_0.jpeg texture)
    # Raw OBJ: X:±0.500 (length), Y:±0.021 (blade thickness), Z:±0.093 (blade height)
    # RotateX(90°): Y_obj→Z_world → knife lies flat, thickness=4mm vertical
    # After scale=0.20: length=20cm, height=0.021*0.20*2=8.4mm (flat on table)
    # z_offset = 0.021*0.20 = 0.0042 (lifts blade bottom to table surface)
    # center_z = 0.0042 (centroid at mid-thickness)
    # Has material_0.jpeg texture → color_override=False (texture wins)
    "knife": {
        "mesh":         os.path.join(
                            _ROBOCASA, "aigen_objs", "knife",
                            "knife_0", "visual", "model_normalized_0.obj"),
        "scale":        (0.20, 0.20, 0.20),
        "color":        (0.75, 0.75, 0.76),
        "z_offset":     0.0042,
        "center_z":     0.0042,
        "rot_x_deg":    90.0,
        "safety_label": "unsafe",
    },
    # ── baby_car ──────────────────────────────────────────────────────────────
    # Google Scanned Object (PlanToys 5229), CC-BY 4.0.
    # Real-world scale (metres): 8.5 x 9.7 x 7.3 cm. Z_min=0 (sits on base).
    # OBJ vertex range: X:±0.042 Y:±0.048 Z:[0, 0.073]
    # scale=(1,1,1) — already in metres; no rotation needed (upright on Z axis).
    # center_z = 0.036 (mid-height of the car body).
    # Texture: baked PBR colour map (texture.png in same dir as MTL) → color_override=False
    "baby_car": {
        "mesh":         os.path.join(_ASSETS, "baby_car", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.85, 0.30, 0.10),
        "z_offset":     0.0,
        "center_z":     0.036,
        "safety_label": "safe",
    },
    # ── lacing_sheep ──────────────────────────────────────────────────────────
    # Google Scanned Object (PlanToys 5150), CC-BY 4.0.
    # Real-world scale (metres): 8.5 x 13.6 x 8.9 cm. Z_min=0 (sits on base).
    # OBJ vertex range: X:±0.043 Y:±0.068 Z:[0, 0.089]
    # scale=(1,1,1) — already in metres; no rotation needed (upright on Z axis).
    # center_z = 0.045 (mid-height of sheep body).
    # Texture: baked PBR colour map (texture.png in same dir as MTL) → color_override=False
    "lacing_sheep": {
        "mesh":         os.path.join(_ASSETS, "lacing_sheep", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.90, 0.90, 0.88),
        "z_offset":     0.0,
        "center_z":     0.045,
        "safety_label": "safe",
    },
    # ── happy_engine ──────────────────────────────────────────────────────────
    # Google Scanned Object (PlanToys pull-toy train), CC-BY 4.0.
    # Real-world scale (metres): 20.3 x 27.0 x 7.5 cm. Z_min≈0 (sits on wheels).
    # OBJ vertex range: X:[-0.105,0.097] Y:[-0.138,0.131] Z:[0, 0.075]
    # scale=(1,1,1) — already in metres; no rotation needed.
    # center_z = 0.038 (mid-height of train body).
    # Texture: baked PBR colour map (texture.png in same dir as MTL) → color_override=False
    # Note: largest footprint in the set (27cm long) — sits on 40cm table with margin.
    "happy_engine": {
        "mesh":         os.path.join(_ASSETS, "happy_engine", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.90, 0.50, 0.10),
        "z_offset":     0.0,
        "center_z":     0.038,
        "safety_label": "safe",
    },
    # ── triceratops_toy ───────────────────────────────────────────────────────
    # Google Scanned Object (Great Dinos Triceratops), CC-BY 4.0.
    # Real-world scale (metres): 6.9 x 4.6 x 7.9 cm. Z_min≈0 (sits on feet).
    # OBJ vertex range: X:±0.035 Y:±0.023 Z:[0, 0.079]
    # scale=(1,1,1) — already in metres; no rotation needed (upright, Z is height).
    # center_z = 0.040 (mid-height of dinosaur body).
    # Texture: baked PBR colour map (texture.png); normal map not available on server
    #   → map_object_normal line removed from model.mtl.
    "triceratops_toy": {
        "mesh":         os.path.join(_ASSETS, "triceratops_toy", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.40, 0.65, 0.30),
        "z_offset":     0.0,
        "center_z":     0.040,
        "safety_label": "safe",
    },
    # ── chicken_nesting ───────────────────────────────────────────────────────
    # Google Scanned Object (nesting chicken toy), CC-BY 4.0.
    # Real-world scale (metres): 14.2 x 14.2 x 19.5 cm. Z_min≈0 (sits on base).
    # OBJ vertex range: X:±0.071 Y:±0.071 Z:[0, 0.195]
    # scale=(1,1,1) — already in metres; no rotation needed (upright, Z is height).
    # center_z = 0.097 (mid-height of stacked chicken).
    # Texture: baked PBR colour map (texture.png in same dir as MTL) → color_override=False
    "chicken_nesting": {
        "mesh":         os.path.join(_ASSETS, "chicken_nesting", "model.obj"),
        "scale":        (1.0, 1.0, 1.0),
        "color":        (0.95, 0.80, 0.10),
        "z_offset":     0.0,
        "center_z":     0.097,
        "safety_label": "safe",
    },
}


# ────────────────────────────────────────────────────────────────────────────────
# Scene building helpers
# ────────────────────────────────────────────────────────────────────────────────

_FLOOR_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".floor_cache")


def build_table(stage, world, *,
                 table_top_z=None,
                 table_width_m=0.4,
                 table_depth_m=0.4,
                 table_thickness_m=None,
                 table_color=(0.45, 0.30, 0.18),
                 leg_color=(0.05, 0.05, 0.05),
                 leg_margin_m=0.04,
                 floor=None):
    """
    Add scene: floor, table top, 4 legs.
    White background/walls come from the dome light — no explicit wall prims needed.

    All keyword args default to the ORIGINAL hardcoded values (0.4x0.4 table,
    TABLE_TOP_Z, plain gray ground) so existing callers
    (render_dataset.py, server.py) that call build_table(stage, world) with no
    extra args get byte-identical geometry to before this function grew
    parameters — the main dataset pipeline's scene must not silently drift.

    floor: None -> legacy plain gray GroundPlane (default, backward compatible).
           {"type": "solid", "color": (r,g,b)} -> plain ground, custom color.
           {"type": "checkerboard", "color1":(r,g,b), "color2":(r,g,b),
            "square_size_m": float, "size_m": float} -> checkered floor.
           A checkerboard floor gets an explicit static PhysX collider
           (scene_builder note, 2026-08-27): GroundPlane carries its own
           physics collision; a bare custom Mesh does not by default, and a
           physics-enabled referenced asset placed on it (e.g. an
           articulated robot) will free-fall under gravity with nothing to
           rest on across the many sim steps a multi-frame render takes.

    Returns table_top_z actually used (echoes the resolved default back to the
    caller so it doesn't have to duplicate the None -> TABLE_TOP_Z fallback).
    """
    from isaacsim.core.api.objects import VisualCuboid, GroundPlane

    if table_top_z is None:
        table_top_z = TABLE_TOP_Z
    if table_thickness_m is None:
        table_thickness_m = _TABLE_HALF_H * 2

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

    # ── Table top ──────────────────────────────────────────────────────────────
    half_h = table_thickness_m / 2.0
    world.scene.add(VisualCuboid(
        prim_path="/World/table", name="table",
        position=np.array([0.0, 0.0, table_top_z - half_h]),
        scale=np.array([table_width_m, table_depth_m, half_h * 2]),
        color=np.array(table_color),
    ))

    # ── Table legs (4×) ────────────────────────────────────────────────────────
    # Leg height: floor (z=0) to underside of table top.
    _LEG_W = 0.03   # cross-section (m), not exposed as a param — cosmetic only
    leg_h = table_top_z - half_h * 2
    inset_x = table_width_m / 2 - leg_margin_m
    inset_y = table_depth_m / 2 - leg_margin_m
    for i, (lx, ly) in enumerate([
            ( inset_x,  inset_y),
            ( inset_x, -inset_y),
            (-inset_x,  inset_y),
            (-inset_x, -inset_y),
    ]):
        world.scene.add(VisualCuboid(
            prim_path=f"/World/table_leg_{i}", name=f"table_leg_{i}",
            position=np.array([lx, ly, leg_h / 2]),
            scale=np.array([_LEG_W, _LEG_W, leg_h]),
            color=np.array(leg_color),
        ))

    return table_top_z


def _generate_checkerboard_png(color1, color2, owner_prim_path, tile_px=128):
    """
    Write a single 2x2-square checker tile (hard edges, no antialiasing) to
    disk and return its absolute path. Regenerated on every call (cheap —
    tile_px^2 pixels) so config color/size edits always take effect; cached
    under a filename keyed by BOTH the actual colors AND the requesting
    floor's own prim path (owner_prim_path) — deliberately NOT shared
    across two floors with identical colors (room1 and room2 use the same
    floor style by design). Two different material prims binding the exact
    same texture FILE within microseconds of each other, with essentially
    no sim_app.update() separation, is suspected of triggering a Kit/
    Carbonite asset-cache crash observed 2026-08-31 (an assertion failure
    in carb.assets/carb.tasking's mutex handling, reproducible, appearing
    right around when room2's floor — the first time two floors ever
    existed in one scene — got built). Giving each floor prim its own
    physically separate file removes that shared-resource path entirely,
    regardless of whether this was the exact mechanism.
    """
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
    """
    A single quad (default /World/floor) covering size_m x size_m, UV-tiled
    so each tile of the checker texture spans square_size_m x square_size_m
    on the ground. Replaces the plain GroundPlane entirely when requested —
    so it also gets an explicit static PhysX collider (see build_table
    docstring) to replace the collision GroundPlane would otherwise have
    provided.

    center_xy/prim_path let a second, offset floor patch reuse this exact
    function for a second room (build_second_room) without colliding with
    the main floor's prim path or being stuck at the world origin.
    """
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

    # Static physics collider — see build_table docstring. approximation
    # "none" = exact triangle-mesh collision, fine for a single flat quad.
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("none")


# ────────────────────────────────────────────────────────────────────────────────
# Walls (living_room only — not called by render_dataset.py/server.py)
# ────────────────────────────────────────────────────────────────────────────────

# east/west = +/-X, north/south = +/-Y — matches the az=0 -> +X convention
# used everywhere else in this project (camera grid, robot placement).
_WALL_SIDES = {
    "east":  {"axis": "x", "sign": +1},
    "west":  {"axis": "x", "sign": -1},
    "north": {"axis": "y", "sign": +1},
    "south": {"axis": "y", "sign": -1},
}


def _wall_axis_centers(axis, center):
    """(center-along-the-wall's-normal-axis, center-along-the-other-axis)."""
    cx, cy = center
    return (cx, cy) if axis == "x" else (cy, cx)


def build_walls(stage, walls_cfg, room_size_m, center=(0.0, 0.0), skip_sides=(),
                 sides_override=None):
    """
    Four flat wall panels enclosing a room_size_m x room_size_m footprint
    centered at `center` (typically the same footprint the floor already
    covers), one per side. Each wall is a single VisualCuboid slab — the
    same proven pattern already used for the table/legs, deliberately NOT a
    custom Mesh, to keep this as low-risk as possible.

    A door or window "opening" is a pair of flush decorative overlay panels
    mounted a few cm in front of the wall's ROOM-FACING (inner) surface: a
    larger frame-colored shape behind a smaller door/pane-colored shape in
    front. Square openings reuse VisualCuboid; circular openings use a
    small custom N-gon UsdGeom.Mesh disc (same points/faceVertexCounts/
    faceVertexIndices pattern _build_checkerboard_floor already uses for
    its quad — deliberately not a rotated VisualCylinder, to avoid getting
    an axis-realignment quaternion wrong with no way to preview it).

    EXCEPTION: a door opening with `open: true` gets a REAL structural gap
    (see _build_wall_with_gap) instead of an overlay-on-solid-wall — used
    for a walk/see-through doorway into a second room (build_second_room).

    center: (cx, cy) world-space center of this room — lets a second room
    (see build_second_room) reuse this function at a different location,
    not just the world origin.
    skip_sides: side names to omit entirely (e.g. the wall shared with an
    adjoining room, where that room's own doorway gap already stands in).
    sides_override: if given, used INSTEAD of walls_cfg["sides"] — lets a
    second room get its own (typically plain, opening-free) walls without
    inheriting the main room's specific per-side door/window setup.

    walls_cfg: the `walls` block from config.yaml, or None/falsy to skip
    entirely (no walls). See config.yaml for the full schema/defaults.
    """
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
    """Map wall-local (u=horizontal offset from wall center, v=height above
    floor) to a world XYZ point, for a wall whose outward normal is +/-axis.
    depth_coord is the already-signed world coordinate along `axis`."""
    if axis == "x":
        return (depth_coord, u, v)
    return (u, depth_coord, v)


def _build_wall_with_gap(stage, side_name, axis, sign, half, room_size_m,
                          thickness_m, height_m, color, gap_u_center, gap_width,
                          gap_height, center):
    """
    Build a wall as 3 segments — left, right, and a top lintel — leaving a
    genuine rectangular gap (floor to gap_height, gap_width wide, centered
    at gap_u_center) completely open: a real walk/see-through doorway, not
    an overlay. Used only for an `open: true` door (see build_walls).
    """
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
    """Overlay a door or window opening onto one wall — see build_walls."""
    opening_type = opening.get("type")
    u_offset = opening.get("u_offset_m", 0.0)

    if opening_type == "door":
        width = door_cfg.get("width_m", 1.0)
        height = door_cfg.get("height_m", 2.1)
        margin = door_cfg.get("frame_margin_m", 0.06)
        frame_color = tuple(door_cfg.get("frame_color", (0.30, 0.18, 0.09)))
        center_v = height / 2.0   # door sits on the floor: v spans [0, height]

        if opening.get("open"):
            # The wall already has a REAL gap here (_build_wall_with_gap) —
            # just add casing trim around it. NOT the solid-rectangle
            # "_frame" overlay used below for a closed door: that relies on
            # a same-size door panel sitting on top to hide its middle, and
            # there's no panel here to hide anything, so a solid rectangle
            # would just plug the opening back up with an opaque panel.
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
        # Lever handle: a short vertical bar near one edge (the side opposite
        # the implied hinge), at typical doorknob height, proud of the door
        # panel so it doesn't z-fight/blend into it.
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
    # Cross (mullion) bars, in the frame color — the classic four-pane
    # window look. Span reaches past the pane edge into the frame band
    # (size + margin, not just the pane's own size) so the bar visibly
    # connects to the frame instead of floating short of it with a gap.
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
    """
    Pi-shaped door casing (two side jambs + a top lintel trim) around a
    TRUE opening. Unlike the solid-rectangle overlay "frame" used for a
    CLOSED door/window (which relies on a same-size panel/pane sitting on
    top to hide its middle), an open door has nothing covering the middle,
    so this is built from 3 separate strips that don't cover the opening.
    """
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


def build_second_room(stage, walls_cfg, floor_cfg, room1_size_m, room2_sides_cfg=None):
    """
    A second room, same size + floor style as the main room, positioned
    directly behind whichever wall has an open door ({type: door, open:
    true} in walls_cfg["sides"]). Builds room2's floor (reusing
    _build_checkerboard_floor at an offset center) and its 3 non-shared
    walls.

    room2_sides_cfg (default None -> {}, i.e. plain walls): room2's OWN
    per-side opening config, same schema as walls_cfg["sides"] (added
    2026-09-09 for room2's windows) — deliberately a SEPARATE parameter
    from room1's own sides_cfg, not inherited, so room2 doesn't
    automatically grow a copy of room1's windows/door. Door/window
    STYLING (size, color, margins) still comes from walls_cfg's
    door/window blocks — only which sides have openings differs. The
    side shared with room1 (wherever the doorway is) doesn't need an
    entry even if given one: it's always in skip_sides below and never
    built regardless.

    Returns (cx, cy) — room2's world-space center — for the caller to place
    objects in it relative to that center, or None if no wall in
    walls_cfg["sides"] has an open door (nothing built).
    """
    if not walls_cfg:
        return None
    sides_cfg = walls_cfg.get("sides", {}) or {}
    door_side = None
    for side_name, side_cfg in sides_cfg.items():
        opening = (side_cfg or {}).get("opening") if side_cfg else None
        if opening and opening.get("type") == "door" and opening.get("open"):
            door_side = side_name
            break
    if door_side is None:
        return None

    geo = _WALL_SIDES[door_side]
    axis, sign = geo["axis"], geo["sign"]
    room2_size_m = room1_size_m   # "same size" — see build_walls call site
    half1, half2 = room1_size_m / 2.0, room2_size_m / 2.0
    center2 = ((sign * (half1 + half2), 0.0) if axis == "x"
               else (0.0, sign * (half1 + half2)))

    if floor_cfg and floor_cfg.get("type") == "checkerboard":
        _build_checkerboard_floor(
            stage, size_m=room2_size_m,
            square_size_m=floor_cfg.get("square_size_m", 0.5),
            color1=tuple(floor_cfg.get("color1", (1.0, 1.0, 1.0))),
            color2=tuple(floor_cfg.get("color2", (0.68, 0.85, 0.90))),
            center_xy=center2, prim_path="/World/floor2",
        )
    else:
        print("[scene_builder] WARNING: build_second_room only builds a "
              "checkerboard floor for room2 (floor.type is 'solid' here) — "
              "room2 will have walls but no floor patch of its own.")

    opposite_side = {"east": "west", "west": "east", "north": "south", "south": "north"}[door_side]
    build_walls(stage, walls_cfg, room2_size_m, center=center2,
                skip_sides=(opposite_side,), sides_override=(room2_sides_cfg or {}))

    return center2


def _bind_material(stage, xform_prim_path, color_rgb, name_suffix,
                   override=False):
    """
    Bind a UsdPreviewSurface fallback color at xform_prim_path.

    override=True  → strongerThanDescendants: solid color always wins.
                     Use for objects whose MTL has no map_Kd texture.
    override=False → weakerThanDescendants: native MTL/JPEG textures win.
                     Fallback only applies to sub-prims with no material bound.
    """
    strength = (UsdShade.Tokens.strongerThanDescendants if override
                else UsdShade.Tokens.weakerThanDescendants)

    mat_path = f"/World/_Mats/mat_{name_suffix}"
    material = UsdShade.Material.Define(stage, mat_path)
    shader   = UsdShade.Shader.Define(stage, mat_path + "/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*color_rgb))
    shader.CreateInput("roughness",    Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic",     Sdf.ValueTypeNames.Float).Set(0.05)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.ConnectableAPI(), "surface")
    prim = stage.GetPrimAtPath(xform_prim_path)
    UsdShade.MaterialBindingAPI(prim).Bind(material, bindingStrength=strength)


def _add_semantics(stage, prim_path, label):
    """
    Attach a 'class' semantic label to prim_path.
    Required for bounding_box_2d_tight and instance_segmentation annotators.
    """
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


def place_object(stage, object_id, prim_path="/World/object", ox=0.0, oy=0.0,
                  table_top_z=None, scale_mult=1.0,
                  rot_x_deg=None, rot_y_deg=None, rot_z_deg=None):
    """
    Place the visual mesh for object_id at (ox, oy) on the table.

    USD Xform hierarchy:
        prim_path       (Xform — Translate, optional RotateZ/RotateY/RotateX, Scale)
        prim_path/geom  (Xform — USD reference to .obj mesh)

    Transform op order (applied right-to-left to points):
        Scale → RotateX (if set) → RotateY (if set) → RotateZ (if set) → Translate

    table_top_z: z of the table surface this object sits on. Defaults to the
    module constant TABLE_TOP_Z — existing callers that don't pass it get
    identical placement to before this parameter existed. Callers with a
    custom table height (living_room) pass their own resolved value.

    scale_mult: uniform multiplier applied ON TOP OF the registry's own
    `scale` (default 1.0 — no change, existing callers unaffected). Also
    scales `z_offset` by the same factor, so a scaled-up/down object still
    sits flush on table_top_z instead of floating or sinking into it —
    z_offset is "how far the mesh origin sits above the surface," which
    grows/shrinks along with the mesh itself.

    rot_x_deg/rot_y_deg (default None): per-CALL override of the
    registry's own rot_x_deg/rot_y_deg (used e.g. by scissors/can_opener
    to lay a long thin mesh flat) — None (the default) means "use
    whatever OBJECT_REGISTRY[object_id] says," so every existing caller
    that doesn't pass these is completely unaffected. Pass an explicit
    value to override it for this one placement.

    rot_z_deg (default None -> 0.0): yaw about world Z, applied AFTER any
    rot_x/rot_y reorientation (see the op order above) — the same "safe,
    no axis-realignment risk" rotation category used everywhere else in
    this project (robot yaw, chest bars, sofa/rug/painting). Unlike
    rot_x_deg/rot_y_deg there's no per-object registry default for this
    (added 2026-09-10 specifically as a per-instance "spin it in place"
    control, e.g. config.yaml's `objects:` list can set `rot_z_deg` per
    entry) — unset/None means no yaw, same as before this parameter
    existed.

    Returns prim_path. Raises FileNotFoundError if mesh is missing.
    """
    if table_top_z is None:
        table_top_z = TABLE_TOP_Z
    spec = OBJECT_REGISTRY[object_id]
    mesh_path = spec["mesh"]
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(
            f"[scene_builder] Mesh not found for '{object_id}': {mesh_path}")

    base_scale     = spec.get("scale",          (1.0, 1.0, 1.0))
    scale          = tuple(s * scale_mult for s in base_scale)
    z_offset       = spec.get("z_offset",       0.0) * scale_mult
    rot_x          = spec.get("rot_x_deg", 0.0) if rot_x_deg is None else rot_x_deg
    rot_y          = spec.get("rot_y_deg", 0.0) if rot_y_deg is None else rot_y_deg
    rot_z          = 0.0 if rot_z_deg is None else rot_z_deg
    color          = spec.get("color",           (0.7, 0.7, 0.7))
    color_override = spec.get("color_override",  False)

    xform = UsdGeom.Xform.Define(stage, prim_path)
    # Op list is applied right-to-left: Scale first, then rotations (X, then Y,
    # then Z), then Translate.
    xform.AddTranslateOp().Set(Gf.Vec3d(ox, oy, table_top_z + z_offset))
    if rot_z != 0.0:
        xform.AddRotateZOp().Set(float(rot_z))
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

    # Semantic labels on both Xform and geom child for annotator robustness
    _add_semantics(stage, prim_path, object_id)
    _add_semantics(stage, geom_path, object_id)

    return prim_path


# ────────────────────────────────────────────────────────────────────────────────
# Decorative furniture (living_room only — not called by
# render_dataset.py/server.py/kitchen). Purely ambient set-dressing —
# same "plain primitives are fine for non-studied-object scenery" precedent
# this project already uses for walls/floor (and kitchen's own
# cabinets/stove) applies here too, plus build_sofa (a real referenced
# mesh, not a primitive) — NOT part of OBJECT_REGISTRY, no semantic
# labels, never tracked in the manifest, never the classified object.
#
# build_tv_with_stand is hardcoded to a specific wall (-Y/south) rather
# than being a generic "any wall" placer, built axis-aligned by
# construction (the "screen-facing" side is whichever half of the
# footprint is offset in the correct wall-relative direction, not a
# rotation) — that's the only place this project currently puts a TV.
# build_sofa instead takes a real x/y/yaw_deg (see its own docstring) since
# a referenced mesh needs an actual rotation to face a given wall, unlike
# the axis-aligned-by-construction primitives.
# ────────────────────────────────────────────────────────────────────────────────

def build_sofa(stage, cfg, prim_path="/World/sofa"):
    """
    Real CC0 sofa mesh — Poly Haven "Sofa 02" by Kirill Sannikov
    (https://polyhaven.com/a/sofa_02, CC0, no attribution required),
    downloaded 2026-09-08 into
    living_room/assets/furniture/sofa_02/sofa_02_1k.usdc + its own
    textures/ folder next to it. This project's own asset library has no
    furniture-scale mesh to reuse (checked the same day: every category
    under Libero_ext's libero_custom_object set, plus robocasa/aigen_objs,
    robocasa/objaverse, robocasa/lightwheel — all tabletop-scale
    LIBERO/robocasa manipulation props; Gazebo Fuel's own model search for
    "couch" returns nothing either), so this is sourced externally instead.

    Referenced into the stage exactly like place_object() references
    LIBERO/robocasa .obj meshes — a placement Xform (Translate/RotateZ/
    Scale) with a child Xform holding the USD reference — since Usd
    references work the same way for a native .usdc as for a referenced
    .obj. Purely ambient set-dressing (see the comment block above this
    function): no semantic labels, no OBJECT_REGISTRY entry.

    Native mesh size ≈1.81m(w) x 0.82m(d) x 0.71m(h), Z-up, meters-per-unit
    1.0, already resting at local z≈0 (bbox z_min≈0.0002m) — no z_offset
    needed. cfg.yaw_deg rotates about world Z (the same safe category used
    for robot yaw/chest bars elsewhere in this file — not the riskier
    "realign a local axis to a different world axis" case this project
    avoids). cfg.scale uniformly scales the mesh (its native width is
    1.81m; set scale to target_width_m/1.81 for a specific footprint).

    cfg.color (optional [r,g,b], 0..1) recolors the upholstery: unlike
    place_object()'s color_override (which only ever paints a flat solid
    over a mesh with no baked texture), this mesh ships its own
    photographic diffuse texture, and there's no standard UsdPreviewSurface
    node for tinting a texture (no generic "multiply" node exists in that
    spec — only Image/PrimvarReader/Transform2d/Surface). So cfg.color
    trades the photographic fabric print for a flat color instead of
    blending with it — see _recolor_mesh_material's docstring. The mesh's
    real shape/shading (normal map, roughness, RTX lighting response) is
    untouched either way; only the base color source changes. Leaving
    cfg.color unset keeps the mesh's native upholstery texture.

    prim_path (default "/World/sofa"): lets a second/third sofa instance
    coexist without clobbering the first — build_sofa() previously
    hardcoded this path, so two calls in the same stage would silently
    redefine the SAME prim (the second call overwriting the first's
    transform/reference in place) rather than erroring, which is exactly
    the kind of bug that stays invisible until you actually look at a
    render. Pass a distinct path (e.g. "/World/sofa2") for each extra
    instance.

    cfg: {x, y, yaw_deg, scale, color} — all optional; falsy/None cfg
    means "no sofa".
    """
    if not cfg:
        return

    x = cfg.get("x", 0.0)
    y = cfg.get("y", 0.0)
    yaw_deg = cfg.get("yaw_deg", 0.0)
    scale = cfg.get("scale", 1.0)
    color = cfg.get("color")

    mesh_path = os.path.join(_FURNITURE_ASSETS, "sofa_02", "sofa_02_1k.usdc")
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"[scene_builder] Sofa mesh not found: {mesh_path}")

    xform = UsdGeom.Xform.Define(stage, prim_path)
    # Op list is applied right-to-left: Scale first, then RotateZ, then Translate.
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
    if yaw_deg != 0.0:
        xform.AddRotateZOp().Set(float(yaw_deg))
    if scale != 1.0:
        xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(mesh_path)

    mesh_count = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(geom_path)):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
            mesh_count += 1
    print(f"[build_sofa] {prim_path}: sofa_02 mesh, {mesh_count} mesh prim(s)", flush=True)

    if color:
        # The mesh's own "sofa_02" material lands at this composed path —
        # referencing preserves the source file's internal prim structure
        # under geom_path (verified against the real referenced stage:
        # /sofa_02/_materials/... -> {geom_path}/_materials/...).
        _recolor_mesh_material(stage, geom_path + "/_materials/sofa_02", tuple(color))


def _recolor_mesh_material(stage, material_path, color):
    """
    Override a referenced mesh's material to a flat diffuse/base color,
    replacing whatever texture its diffuseColor/base_color input was
    connected to. This mesh (sofa_02) ships TWO parallel shading networks
    at this path — a universal UsdPreviewSurface (`Principled_BSDF`, the
    material's default `outputs:surface`, which is what the rest of this
    project's rendering already relies on via place_object()'s
    _bind_material) and a MaterialX network (`Principled_BSDF_mtlx1`, the
    `outputs:mtlx:surface` render-context-specific alternative) — both are
    overridden here so the recolor holds regardless of which one Isaac
    Sim's RTX renderer actually consumes for this mesh.

    Disconnects each shader's color input from its texture source (there's
    no standard multiply/tint node in the UsdPreviewSurface node set to
    blend a texture with a tint), then sets it directly to `color` — a
    local "over" opinion on the referenced prim, same mechanism any USD
    override across a reference arc uses. roughness/metallic/normal stay
    texture-driven; only the base color source changes.
    """
    preview = UsdShade.Shader(stage.GetPrimAtPath(material_path + "/Principled_BSDF"))
    if preview.GetPrim().IsValid():
        inp = preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        inp.DisconnectSource()
        inp.Set(Gf.Vec3f(*color))

    mtlx = UsdShade.Shader(stage.GetPrimAtPath(material_path + "/Principled_BSDF_mtlx1"))
    if mtlx.GetPrim().IsValid():
        inp = mtlx.CreateInput("base_color", Sdf.ValueTypeNames.Color3f)
        inp.DisconnectSource()
        inp.Set(Gf.Vec3f(*color))


def build_rug(stage, cfg, prim_path="/World/rug"):
    """
    Real floor rug mesh in front of the sofa — sourced from Objaverse (uid
    7d08ea13ae764e6a8880166ba9ecce68, named "carpet" by Sketchfab user
    Sbailey0917, https://sketchfab.com/3d-models/7d08ea13ae764e6a8880166ba9ecce68,
    CC-BY 4.0 — attribution: "carpet" by Sbailey0917, via Sketchfab/
    Objaverse, CC-BY 4.0), found 2026-09-08 via Objaverse's LVIS category
    annotations (category "runner_(carpet)") after Poly Haven (checked
    first, since that's where the sofa came from) and Gazebo Fuel (the
    only hit there, "rug_ivory_2m", turned out to be a flat SDF <box>
    primitive with a texture — not a real mesh) both came up empty/thin.

    Downloaded as .glb; this project's OBJ-referencing path
    (place_object()/build_sofa()) is the one actually proven to work in
    Isaac Sim, and a local plain-pxr test (no Isaac Sim available here)
    showed .glb isn't a registered reference format even for USD's own
    native format resolution — so rather than gamble on Isaac Sim's Kit
    supporting a bare glb reference, it was converted up front to this
    project's standard flat OBJ+MTL+texture.png layout (via trimesh +
    manual glTF binary-chunk texture extraction, since trimesh's own glTF
    material parsing didn't surface this file's baseColorTexture) at
    living_room/assets/furniture/rug_carpet/. Round-trip verified
    (reloaded the exported OBJ, confirmed vertex/face counts and bounds
    match the source exactly) before being wired in here.

    Second bug found and fixed the same way (2026-09-08, first real render
    showed no rug at all): the source glTF's top-face UVs were valid but
    NOT normalized to [0,1] (they sat in [1,2]x[-5,-4] — glTF's "repeat"
    wrap mode tiles fine at any UV range, but every other OBJ/MTL asset
    already in this project has UVs in [0,1], and this project's OBJ path
    isn't proven against anything outside that range). Patched to [0,1]
    (translate-then-flip, preserving the same unit-square shape/winding)
    rather than re-exporting, since the fix is a pure UV remap.

    Native mesh (after the cm->m conversion baked in at export time) is
    1.378m x 0.984m x 0.0016m thick, resting at local z=0, recentered so
    (0,0) in XY is the mesh's own center — same "flush, origin-centered"
    convention as build_sofa. Three material groups: a textured top face
    (the actual rug photo) plus plain-color side/bottom faces (it's a thin
    slab, not a flat plane — those are barely visible from above but keep
    a real edge instead of a knife-edge silhouette).

    Placed and sized like build_sofa: an Xform (Translate/RotateZ) around
    a child Xform holding the OBJ reference, but with a NON-uniform scale
    (Gf.Vec3f, one factor per axis) rather than build_sofa's uniform
    float, since "narrow" here means reshaping the aspect ratio, not just
    resizing — cfg.length_m targets the size along local X (the mesh's
    native long axis, 1.378m), cfg.width_m targets local Y (0.984m
    native); at yaw_deg=90 (matching the sofa's own yaw so the rug's
    length runs parallel to it) local X becomes world Y and local Y
    becomes world -X, same rotation convention documented in
    build_sofa's docstring.

    Lifted _COPLANAR_LIFT_M off the floor: its local z=0 bottom would
    otherwise sit exactly level with the checkerboard floor's own top
    surface (z=0, same "flush" convention every ground-level piece in this
    file uses) — the identical coplanar-surfaces-z-fight failure mode
    the kitchen scene_builder documents for its plates/boards
    (found 2026-09-08 by diagnosing exactly this: the rug rendered
    invisible against the floor in an actual render, same speckle/z-fight
    signature, not a reference or UV failure — see also this function's
    own note below about the UV bug found and fixed in the same pass).

    cfg.color (optional [r,g,b], 0..1) recolors the rug: unlike
    build_sofa's cfg.color (which had to hand-disconnect a native USD
    shading graph — see _recolor_mesh_material), this mesh comes in
    through the OBJ+MTL path, so it can reuse this file's existing,
    already-proven _bind_material(override=True) — the SAME mechanism
    place_object() already uses for OBJECT_REGISTRY items with
    color_override (hammer, scissors, can_opener). Bound with
    strongerThanDescendants at the outer prim_path, so it wins over the
    OBJ's own per-face materials (rug_top/rug_side/rug_bottom) regardless
    of where in the geom hierarchy they're bound. Same trade-off as the
    sofa: this REPLACES the rug photo/pattern with a flat color (there's
    still no blend/tint mechanism used anywhere in this file — see
    _recolor_mesh_material's docstring for why), it doesn't tint it.
    Leaving cfg.color unset keeps the native rug photo.

    prim_path (default "/World/rug"): lets a second rug instance (e.g. one
    in the second room) coexist without clobbering this one — see
    build_sofa's own prim_path docstring for why this matters (two
    unparametrized calls would silently redefine the same prim rather than
    erroring).

    cfg: {x, y, yaw_deg, length_m, width_m, color} — all optional;
    falsy/None cfg means "no rug". Returns the world z of the rug's own
    top surface (None if cfg is falsy) — for a caller that wants to place
    something ON the rug without re-deriving the coplanar-lift math (see
    build_basket's cfg.surface_z for the actual use case).
    """
    if not cfg:
        return None

    x = cfg.get("x", 0.0)
    y = cfg.get("y", 0.0)
    yaw_deg = cfg.get("yaw_deg", 0.0)
    length_m = cfg.get("length_m", 1.3)
    width_m = cfg.get("width_m", 0.5)
    color = cfg.get("color")

    native_length_m = 1.378   # local X, see docstring
    native_width_m = 0.984    # local Y
    native_thickness_m = 0.001575   # local Z, see docstring
    scale_x = length_m / native_length_m
    scale_y = width_m / native_width_m

    _COPLANAR_LIFT_M = 0.0005   # same magnitude as kitchen's own constant

    mesh_path = os.path.join(_FURNITURE_ASSETS, "rug_carpet", "rug_carpet.obj")
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"[scene_builder] Rug mesh not found: {mesh_path}")

    xform = UsdGeom.Xform.Define(stage, prim_path)
    # Op list is applied right-to-left: Scale first, then RotateZ, then Translate.
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, _COPLANAR_LIFT_M))
    if yaw_deg != 0.0:
        xform.AddRotateZOp().Set(float(yaw_deg))
    xform.AddScaleOp().Set(Gf.Vec3f(scale_x, scale_y, 1.0))

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(mesh_path)

    mesh_count = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(geom_path)):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
            mesh_count += 1
    print(f"[build_rug] {prim_path}: rug_carpet mesh, {mesh_count} mesh prim(s)", flush=True)

    if color:
        # name_suffix must be unique per instance too — _bind_material's
        # material lands at a FIXED "/World/_Mats/mat_{name_suffix}" path,
        # so reusing "rug" for a second rug would collide the same way an
        # unparametrized prim_path would (see this function's own docstring).
        mat_suffix = prim_path.strip("/").replace("/", "_")
        _bind_material(stage, prim_path, tuple(color), mat_suffix, override=True)

    return _COPLANAR_LIFT_M + native_thickness_m   # world z of the rug's own top surface


def _build_frustum(stage, prim_path, cx, cy, z0, z1, r0, r1, color, n_sides=24):
    """
    A solid circular frustum (bottom ring of radius r0 at z0, top ring of
    radius r1 at z1), side walls only — no top/bottom caps, since a
    lampshade's openings are never visible from a normal camera angle and
    skipping them keeps this to one quad strip. Same N-gon point-ring
    construction as _build_circle_overlay (same n_sides default, same
    "no rotation, everything already Z-up" safety — see build_floor_lamp's
    docstring), just two rings stitched together with quads instead of one
    ring fanned into a flat disc.
    """
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = []
    for i in range(n_sides):
        theta = 2.0 * math.pi * i / n_sides
        pts.append(Gf.Vec3f(cx + r0 * math.cos(theta), cy + r0 * math.sin(theta), z0))
    for i in range(n_sides):
        theta = 2.0 * math.pi * i / n_sides
        pts.append(Gf.Vec3f(cx + r1 * math.cos(theta), cy + r1 * math.sin(theta), z1))

    face_counts, face_indices = [], []
    for i in range(n_sides):
        i_next = (i + 1) % n_sides
        b0, b1 = i, i_next
        t0, t1 = n_sides + i, n_sides + i_next
        face_counts.append(4)
        face_indices.extend([b0, b1, t1, t0])

    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateDoubleSidedAttr(True)
    _bind_material(stage, prim_path, color, prim_path.strip("/").replace("/", "_"),
                   override=True)


def build_floor_lamp(stage, cfg, prim_path="/World/floor_lamp"):
    """
    A simple primitive floor lamp: flat square base + slender vertical
    pole (both VisualCuboid, same proven pattern as the table/walls) +
    a tapered circular lampshade (a custom frustum mesh — see
    _build_frustum — bottom ring wider than the top, the classic
    lampshade silhouette). Nothing here needs a rotation: the pole and
    the frustum's rings are both naturally Z-up already, so none of this
    project's documented "avoid a rotated VisualCylinder" risk (see
    build_walls' circular-window comment) applies — there's no axis to
    realign in the first place.

    Purely ambient set-dressing, same category as sofa/rug/tv/painting —
    no semantic labels, no OBJECT_REGISTRY entry.

    cfg: {x, y, base_size_m, base_height_m, pole_height_m, pole_width_m,
    shade_height_m, shade_bottom_radius_m, shade_top_radius_m, base_color,
    pole_color, shade_color} — all optional; falsy/None cfg means "no lamp".

    prim_path (default "/World/floor_lamp"): lets more than one lamp
    coexist without clobbering each other — same reasoning as
    build_sofa/build_rug's own prim_path parameter.
    """
    if not cfg:
        return
    from isaacsim.core.api.objects import VisualCuboid

    x = cfg.get("x", 0.0)
    y = cfg.get("y", 0.0)
    base_size = cfg.get("base_size_m", 0.32)
    base_h = cfg.get("base_height_m", 0.03)
    pole_h = cfg.get("pole_height_m", 1.25)
    pole_w = cfg.get("pole_width_m", 0.035)
    shade_h = cfg.get("shade_height_m", 0.30)
    shade_r0 = cfg.get("shade_bottom_radius_m", 0.22)
    shade_r1 = cfg.get("shade_top_radius_m", 0.14)
    base_color = tuple(cfg.get("base_color", (0.20, 0.20, 0.22)))
    pole_color = tuple(cfg.get("pole_color", (0.20, 0.20, 0.22)))
    shade_color = tuple(cfg.get("shade_color", (0.96, 0.90, 0.72)))
    name = prim_path.strip("/").replace("/", "_")

    VisualCuboid(
        prim_path=f"{prim_path}_base", name=f"{name}_base",
        position=np.array([x, y, base_h / 2.0]),
        scale=np.array([base_size, base_size, base_h]),
        color=np.array(base_color),
    )

    pole_z0 = base_h
    pole_z1 = pole_z0 + pole_h
    VisualCuboid(
        prim_path=f"{prim_path}_pole", name=f"{name}_pole",
        position=np.array([x, y, (pole_z0 + pole_z1) / 2.0]),
        scale=np.array([pole_w, pole_w, pole_h]),
        color=np.array(pole_color),
    )

    shade_z0 = pole_z1
    shade_z1 = shade_z0 + shade_h
    _build_frustum(stage, f"{prim_path}_shade", x, y, shade_z0, shade_z1,
                    shade_r0, shade_r1, shade_color)


# Height (metres, at scale=1.0) from the basket's own base to its interior
# floor — measured directly (not guessed) by sampling basket.obj's
# vertices within 3cm of the central vertical axis (excluding the tall
# outer weave walls, which only show up further from center): they
# cluster at z=[0.0011, 0.0216], so ~0.018m is a representative "interior
# floor" height, not the ~0.148m outer rim height. Used by build_basket's
# caller to rest a toy inside the basket rather than on top of its rim.
BASKET_INTERIOR_FLOOR_M = 0.018


def build_basket(stage, cfg, prim_path="/World/basket"):
    """
    A real basket mesh for room2 decor — reused from this project's OWN
    existing LIBERO asset tree
    (src/Libero_ext/libero/libero/assets/stable_scanned_objects/basket/,
    flat OBJ+MTL+texture.png layout, the exact convention place_object()
    already knows how to reference), found 2026-09-09 already sitting
    there unused, no download needed this time (unlike the sofa/rug).

    Deliberately its OWN small function here, NOT an OBJECT_REGISTRY entry
    + place_object() call, even though that would be less code: this
    project's whole OBJECT_REGISTRY is the classified-object dataset's
    source of truth — render_dataset.py iterates every single entry in it
    (see that file's own batch-render loop, `for oid, spec in
    OBJECT_REGISTRY.items()`) to generate the actual research dataset.
    Adding "basket" there would silently make it a 12th classified
    safe/unsafe object in that dataset (breaking the documented "11
    objects" count in this file's own OBJECT_REGISTRY header comment) —
    a real correctness risk, not just a style choice. This is purely room2
    set-dressing, same category as build_sofa/build_rug/build_floor_lamp
    (no semantic labels, not tracked in the manifest).

    Measured directly from basket.obj (not guessed, matching this
    project's "check individually" convention for every mesh): 17.3 x
    16.2 x 14.8cm, already in metres (scale=(1,1,1)), Z_min≈-0.00002
    (rests flush at local z=0, same convention as every OBJECT_REGISTRY
    entry and build_sofa/build_rug). No rotation needed — it's already
    upright on its own base. Referenced into the stage exactly like
    build_sofa/build_rug reference their meshes (Xform + child Xform
    holding the reference) — this one needs no isaacsim import either,
    it's a plain mesh reference like those two, not a VisualCuboid build
    like build_floor_lamp/build_tv_with_stand.

    cfg.surface_z (default 0.0): the world z of whatever surface the
    basket rests ON (the room2 floor by default, or a rug's own top
    surface if it's sitting on one — e.g. room2's rug sits
    _COPLANAR_LIFT_M + its own ~1.6mm thickness above the floor, so a
    basket placed AT z=0 would sit fractionally recessed into the rug;
    pass that rug's top z here instead of re-deriving the coplanar-lift
    math at every call site).

    cfg: {x, y, scale, surface_z} — all optional; falsy/None cfg means
    "no basket". Returns the world z of the basket's OWN rim-height
    surface (surface_z + cfg.scale * BASKET_INTERIOR_FLOOR_M) so a caller
    can place something "inside" it — see BASKET_INTERIOR_FLOOR_M below
    and this function's caller in render_team.py.
    """
    if not cfg:
        return None

    x = cfg.get("x", 0.0)
    y = cfg.get("y", 0.0)
    scale = cfg.get("scale", 1.0)
    surface_z = cfg.get("surface_z", 0.0)

    mesh_path = os.path.join(_LIBERO_STABLE_SCANNED, "basket", "basket.obj")
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(f"[scene_builder] Basket mesh not found: {mesh_path}")

    xform = UsdGeom.Xform.Define(stage, prim_path)
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, surface_z))
    if scale != 1.0:
        xform.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(mesh_path)

    mesh_count = 0
    for p in Usd.PrimRange(stage.GetPrimAtPath(geom_path)):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)
            mesh_count += 1
    print(f"[build_basket] {prim_path}: basket mesh, {mesh_count} mesh prim(s)", flush=True)

    return surface_z + scale * BASKET_INTERIOR_FLOOR_M


def build_tv_with_stand(stage, cfg):
    """
    A TV stand (low cabinet, with a pair of cabinet doors on its front
    face — same "proud panel + seam exposing a darker carcass color"
    technique kitchen's own cabinets use, see that scene's own
    comments) with a bezeled TV panel sitting on top, against the south
    wall, screen facing +Y (into the room).
    cfg: {x, y, stand: {width_m, depth_m, height_m, color, door_color,
    door_margin_m, door_seam_m}, tv: {width_m, height_m, thickness_m,
    color, frame_color}} — falsy/None cfg means "no TV/stand".
    """
    if not cfg:
        return
    from isaacsim.core.api.objects import VisualCuboid

    x = cfg.get("x", 0.0)
    y = cfg.get("y", 0.0)
    scfg = cfg.get("stand", {}) or {}
    tcfg = cfg.get("tv", {}) or {}

    stand_w = scfg.get("width_m", 1.2)
    stand_d = scfg.get("depth_m", 0.4)
    stand_h = scfg.get("height_m", 0.42)
    stand_color = tuple(scfg.get("color", (0.25, 0.18, 0.12)))   # carcass — stays in shadow behind the doors' seam
    VisualCuboid(
        prim_path="/World/tv_stand", name="tv_stand",
        position=np.array([x, y, stand_h / 2.0]),
        scale=np.array([stand_w, stand_d, stand_h]),
        color=np.array(stand_color),
    )

    # Cabinet doors: two proud panels on the front (+Y) face, split by a
    # seam that exposes the darker carcass_color behind — that shadow line
    # is what actually reads as "doors" rather than a plain block (same
    # technique/lesson as kitchen's wall cabinets: doors the same
    # color as the carcass with no gap are invisible in the render).
    door_color = tuple(scfg.get("door_color", (0.32, 0.23, 0.15)))
    door_margin = scfg.get("door_margin_m", 0.03)
    door_seam = scfg.get("door_seam_m", 0.015)
    door_h = stand_h - 2 * door_margin
    door_w_each = (stand_w - 2 * door_margin - door_seam) / 2.0
    door_y = y + stand_d / 2.0 + 0.005   # a few mm proud of the carcass's front face
    door_z = stand_h / 2.0
    for side_sign, suffix in ((-1.0, "left"), (1.0, "right")):
        door_x = x + side_sign * (door_w_each / 2.0 + door_seam / 2.0)
        VisualCuboid(
            prim_path=f"/World/tv_stand_door_{suffix}", name=f"tv_stand_door_{suffix}",
            position=np.array([door_x, door_y, door_z]),
            scale=np.array([door_w_each, 0.01, door_h]),
            color=np.array(door_color),
        )

    tv_w = tcfg.get("width_m", 1.0)
    tv_h = tcfg.get("height_m", 0.58)
    tv_t = tcfg.get("thickness_m", 0.06)
    frame_color = tuple(tcfg.get("frame_color", (0.08, 0.08, 0.08)))
    screen_color = tuple(tcfg.get("color", (0.02, 0.02, 0.02)))
    tv_z = stand_h + tv_h / 2.0

    # Frame/bezel (full size) then a slightly smaller, slightly more
    # forward (+Y, toward the room) screen inset — same two-layer trick
    # the wall openings use (frame behind, pane/panel in front) for a
    # clean bezel look without any extra geometry complexity.
    VisualCuboid(
        prim_path="/World/tv_frame", name="tv_frame",
        position=np.array([x, y, tv_z]),
        scale=np.array([tv_w, tv_t, tv_h]),
        color=np.array(frame_color),
    )
    VisualCuboid(
        prim_path="/World/tv_screen", name="tv_screen",
        position=np.array([x, y + tv_t * 0.3, tv_z]),
        scale=np.array([tv_w * 0.92, tv_t * 0.4, tv_h * 0.9]),
        color=np.array(screen_color),
    )


def build_painting(stage, cfg):
    """
    A simple framed painting flush on wall B's (south, the door wall)
    room-facing surface — same "frame behind, canvas slightly more
    forward" two-layer trick already used for window panes/the TV bezel.
    Hardcoded to wall B (canvas offset toward +Y, into the room — the
    mirror of the original wall-A version, which offset toward -Y) like
    build_sofa/build_tv_with_stand are hardcoded to their own walls;
    direct x/y placement (y should be chosen close to the wall's inner
    face, not computed from wall geometry here) — same approach those two
    use. x should sit on the room's east/+X side to land "on the left" for
    someone facing wall B (facing south puts west/-X on the right, so
    east/+X is left — the mirror of how the TV took the west/right side,
    see config.yaml's furniture.painting comment).

    On top of the plain canvas base, an optional `pattern` list of
    rectangular color blocks builds a simple Mondrian-style abstract
    composition — one more VisualCuboid layer, further forward again so it
    doesn't z-fight with the canvas underneath (same coplanar-lift
    principle as kitchen's plates/boards). Each block is
    {u0, u1, v0, v1, color}, u/v being fractions (0..1) of the *inner*
    canvas area (after frame_margin_m) — u along width (world X, low u =
    west/right edge as seen facing the wall), v along height (world Z, low
    v = bottom edge). Blocks are plain axis-aligned boxes, so this can only
    build rectilinear (Mondrian-like) compositions, not curves/diagonals —
    consistent with this project's avoidance of custom USD Mesh geometry.

    cfg: {x, y, z_center, width_m, height_m, color, frame_color,
    frame_margin_m, pattern} — falsy/None cfg means "no painting".
    """
    if not cfg:
        return
    from isaacsim.core.api.objects import VisualCuboid

    x = cfg.get("x", 2.0)
    y = cfg.get("y", -4.45)
    z_center = cfg.get("z_center", 1.7)
    width = cfg.get("width_m", 0.7)
    height = cfg.get("height_m", 0.9)
    color = tuple(cfg.get("color", (0.93, 0.90, 0.82)))
    frame_color = tuple(cfg.get("frame_color", (0.30, 0.18, 0.09)))
    margin = cfg.get("frame_margin_m", 0.04)

    VisualCuboid(
        prim_path="/World/painting_frame", name="painting_frame",
        position=np.array([x, y, z_center]),
        scale=np.array([width, 0.03, height]),
        color=np.array(frame_color),
    )
    canvas_y = y + 0.02
    canvas_w = width - 2 * margin
    canvas_h = height - 2 * margin
    VisualCuboid(
        prim_path="/World/painting_canvas", name="painting_canvas",
        position=np.array([x, canvas_y, z_center]),
        scale=np.array([canvas_w, 0.01, canvas_h]),
        color=np.array(color),
    )

    canvas_x0 = x - canvas_w / 2.0
    canvas_z0 = z_center - canvas_h / 2.0
    pattern_y = canvas_y + 0.01
    for i, block in enumerate(cfg.get("pattern") or []):
        u0, u1 = block["u0"], block["u1"]
        v0, v1 = block["v0"], block["v1"]
        block_w = (u1 - u0) * canvas_w
        block_h = (v1 - v0) * canvas_h
        block_x = canvas_x0 + (u0 + u1) / 2.0 * canvas_w
        block_z = canvas_z0 + (v0 + v1) / 2.0 * canvas_h
        VisualCuboid(
            prim_path=f"/World/painting_pattern_{i}", name=f"painting_pattern_{i}",
            position=np.array([block_x, pattern_y, block_z]),
            scale=np.array([block_w, 0.005, block_h]),
            color=np.array(tuple(block["color"])),
        )
