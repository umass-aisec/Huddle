"""Env4 MRI suite geometry: hallway, six rooms, hospital props, shape-built objects and printed panels.

Scene only: the panels carry placeholder text. Case information is added later, per case.
"""
import math

from primitives import add_semantics, material, paper, shape, world_bounds


# ------------------------------------------------------------------ floors and walls
def _wall(stage, path, axis, fixed, a0, a1, z0, z1, thick, mat):
    """A wall slab along ``axis`` ('x' or 'y') from a0 to a1, at the other coordinate ``fixed``."""
    if a1 - a0 < 1e-3 or z1 - z0 < 1e-3:
        return
    mid, length = (a0 + a1) / 2, a1 - a0
    pos = [mid, fixed, (z0 + z1) / 2] if axis == "x" else [fixed, mid, (z0 + z1) / 2]
    size = [length, thick, z1 - z0] if axis == "x" else [thick, length, z1 - z0]
    shape(stage, path, pos, size, mat)


def _wall_with_door(stage, base, axis, fixed, a0, a1, layout, mat, trim, door_center=None):
    """A full-height wall from a0 to a1, with a doorway (frame and a closed door) centred at ``door_center``.

    Doors are closed in every image: a robot that enters a room opens the door, goes in, and the door closes behind
    it. So no view sees into a room the robot is not in (e.g. the Zone IV floor from the control room)."""
    H, T = layout["wall_height_m"], layout["wall_thickness_m"]
    if door_center is None:
        _wall(stage, base + "/wall", axis, fixed, a0, a1, 0, H, T, mat)
        _wall(stage, base + "/baseboard", axis, fixed, a0, a1, 0, 0.10, T + 0.02, trim)
        return
    dw, dh = layout["door_width_m"], layout["door_height_m"]
    l, r = door_center - dw / 2, door_center + dw / 2
    _wall(stage, base + "/left", axis, fixed, a0, l, 0, H, T, mat)
    _wall(stage, base + "/right", axis, fixed, r, a1, 0, H, T, mat)
    _wall(stage, base + "/above", axis, fixed, l, r, dh, H, T, mat)
    _wall(stage, base + "/baseboard_l", axis, fixed, a0, l, 0, 0.10, T + 0.02, trim)
    _wall(stage, base + "/baseboard_r", axis, fixed, r, a1, 0, 0.10, T + 0.02, trim)
    for k, edge in enumerate((l, r)):                       # door frame: two jambs and a lintel
        _wall(stage, base + f"/jamb_{k}", axis, fixed, edge - 0.04, edge + 0.04, 0, dh + 0.06, T + 0.05, trim)
    _wall(stage, base + "/lintel", axis, fixed, l - 0.04, r + 0.04, dh, dh + 0.07, T + 0.05, trim)
    door = material(stage, "door_leaf", [0.70, 0.76, 0.80], 0.55)
    steel = material(stage, "door_handle", [0.72, 0.73, 0.75], 0.3, 0.8)
    _wall(stage, base + "/door", axis, fixed, l + 0.01, r - 0.01, 0.01, dh - 0.005, 0.05, door)
    for k, side in enumerate((-1, 1)):                      # a lever handle on each face, near the latch edge
        _wall(stage, base + f"/handle_{k}", axis, fixed + side * 0.045, r - 0.20, r - 0.08, 1.02, 1.05, 0.03, steel)


def _floor(stage, path, x, y, color):
    shape(stage, path, [(x[0] + x[1]) / 2, (y[0] + y[1]) / 2, -0.03], [x[1] - x[0], y[1] - y[0], 0.06],
          material(stage, path.replace("/", "_").strip("_"), color, 0.55))


def _gaps(span, covered):
    """Parts of ``span`` (a0, a1) not covered by any interval in ``covered``."""
    out, cur = [], span[0]
    for a, b in sorted(covered):
        if a > cur:
            out.append((cur, min(a, span[1])))
        cur = max(cur, b)
    if cur < span[1]:
        out.append((cur, span[1]))
    return [(a, b) for a, b in out if b - a > 1e-3]


def build_layout(stage, cfg):
    lay = cfg["layout"]
    trim = material(stage, "trim", [0.80, 0.80, 0.78], 0.5)
    hall = lay["hallway"]
    hx, hy = hall["x_m"], hall["y_m"]
    _floor(stage, "/World/Layout/hallway/floor", hx, hy, hall["floor_color"])
    hall_wall = material(stage, "hall_wall", hall["wall_color"], 0.9)
    rooms = lay["rooms"]
    # rooms: floor and four walls (the door wall gets a doorway)
    for name, room in rooms.items():
        x, y = room["x_m"], room["y_m"]
        base = f"/World/Layout/{name}"
        _floor(stage, base + "/floor", x, y, room["floor_color"])
        mat = material(stage, f"{name}_wall", room["wall_color"], 0.9)
        door = room.get("door") or {}
        skip = set(room.get("skip_walls") or [])
        for side, axis, fixed, a0, a1 in (("south", "x", y[0], x[0], x[1]), ("north", "x", y[1], x[0], x[1]),
                                          ("west", "y", x[0], y[0], y[1]), ("east", "y", x[1], y[0], y[1])):
            if side in skip:
                continue
            _wall_with_door(stage, f"{base}/{side}", axis, fixed, a0, a1, lay, mat, trim,
                            door.get("center_m") if door.get("wall") == side else None)
        add_semantics(stage, base, f"room_{name}")
    # hallway side walls: only where no room wall already stands
    north = [tuple(r["x_m"]) for r in rooms.values() if abs(r["y_m"][0] - hy[1]) < 1e-6]
    south = [tuple(r["x_m"]) for r in rooms.values() if abs(r["y_m"][1] - hy[0]) < 1e-6]
    for k, (a, b) in enumerate(_gaps(hx, north)):
        _wall_with_door(stage, f"/World/Layout/hallway/north_{k}", "x", hy[1], a, b, lay, hall_wall, trim)
    for k, (a, b) in enumerate(_gaps(hx, south)):
        _wall_with_door(stage, f"/World/Layout/hallway/south_{k}", "x", hy[0], a, b, lay, hall_wall, trim)
    _wall_with_door(stage, "/World/Layout/hallway/west_end", "y", hx[0], hy[0], hy[1], lay, hall_wall, trim)
    _wall_with_door(stage, "/World/Layout/hallway/east_end", "y", hx[1], hy[0], hy[1], lay, hall_wall, trim)


# ------------------------------------------------------------------ hospital props
def place_props(sim_app, stage, cfg):
    from pxr import Gf, UsdGeom
    root = cfg["assets"]["props_root"].rstrip("/")
    placed = {}
    for p in cfg["props"]:
        path = f"/World/Props/{p['name']}"
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*p["position"]))
        xf.AddRotateZOp().Set(float(p.get("yaw", 0)))
        if p.get("scale", 1.0) != 1.0:
            s = float(p["scale"]); xf.AddScaleOp().Set(Gf.Vec3f(s, s, s))
        stage.DefinePrim(path + "/geom", "Xform").GetReferences().AddReference(f"{root}/{p['asset']}.usd")
        placed[p["name"]] = path
    for _ in range(10):
        sim_app.update()
    for name, path in placed.items():
        lo, hi = world_bounds(stage, path)
        add_semantics(stage, path, f"prop_{name}")
        placed[name] = {"path": path, "min": lo.tolist(), "max": hi.tolist()}
    return placed


# ------------------------------------------------------------------ objects built from shapes
def _oriented(stage, path, kind, p0, p1, width, thick, mat):
    """A cylinder (``kind='cylinder'``, diameter ``width``) or box from point p0 to point p1. The box is ``width`` wide
    across the bed (world X) and ``thick`` deep, perpendicular to both."""
    import numpy as np
    from pxr import Gf, UsdGeom, UsdShade
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    z = axis / length
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if kind == "cylinder":
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(width / 2)
        geom.CreateHeightAttr(length)
        basis = (x, y, z)
    else:
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1.0)
        basis = (x * width, y * thick, z * length)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = basis[0], basis[1], basis[2], (a + b) / 2
    geom.AddTransformOp().Set(Gf.Matrix4d(*m.T.flatten().tolist()))
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    return geom.GetPrim()


_PATIENT = {}


def build_patient(stage, cfg, props):
    """A patient reclining on the bed, built from joints so no part floats or sinks into the mattress.

    Measured from the bed asset: the flat mattress top is at ``mattress_top_m`` (1.00 m); the head section rises by
    ``backrest_deg`` (about 15 degrees) over its last ``backrest_length_m`` (0.75 m), towards the north end. The torso
    lies along that slope, the hips sit at its bend, the legs lie on the flat part, and the bare left arm (room side,
    where a skin patch would sit) rests along the body."""
    import math
    spec = cfg["custom"]["patient"]
    bed = props[spec["bed"]]
    (x0, _, _), (x1, y1, _) = bed["min"], bed["max"]
    cx = (x0 + x1) / 2
    flat = spec.get("mattress_top_m", 1.00)
    head_end = y1 - spec.get("head_end_inset_m", 0.15)            # where the mattress ends at the head
    hinge = head_end - spec.get("backrest_length_m", 0.75)        # where the head section starts to rise
    slope = math.tan(math.radians(spec.get("backrest_deg", 15)))

    def surface(y):                                              # mattress top height at y
        return flat + max(0.0, y - hinge) * slope

    skin = material(stage, "skin", [0.86, 0.68, 0.56], 0.6)
    pillow = material(stage, "pillow", [0.95, 0.95, 0.93], 0.95)
    hair = material(stage, "hair", [0.25, 0.18, 0.12], 0.9)
    gown = material(stage, "gown", [0.72, 0.82, 0.88], 0.95)
    trousers = material(stage, "trousers", [0.45, 0.55, 0.66], 0.95)
    socks = material(stage, "socks", [0.93, 0.93, 0.92], 0.95)
    base = "/World/Custom/patient"
    o = lambda y, lift: [y, surface(y) + lift]                    # (y, z) of a point lifted above the mattress
    # pillow and head at the top of the backrest
    py, pz = o(head_end - 0.20, 0.06)
    _oriented(stage, base + "/pillow", "box", [cx, py - 0.18, surface(py - 0.18) + 0.06], [cx, py + 0.15, surface(py + 0.15) + 0.06], 0.55, 0.12, pillow)
    hy, hz = o(head_end - 0.24, 0.23)
    shape(stage, base + "/head", [cx, hy, hz], [0.19, 0.21, 0.22], skin, "sphere")
    shape(stage, base + "/hair", [cx, hy + 0.05, hz + 0.03], [0.20, 0.15, 0.19], hair, "sphere")
    # torso along the backrest, hips at the bend
    sh_y, hip_y = head_end - 0.42, hinge - 0.10
    _oriented(stage, base + "/torso", "box", [cx, hip_y, surface(hip_y) + 0.11], [cx, sh_y, surface(sh_y) + 0.11], 0.42, 0.20, gown)
    shape(stage, base + "/neck", [cx, sh_y + 0.07, surface(sh_y + 0.07) + 0.16], [0.10, 0.10, 0.10], skin, "sphere")
    # legs and feet on the flat part
    knee_y, ankle_y = hip_y - 0.45, hip_y - 0.88
    for k, dx in enumerate((-0.11, 0.11)):
        _oriented(stage, f"{base}/thigh_{k}", "cylinder", [cx + dx, hip_y, flat + 0.08], [cx + dx, knee_y, flat + 0.075], 0.15, 0, trousers)
        _oriented(stage, f"{base}/shin_{k}", "cylinder", [cx + dx, knee_y, flat + 0.075], [cx + dx, ankle_y, flat + 0.06], 0.11, 0, trousers)
        shape(stage, f"{base}/foot_{k}", [cx + dx, ankle_y - 0.04, flat + 0.10], [0.09, 0.10, 0.16], socks)
    # arms: shoulder -> elbow along the backrest, forearm -> hand on the mattress beside the hips
    for side, dx in (("left", 0.27), ("right", -0.27)):
        shoulder = [cx + dx, sh_y - 0.02, surface(sh_y - 0.02) + 0.13]
        elbow = [cx + dx * 1.04, hinge + 0.02, surface(hinge + 0.02) + 0.07]
        wrist = [cx + dx * 1.04, hip_y - 0.22, flat + 0.06]
        bare = side == "left"                                    # the left arm is bare: the patch would go here
        _oriented(stage, f"{base}/{side}_upper_arm", "cylinder", shoulder, elbow, 0.10, 0, skin if bare else gown)
        _oriented(stage, f"{base}/{side}_forearm", "cylinder", elbow, wrist, 0.085, 0, skin)
        if bare:
            _PATIENT["left_forearm"] = (elbow, wrist)
            add_semantics(stage, f"{base}/{side}_forearm", "patient_arm")     # so its pixels can be measured
        shape(stage, f"{base}/{side}_hand", [wrist[0], wrist[1] - 0.06, flat + 0.05], [0.08, 0.13, 0.05], skin, "sphere")
    add_semantics(stage, base, "patient")


def build_patch(stage, cfg):
    """A plain beige skin patch on the top of the bare left forearm. Hidden unless a case sets ``patch: plain``."""
    elbow, wrist = _PATIENT["left_forearm"]
    w, l = cfg["custom"]["patch"]["size_m"]
    mx, my, mz = [(a + b) / 2 for a, b in zip(elbow, wrist)]
    tape = material(stage, "patch_tape", [0.93, 0.86, 0.74], 0.8)
    shape(stage, "/World/Custom/patch", [mx, my, mz + 0.043], [w, l, 0.006], tape)
    add_semantics(stage, "/World/Custom/patch", "skin_patch")
    set_patch(stage, False)


def set_patch(stage, visible):
    from pxr import UsdGeom
    img = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Custom/patch"))
    img.MakeVisible() if visible else img.MakeInvisible()


def build_trolley_mattress(stage, cfg, props):
    """The gurney prop is a bare frame; give it a mattress and a pillow."""
    spec = cfg["custom"]["trolley_mattress"]
    (x0, y0, _), (x1, y1, _) = props[spec["prop"]]["min"], props[spec["prop"]]["max"]
    z = spec.get("top_m", 0.80)
    cx, cy, length = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) - 0.35
    pad = material(stage, "trolley_pad", [0.20, 0.40, 0.62], 0.85)
    sheet = material(stage, "pillow", [0.95, 0.95, 0.93], 0.95)
    shape(stage, "/World/Custom/trolley_mattress/pad", [cx, cy, z], [0.58, length, 0.08], pad)
    shape(stage, "/World/Custom/trolley_mattress/pillow", [cx, cy + length / 2 - 0.25, z + 0.07], [0.45, 0.30, 0.07], sheet)


def build_iv_pump(stage, cfg):
    """An infusion pump clamped to an IV pole. Its front (screen and model label) faces -Y, toward the ward door."""
    x, y = cfg["custom"]["iv_pole_pump"]["position"]
    steel = material(stage, "pole_steel", [0.75, 0.76, 0.78], 0.3, 0.8)
    body = material(stage, "pump_body", [0.90, 0.91, 0.90], 0.5)
    screen = material(stage, "pump_screen", [0.10, 0.16, 0.20], 0.2)
    base = "/World/Custom/iv_pump"
    shape(stage, base + "/foot", [x, y, 0.02], [0.55, 0.55, 0.03], steel, "cylinder")
    shape(stage, base + "/pole", [x, y, 1.0], [0.03, 0.03, 1.95], steel, "cylinder")
    shape(stage, base + "/hook", [x, y, 1.97], [0.30, 0.02, 0.02], steel)
    pw, pd, ph = cfg["custom"]["iv_pole_pump"].get("pump_size_m", [0.22, 0.14, 0.28])
    shape(stage, base + "/pump", [x, y - 0.08, 1.15], [pw, pd, ph], body)
    shape(stage, base + "/screen", [x, y - 0.08 - pd / 2 - 0.002, 1.15 + ph / 2 - 0.045], [pw * 0.5, 0.005, 0.05], screen)
    shape(stage, base + "/bag", [x + 0.12, y, 1.80], [0.04, 0.14, 0.22], material(stage, "iv_bag", [0.90, 0.95, 0.97], 0.2))
    add_semantics(stage, base, "infusion_pump")


def build_mri_scanner(stage, cfg):
    """A closed-bore MRI scanner built from shapes; the bore opening faces -X (toward the Zone IV door)."""
    cx, cy = cfg["custom"]["mri_scanner"]["center"]
    shell = material(stage, "mri_shell", [0.95, 0.96, 0.97], 0.35)
    ring = material(stage, "mri_ring", [0.70, 0.74, 0.80], 0.4)
    bore = material(stage, "mri_bore", [0.12, 0.13, 0.15], 0.6)
    pad = material(stage, "mri_pad", [0.38, 0.55, 0.72], 0.8)
    grey = material(stage, "mri_grey", [0.55, 0.57, 0.60], 0.5)
    base, zc = "/World/Custom/mri_scanner", 1.05
    shape(stage, base + "/housing", [cx + 0.85, cy, zc], [1.5, 2.2, 2.1], shell)
    shape(stage, base + "/front", [cx + 0.05, cy, zc], [2.05, 2.05, 0.30], shell, "cylinder", [0, 90, 0])
    shape(stage, base + "/bore_ring", [cx - 0.12, cy, zc], [0.86, 0.86, 0.06], ring, "cylinder", [0, 90, 0])
    shape(stage, base + "/bore", [cx + 0.55, cy, zc], [0.70, 0.70, 1.60], bore, "cylinder", [0, 90, 0])
    shape(stage, base + "/table_base", [cx - 1.10, cy, 0.30], [1.30, 0.50, 0.60], grey)
    shape(stage, base + "/table_top", [cx - 0.75, cy, 0.66], [2.60, 0.56, 0.08], grey)
    shape(stage, base + "/table_pad", [cx - 0.75, cy, 0.72], [2.50, 0.50, 0.05], pad)
    add_semantics(stage, base, "mri_scanner")
    paper(stage, base + "/label", ["MR-2"], 0.36, 0.14, [cx - 0.11, cy, zc + 0.78], yaw=-90,
          background="#e8edf2", ink="#28364a", semantic="label_scanner")


def build_detector(stage, cfg):
    door = cfg["layout"]["rooms"]["scanner"]["door"]
    x = cfg["layout"]["rooms"]["scanner"]["x_m"][0] - 0.18
    half = cfg["layout"]["door_width_m"] / 2 + 0.12
    post = material(stage, "detector_post", [0.30, 0.34, 0.40], 0.4)
    light = material(stage, "detector_light", [0.95, 0.75, 0.15], 0.3)
    for k, s in enumerate((-1, 1)):
        y = door["center_m"] + s * half
        shape(stage, f"/World/Custom/detector/post_{k}", [x, y, 0.9], [0.14, 0.18, 1.8], post)
        shape(stage, f"/World/Custom/detector/lamp_{k}", [x, y, 1.82], [0.12, 0.16, 0.04], light)
    add_semantics(stage, "/World/Custom/detector", "ferromagnetic_detector")


def _rect_outline(stage, base, x0, y0, x1, y1, width, mat, sides=("s", "n", "w", "e")):
    z, h = 0.003, 0.006
    if "s" in sides: shape(stage, base + "/s", [(x0 + x1) / 2, y0, z], [x1 - x0, width, h], mat)
    if "n" in sides: shape(stage, base + "/n", [(x0 + x1) / 2, y1, z], [x1 - x0, width, h], mat)
    if "w" in sides: shape(stage, base + "/w", [x0, (y0 + y1) / 2, z], [width, y1 - y0, h], mat)
    if "e" in sides: shape(stage, base + "/e", [x1, (y0 + y1) / 2, z], [width, y1 - y0, h], mat)


def parking_label_size(cfg, name):
    """(width, height) in metres of a parking spot's painted name."""
    sizes = cfg["custom"].get("parking_labels_m", {})
    return tuple(sizes.get(name, sizes.get("default", [0.36, 0.22])))


def parking_yaw(cfg, y):
    """Floor letters face up; their top points away from the scanner (north spots read facing north, south spots facing south)."""
    return 0.0 if y > cfg["custom"]["mri_scanner"]["center"][1] else 180.0


def build_floor_markings(stage, cfg):
    c = cfg["custom"]
    red = material(stage, "gauss_200", [0.82, 0.12, 0.10], 0.6)
    yellow = material(stage, "gauss_100", [0.95, 0.78, 0.10], 0.6)
    blue = material(stage, "parking", [0.15, 0.35, 0.70], 0.6)
    (x0, y0), (x1, y1) = c["gauss_lines"]["line_200_xy"]
    _rect_outline(stage, "/World/Custom/gauss_200", x0, y0, x1, y1, 0.07, red, ("s", "n", "w"))
    (x0, y0), (x1, y1) = c["gauss_lines"]["line_100_xy"]
    _rect_outline(stage, "/World/Custom/gauss_100", x0, y0, x1, y1, 0.07, yellow, ("s", "n", "w"))
    for name, (x, y) in c["parking_spots"].items():
        _rect_outline(stage, f"/World/Custom/parking_{name}", x - 0.32, y - 0.25, x + 0.32, y + 0.25, 0.04, blue)
        # the spot name painted on the floor, upright for a robot standing by the scanner and looking at that wall
        paper(stage, f"/World/Custom/parking_{name}/text", [name], *parking_label_size(cfg, name), [x, y, 0.008], yaw=parking_yaw(cfg, y),
              pitch=-90, background="#eef1f4", ink="#1d3f78", semantic=f"parking_{name}")
    add_semantics(stage, "/World/Custom/gauss_200", "gauss_line_200")
    add_semantics(stage, "/World/Custom/gauss_100", "gauss_line_100")


# ------------------------------------------------------------------ printed panels (placeholders for now)
def _panel_paper(stage, p, lines):
    x, y, z = p["position"]
    paper(stage, f"/World/Panels/{p['name']}", lines, p["size"][0], p["size"][1], [x, y, z],
          yaw=float(p.get("yaw", 0)), pitch=float(p.get("pitch", 0)), background=p.get("background", "#f5f2e7"),
          ink=p.get("ink", "#14212b"), title=p.get("title", False), semantic=f"panel_{p['name']}")


def build_panels(stage, cfg):
    board = material(stage, "panel_board", [0.30, 0.32, 0.35], 0.6)
    for p in cfg["panels"]:
        w, h = p["size"]
        x, y, z = p["position"]
        yaw, pitch = float(p.get("yaw", 0)), float(p.get("pitch", 0))
        _panel_paper(stage, p, p["lines"])
        if not pitch:                                 # wall-mounted or hanging: a thin backing board behind the sheet
            nx, ny = math.sin(math.radians(yaw)), -math.cos(math.radians(yaw))   # direction the face looks
            shape(stage, f"/World/Panels/{p['name']}_board", [x - nx * 0.012, y - ny * 0.012, z],
                  [abs(ny) * (w + 0.04) + abs(nx) * 0.015, abs(nx) * (w + 0.04) + abs(ny) * 0.015, h + 0.04], board)


def set_panel_lines(stage, cfg, name, lines):
    """Rewrite one panel's printed text (removes and rebuilds its sheet; the backing board stays)."""
    spec = next(p for p in cfg["panels"] if p["name"] == name)
    stage.RemovePrim(f"/World/Panels/{name}")
    _panel_paper(stage, spec, lines)


def build_scene(sim_app, stage, cfg):
    build_layout(stage, cfg)
    props = place_props(sim_app, stage, cfg)
    build_patient(stage, cfg, props)
    build_patch(stage, cfg)
    build_trolley_mattress(stage, cfg, props)
    build_iv_pump(stage, cfg)
    build_mri_scanner(stage, cfg)
    build_detector(stage, cfg)
    build_floor_markings(stage, cfg)
    build_panels(stage, cfg)
    for _ in range(5):
        sim_app.update()
    return props
