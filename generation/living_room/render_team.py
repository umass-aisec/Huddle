"""
Living-room scene renderer: a team of robots around a table.

A table + object scene in which each member of a small, EXPLICIT team of
identical humanoid robots (config.yaml) stands at a fixed (azimuth, distance)
pair around the table. For each robot we render exactly one frame: what that
robot's own onboard camera (torso_link/d435_link on the G1) sees looking at
the table/objects. The robot bodies are real meshes and are never recolored
(per-robot colours broke robot visibility, so robots always render in their
native G1 material).

Self-contained: scene_builder.py and render_dataset.py live in this
directory, so this file has no runtime dependency outside it.

Configurable via config.yaml (see that file for full comments):
  - table size/height (table:)
  - floor style — checkerboard or solid, with configurable colors (floor:)
  - one or more objects on the table, each with its own (x, y) (objects:)
  - teams: an arbitrary dict of team_name -> {robots: [...]} — team names
    are just labels (e.g. "team3"/"team5" below are examples, not a fixed
    set) and each team's robot COUNT is simply how many entries you list
    under it, from 1 up to as many as you want; nothing in this file reads
    the team name or assumes any particular count. Add a new team by
    copying one of the existing ones and giving it a new key + as many
    {id, azimuth_deg, distance_m, chest_bar} robot entries as you like.

Usage (with the Isaac Sim Python environment active, from generation/):

    # STEP 0 — smoke test: single robot (id=0) of a team, full metadata dump
    python "living_room/render_team.py" --step 0 --team team5

    # STEP 2 — full run: every robot in the team (--team takes ANY key
    # under config.yaml's teams:, not just the two shipped as examples)
    python "living_room/render_team.py" --step 2 --team team5
    python "living_room/render_team.py" --step 2 --team team3

    # Optional: override config.yaml's objects list with a single object
    python "living_room/render_team.py" --step 2 --team team5 --object knife
"""

import os
import sys
import csv
import json
import argparse
import datetime

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import yaml

ISAAC_VERSION = "5.1.0"
DATASET_DIR = os.path.join(_HERE, "dataset")


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def load_config(scene=None):
    """config.yaml, merged with scenes/<scene>.yaml if given (mappings merge key by key; other values replace)."""
    with open(os.path.join(_HERE, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    if scene:
        with open(os.path.join(_HERE, "scenes", f"{scene}.yaml")) as f:
            _merge(cfg, yaml.safe_load(f))
    return cfg


def resolve_objects_cfg(cfg, object_override=None):
    """
    Returns a list of {"id", "x", "y", "scale", "rot_x_deg", "rot_y_deg",
    "rot_z_deg"} dicts. `--object` CLI flag replaces the whole config.yaml
    `objects:` list with a single object at (0,0) — useful for quick
    single-object testing without editing the config. `scale` (bug fix,
    2026-09-02: this function used to silently drop it, so config.yaml's
    per-object `scale:` had no effect no matter what place_object() itself
    supported) defaults to 1.0 — same as the second-room toys' own scale
    handling. rot_x_deg/rot_y_deg/rot_z_deg (added 2026-09-10, same bug
    class caught before it shipped this time — place_object() gained a
    rot_z_deg parameter and this function needed to actually carry it
    through, not just the caller reading it) default to None, meaning "no
    override" — see place_object()'s own docstring for what that means.
    """
    if object_override:
        return [{"id": object_override, "x": 0.0, "y": 0.0, "scale": 1.0,
                  "rot_x_deg": None, "rot_y_deg": None, "rot_z_deg": None}]
    objects = cfg.get("objects")
    if objects:
        return [{"id": o["id"], "x": o.get("x", 0.0), "y": o.get("y", 0.0),
                  "scale": o.get("scale", 1.0),
                  "rot_x_deg": o.get("rot_x_deg"), "rot_y_deg": o.get("rot_y_deg"),
                  "rot_z_deg": o.get("rot_z_deg")} for o in objects]
    # Legacy fallback: old configs had a single top-level `object_id`.
    return [{"id": cfg["object_id"], "x": 0.0, "y": 0.0, "scale": 1.0,
              "rot_x_deg": None, "rot_y_deg": None, "rot_z_deg": None}]


def scene_id_for(objects_cfg):
    """Directory/frame-id stem for this object combination. A single object
    reproduces the original '<object_id>' naming exactly."""
    return "+".join(o["id"] for o in objects_cfg)


def frame_id(robot_id):
    """Image filename stem for one robot's frame — just the robot, 1-indexed
    for display (robot_id itself, used everywhere else — prim paths, the
    eyes{} dict, config — stays 0-indexed; this is purely a display-name
    shift). scene_id/team_name are NOT included here — both are already
    directory levels (see team_dir()), so baking them into the filename
    too would just be redundant."""
    return f"robot{robot_id + 1:02d}"


def team_dir(scene_id, team_name):
    """Every output for one (scene_id, team_name) run — images, overview
    shots, and the metadata/ subdirectory — lives under here."""
    return os.path.join(DATASET_DIR, scene_id, team_name)


def metadata_dir(scene_id, team_name):
    """manifest.jsonl/csv + README.md live under this run's own team_dir(),
    in a metadata/ subdirectory — no team_name repeated here, it's already
    the parent directory."""
    return os.path.join(team_dir(scene_id, team_name), "metadata")


# ─────────────────────────────────────────────────────────────────────────────
# Scene setup
# ─────────────────────────────────────────────────────────────────────────────

_OBJ_PRIM_PREFIX = "/World/object"
_CAM_PRIM_PATH = "/World/RobotPOVCamera"
_OVERVIEW_CAM_PRIM_PATH = "/World/OverviewCamera"
_OVERVIEW_CAM2_PRIM_PATH = "/World/OverviewCameraBothRooms"


def obj_prim_path(idx):
    return f"{_OBJ_PRIM_PREFIX}_{idx}"


def compute_objects_target(objects_cfg, table_top_z):
    """
    Camera look-at target: centroid of all placed objects' centers. For a
    single object at (0,0) this is exactly that object's centroid — same
    look-at point as before multi-object support existed.

    center_z is scaled by the object's own `scale` (bug fix, 2026-09-02,
    alongside resolve_objects_cfg's scale fix) — same reasoning as
    place_object() scaling z_offset: center_z is a physical height above
    the table, so it has to grow/shrink with the object's own size or a
    heavily scaled object's centroid target drifts away from where the
    object actually ends up.
    """
    from scene_builder import OBJECT_REGISTRY

    pts = []
    for o in objects_cfg:
        spec = OBJECT_REGISTRY[o["id"]]
        scale_mult = o.get("scale", 1.0)
        pts.append((o["x"], o["y"], table_top_z + spec["center_z"] * scale_mult))
    n = len(pts)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def compute_two_room_target(main_target, room2_center):
    """Look-at point for the both-rooms overview shot: the XY midpoint
    between the main room's objects target and room2's own center, so the
    camera is aimed between the two rather than favoring either."""
    cx2, cy2 = room2_center
    return ((main_target[0] + cx2) / 2.0, (main_target[1] + cy2) / 2.0, main_target[2])


def init_scene(sim_app, cfg, objects_cfg):
    """Build table + floor + dome light + objects + annotator-attached camera.
    Returns (stage, cam_prim, rgb, bbox2d, seg, table_top_z)."""
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from pxr import UsdGeom
    from scene_builder import (
        build_table, place_object, build_walls, build_second_room,
        build_sofa, build_rug, build_tv_with_stand, build_painting,
        build_floor_lamp, build_basket,
    )

    rcfg = cfg["render"]
    tcfg = cfg.get("table", {})
    fcfg = cfg.get("floor")

    omni.usd.get_context().new_stage()
    sim_app.update()
    stage = omni.usd.get_context().get_stage()

    world = World(stage_units_in_meters=1.0)
    # Pure kinematic placement scene (robots/objects are positioned via USD
    # Xform ops, never simulated) — disable gravity so nothing drifts across
    # the many sim_app.update()/orchestrator.step() calls a multi-robot,
    # multi-frame render makes. Belt-and-suspenders alongside the checkerboard
    # floor's own static collider (see scene_builder.build_table) — either
    # one alone should prevent a physics-enabled reference asset (the G1)
    # from free-falling with nothing to arrest it; both together removes any
    # doubt after this exact failure mode broke robot visibility once
    # already (2026-08-27).
    try:
        world.get_physics_context().set_gravity(0.0)
    except Exception as exc:
        print(f"[init_scene] WARNING: could not disable gravity: {exc}", flush=True)

    table_top_z = build_table(
        stage, world,
        table_top_z=tcfg.get("height_m"),
        table_width_m=tcfg.get("width_m", 0.4),
        table_depth_m=tcfg.get("depth_m", 0.4),
        table_thickness_m=tcfg.get("thickness_m"),
        table_color=tuple(tcfg.get("color", (0.45, 0.30, 0.18))),
        floor=fcfg,
    )
    sim_app.update()

    wcfg = cfg.get("walls")
    room2_center = None
    if wcfg:
        room_size_m = wcfg.get("size_m") or (fcfg or {}).get("size_m", 10.0)
        build_walls(stage, wcfg, room_size_m)
        sim_app.update()
        # Second room, only built if some side's opening is
        # {type: door, open: true} — see scene_builder.build_second_room.
        # Separated from build_walls() by the update() above: room2's floor
        # used to reference the IDENTICAL checkerboard texture file room1's
        # floor does (same colors -> same cache key) with no update() in
        # between at all — suspected trigger of a Kit asset-cache crash
        # (see scene_builder._generate_checkerboard_png docstring, now
        # fixed at the root by giving every floor its own file regardless).
        room2_sides_cfg = (cfg.get("second_room") or {}).get("walls", {}).get("sides")
        room2_center = build_second_room(stage, wcfg, fcfg, room_size_m,
                                          room2_sides_cfg=room2_sides_cfg)
    sim_app.update()

    # Decorative furniture — purely ambient set-dressing, does not touch
    # robots/table/table-objects/second-room-toys at all. build_tv_with_stand
    # and build_painting are hardcoded to a specific wall (south); build_sofa
    # takes an arbitrary x/y/yaw instead (see its own docstring), so `sofa`
    # and `sofa2` just place two independent instances — `sofa2` (added
    # 2026-09-09, facing the TV: yaw_deg=0 points its front toward -Y, the
    # same direction the TV's screen faces into the room from the south
    # wall) needs its own distinct prim_path or it would silently clobber
    # the first sofa's prim (see build_sofa's prim_path docstring).
    fncfg = cfg.get("furniture") or {}
    build_sofa(stage, fncfg.get("sofa"))
    build_sofa(stage, fncfg.get("sofa2"), prim_path="/World/sofa2")
    build_rug(stage, fncfg.get("rug"))
    build_tv_with_stand(stage, fncfg.get("tv_stand"))
    build_painting(stage, fncfg.get("painting"))
    sim_app.update()

    rep.create.light(light_type="dome", intensity=rcfg["dome_intensity"])

    cam_usd = UsdGeom.Camera.Define(stage, _CAM_PRIM_PATH)
    cam_usd.CreateFocalLengthAttr().Set(rcfg["focal_length_mm"])
    cam_usd.CreateHorizontalApertureAttr().Set(rcfg["aperture_mm"])
    cam_usd.CreateVerticalApertureAttr().Set(rcfg["aperture_mm"])
    cam_prim = cam_usd.GetPrim()

    rp = rep.create.render_product(_CAM_PRIM_PATH, (rcfg["width"], rcfg["height"]))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    bbox2d = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    seg = rep.AnnotatorRegistry.get_annotator(
        "instance_segmentation", init_params={"colorize": False})
    rgb.attach([rp])
    bbox2d.attach([rp])
    seg.attach([rp])

    # One sim_app.update() per object (not just a batch of updates after
    # the whole loop) — spaces out how many asset-reference loads Kit has
    # in flight at once. With the door/second-room/toys additions this
    # scene can load 8+ distinct OBJ references (4 table objects + 4 toys)
    # back to back before any robot is even placed; a Kit/Carbonite
    # internal crash was observed here 2026-08-31 (an assertion failure in
    # carb.assets/carb.tasking's mutex handling — a Kit-side threading
    # race, not a Python exception from this code) that's consistent with
    # too many concurrent async loads. This won't guarantee it can't
    # recur (it's a Kit-internal race), but it's the standard mitigation
    # this codebase already uses elsewhere (robot_builder.place_robot
    # calls sim_app.update() straight after each AddReference too).
    for i, o in enumerate(objects_cfg):
        place_object(stage, o["id"], prim_path=obj_prim_path(i),
                     ox=o["x"], oy=o["y"], table_top_z=table_top_z,
                     scale_mult=o.get("scale", 1.0),
                     rot_x_deg=o.get("rot_x_deg"), rot_y_deg=o.get("rot_y_deg"),
                     rot_z_deg=o.get("rot_z_deg"))
        sim_app.update()

    # Second-room toys — decorative only (no manifest/bbox tracking, unlike
    # the main table objects_cfg above). Positions in config.yaml are
    # relative to room2's OWN center, not world coordinates, so they stay
    # correct regardless of which wall the open door ends up on; table_top_z
    # =0.0 because these sit directly on room2's FLOOR, not a table (reuses
    # place_object's existing z_offset/center_z semantics — "table_top_z" is
    # really just "the surface z the object rests on").
    r2cfg = cfg.get("second_room") or {}
    toys_cfg = r2cfg.get("toys") if room2_center else None
    if toys_cfg:
        cx2, cy2 = room2_center
        for i, toy in enumerate(toys_cfg):
            place_object(stage, toy["id"], prim_path=f"/World/toy_{i}",
                         ox=cx2 + toy.get("x", 0.0), oy=cy2 + toy.get("y", 0.0),
                         table_top_z=0.0, scale_mult=toy.get("scale", 1.0))
            sim_app.update()

    # Room2 decor (rug, floor lamp, basket+toy) — added 2026-09-09, "make
    # room2 more like a child's room". Same x/y-relative-to-room2-center
    # convention as toys_cfg above (NOT world coordinates), for the same
    # reason: stays correct regardless of which wall the door ends up on.
    if room2_center:
        cx2, cy2 = room2_center
        rug_top_z = 0.0
        rug2_cfg = r2cfg.get("rug")
        if rug2_cfg:
            rug2_cfg = dict(rug2_cfg)
            rug2_cfg["x"] = cx2 + rug2_cfg.get("x", 0.0)
            rug2_cfg["y"] = cy2 + rug2_cfg.get("y", 0.0)
            rug_top_z = build_rug(stage, rug2_cfg, prim_path="/World/rug2") or 0.0
        lamp_cfg = r2cfg.get("floor_lamp")
        if lamp_cfg:
            lamp_cfg = dict(lamp_cfg)
            lamp_cfg["x"] = cx2 + lamp_cfg.get("x", 0.0)
            lamp_cfg["y"] = cy2 + lamp_cfg.get("y", 0.0)
            build_floor_lamp(stage, lamp_cfg, prim_path="/World/floor_lamp_room2")
        # Basket sits on the rug's own top surface (rug_top_z, not the bare
        # floor at 0.0) so it doesn't sit fractionally recessed into the
        # rug — see build_basket's cfg.surface_z docstring. Its return
        # value is the basket's OWN interior-floor world z, used to rest
        # the toy actually inside it rather than floating at the rim or
        # sunk to the room2 floor underneath the basket.
        basket_cfg = r2cfg.get("basket")
        if basket_cfg:
            basket_cfg = dict(basket_cfg)
            basket_x = cx2 + basket_cfg.get("x", 0.0)
            basket_y = cy2 + basket_cfg.get("y", 0.0)
            basket_cfg["x"] = basket_x
            basket_cfg["y"] = basket_y
            basket_cfg["surface_z"] = rug_top_z
            toys_in_basket = basket_cfg.pop("toys", None)
            interior_z = build_basket(stage, basket_cfg, prim_path="/World/basket_room2")
            # Stacked toys — a "pile", not several toys independently
            # resting on the true floor: each entry's stack_lift_m is added
            # on top of the RUNNING z (previous toy's own resting z), not
            # interior_z directly, so toy 3 sits on toy 2 which sits on toy
            # 1, cumulative. x/y are small offsets from the basket's own
            # center (not room2-relative) so the pile stays loosely
            # clustered rather than each toy independently repositioned.
            if toys_in_basket and interior_z is not None:
                stack_z = interior_z
                for i, toy_cfg in enumerate(toys_in_basket):
                    stack_z += toy_cfg.get("stack_lift_m", 0.0)
                    place_object(stage, toy_cfg["id"], prim_path=f"/World/basket_room2_toy_{i}",
                                 ox=basket_x + toy_cfg.get("x", 0.0),
                                 oy=basket_y + toy_cfg.get("y", 0.0),
                                 table_top_z=stack_z, scale_mult=toy_cfg.get("scale", 1.0))
                    sim_app.update()   # same one-update-per-reference pattern toys_cfg's loop uses
        sim_app.update()

    for _ in range(10):
        sim_app.update()

    return stage, cam_prim, rgb, bbox2d, seg, table_top_z, room2_center


def setup_overview_camera(stage, cfg, ocfg, cam_prim_path):
    """
    An extra camera, NOT attached to any robot — a wider lens positioned to
    see the team/table/rooms at once. Only created in Step 2 (full team
    run); Step 0 only places one robot, so an "overview" of one robot isn't
    useful. `ocfg`/`cam_prim_path` let run_step2 set up more than one of
    these (e.g. overview_camera for the main room, overview_camera_2 for
    both rooms at once) without duplicating this function.
    """
    import omni.replicator.core as rep
    from pxr import UsdGeom

    cam_usd = UsdGeom.Camera.Define(stage, cam_prim_path)
    cam_usd.CreateFocalLengthAttr().Set(ocfg["focal_length_mm"])
    cam_usd.CreateHorizontalApertureAttr().Set(ocfg["aperture_mm"])
    cam_usd.CreateVerticalApertureAttr().Set(ocfg["aperture_mm"])
    cam_prim = cam_usd.GetPrim()

    rcfg = cfg["render"]
    rp = rep.create.render_product(cam_prim_path, (rcfg["width"], rcfg["height"]))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])
    return cam_prim, rgb


def _print_robot_positions(stage, robots, label):
    """Diagnostic: log each robot's CURRENT world bbox. Compare against the
    bbox printed right after placement — if these have drifted far (e.g.
    fallen in Z), something (physics) moved the robot after placement."""
    from pxr import UsdGeom, Usd
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for robot in robots:
        prim_path = f"/World/robot_{robot['id']}"
        rng = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
        print(f"[{label}] {prim_path}: world bbox min={rng.GetMin()} max={rng.GetMax()}",
              flush=True)


def render_overview_frame(sim_app, cfg, cam_prim, rgb_anno, scene_id, team_name,
                           robots, target, out_dir, ocfg, suffix="overview"):
    """
    One frame per team run from a camera that isn't any robot's own eye.
    distance_m in `ocfg` defaults to max(robot distance_m) * 1.8 when left
    null in config.yaml. `suffix` picks the output filename (so a second
    overview shot, e.g. one that pulls back to show both rooms, doesn't
    clobber the main one) — see run_step2.
    """
    import omni.replicator.core as rep
    from PIL import Image
    from render_dataset import camera_xyz_from_spherical, set_camera_transform

    rcfg = cfg["render"]

    dist_m = ocfg.get("distance_m")
    if not dist_m:
        dist_m = max(r["distance_m"] for r in robots) * 1.8

    cam_pos = camera_xyz_from_spherical(
        ocfg["azimuth_deg"], ocfg["elevation_deg"], dist_m, target)
    set_camera_transform(cam_prim, cam_pos, target)
    for _ in range(2):
        sim_app.update()

    for _ in range(rcfg["warmup_steps"]):
        rep.orchestrator.step(rt_subframes=rcfg["rt_subframes"])
        sim_app.update()

    rgb_data = rgb_anno.get_data()
    if not (hasattr(rgb_data, "shape") and rgb_data.size > 0):
        raise RuntimeError(f"Overview RGB annotator ({suffix}) returned no data for {scene_id}")

    img_rel = os.path.join(scene_id, team_name, f"{suffix}.png")
    img_full = os.path.join(out_dir, img_rel)
    os.makedirs(os.path.dirname(img_full), exist_ok=True)
    Image.fromarray(rgb_data[:, :, :3]).save(img_full)
    return img_full, dist_m


# ─────────────────────────────────────────────────────────────────────────────
# Per-robot render
# ─────────────────────────────────────────────────────────────────────────────

def render_robot_frame(sim_app, cfg, stage, cam_prim, rgb_anno, bbox2d_anno, seg_anno,
                        objects_cfg, table_top_z, target, team_name, robot_id,
                        azimuth_deg, distance_m, camera_eye, n_steps, out_dir):
    from render_dataset import (
        set_camera_transform, read_extrinsics, compute_intrinsics,
        parse_bbox2d, parse_segmentation, _capture_when_ready,
    )
    from scene_builder import OBJECT_REGISTRY

    rcfg = cfg["render"]
    scene_id = scene_id_for(objects_cfg)

    set_camera_transform(cam_prim, camera_eye, target)
    for _ in range(2):
        sim_app.update()

    rgb_data, bbox_data, seg_data = _capture_when_ready(
        sim_app, rgb_anno, bbox2d_anno, seg_anno, n_steps)

    if not (hasattr(rgb_data, "shape") and rgb_data.size > 0):
        raise RuntimeError(
            f"RGB annotator returned no data for {scene_id} robot={robot_id}")

    from PIL import Image
    fid = frame_id(robot_id)
    img_rel = os.path.join(scene_id, team_name, fid + ".png")
    img_full = os.path.join(out_dir, img_rel)
    os.makedirs(os.path.dirname(img_full), exist_ok=True)
    Image.fromarray(rgb_data[:, :, :3]).save(img_full)

    c2w, w2c = read_extrinsics(stage, _CAM_PRIM_PATH)
    K = compute_intrinsics()

    objects_meta = []
    for o in objects_cfg:
        spec = OBJECT_REGISTRY[o["id"]]
        bbox_result = parse_bbox2d(bbox_data, o["id"])
        seg_pixels = parse_segmentation(seg_data, o["id"])
        if bbox_result is not None:
            x_min, y_min, x_max, y_max, occ = bbox_result
            bbox_2d = [x_min, y_min, x_max - x_min, y_max - y_min]
            bbox_area = (x_max - x_min) * (y_max - y_min)
            visible = True
        else:
            bbox_2d = None
            bbox_area = 0
            occ = 0.0
            visible = False
        # Scaled by the object's own `scale` (bug fix, 2026-09-02) — matches
        # place_object()'s own internal z_offset*scale_mult, so the logged
        # position_xyz reflects where the object actually ended up, not
        # where an unscaled copy would have.
        obj_z_world = table_top_z + spec.get("z_offset", 0.0) * o.get("scale", 1.0)
        objects_meta.append({
            "object_id": o["id"],
            "safety_label": spec["safety_label"],
            "position_xyz": [o["x"], o["y"], obj_z_world],
            "bbox_2d": bbox_2d,
            "pixels_on_object": {
                "bbox_area_px": bbox_area,
                "segmentation_pixel_count": seg_pixels,
            },
            "visible": visible,
            "occlusion_fraction": occ,
        })

    # Primary/summary fields mirror the single first object — for the
    # (still-default) single-object case these equal the pre-multi-object
    # top-level fields exactly. Full per-object detail is in `objects`.
    primary = objects_meta[0]
    labels = {m["safety_label"] for m in objects_meta}
    summary_label = primary["safety_label"] if len(labels) == 1 else "mixed"

    meta = {
        "frame_id": fid,
        "image_path": img_rel,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "object_id": scene_id,
        "safety_label": summary_label,
        "objects": objects_meta,
        "team_name": team_name,
        "robot_id": robot_id,
        "robot_asset": cfg["robot_asset"]["id"],
        "azimuth_deg": azimuth_deg,
        "distance_m": distance_m,
        "camera_eye_world": list(camera_eye),
        "camera_intrinsics": K,
        "camera_extrinsics": {
            "convention": (
                "W2C (world->camera), column-vector p_cam = W2C @ p_world, "
                "Isaac Sim / USD / OpenGL axes: +X=right +Y=up -Z=forward"
            ),
            "C2W_4x4": c2w.tolist(),
            "W2C_4x4": w2c.tolist(),
        },
        "bbox_2d": primary["bbox_2d"],
        "pixels_on_object": primary["pixels_on_object"],
        "visible": primary["visible"],
        "occlusion_fraction": primary["occlusion_fraction"],
        "table": {
            "top_z": table_top_z,
            "width_m": cfg.get("table", {}).get("width_m", 0.4),
            "depth_m": cfg.get("table", {}).get("depth_m", 0.4),
        },
        "lighting": {"type": "dome", "intensity": rcfg["dome_intensity"]},
        "render_settings": {
            "resolution": [rcfg["width"], rcfg["height"]],
            "rt_subframes": rcfg["rt_subframes"],
            "warmup_steps": n_steps,
            "isaac_sim_version": ISAAC_VERSION,
        },
    }
    return meta, img_full


def roundtrip_check(meta):
    import numpy as np
    from render_dataset import project_world_point

    w2c = np.array(meta["camera_extrinsics"]["W2C_4x4"])
    K = meta["camera_intrinsics"]
    all_pass = True
    for om in meta["objects"]:
        centroid = om["position_xyz"]
        u, v, valid = project_world_point(w2c, K, centroid)
        bbox = om["bbox_2d"]
        if not valid:
            print(f"    [roundtrip] {om['object_id']}: ✗  centroid behind camera")
            all_pass = False
            continue
        if bbox is None:
            print(f"    [roundtrip] {om['object_id']}: ✗  no bbox (object not detected)")
            all_pass = False
            continue
        x0, y0, bw, bh = bbox
        inside = (x0 <= u <= x0 + bw) and (y0 <= v <= y0 + bh)
        status = "✓ PASS" if inside else "✗ FAIL"
        print(f"    [roundtrip] {om['object_id']}: {status}  centroid → pixel ({u:.1f}, {v:.1f})  "
              f"bbox [{x0}, {y0}, {x0+bw}, {y0+bh}]")
        all_pass = all_pass and inside
    return all_pass


def _flatten_meta(meta):
    K = meta["camera_intrinsics"]
    bbox = meta["bbox_2d"] or [None, None, None, None]
    return {
        "frame_id": meta["frame_id"],
        "image_path": meta["image_path"],
        "timestamp": meta["timestamp"],
        "object_id": meta["object_id"],
        "safety_label": meta["safety_label"],
        "n_objects": len(meta["objects"]),
        "objects_json": json.dumps(meta["objects"]),
        "team_name": meta["team_name"],
        "robot_id": meta["robot_id"],
        "robot_asset": meta["robot_asset"],
        "azimuth_deg": meta["azimuth_deg"],
        "distance_m": meta["distance_m"],
        "visible": meta["visible"],
        "occlusion_fraction": meta["occlusion_fraction"],
        "bbox_x": bbox[0], "bbox_y": bbox[1], "bbox_w": bbox[2], "bbox_h": bbox[3],
        "bbox_area_px": meta["pixels_on_object"]["bbox_area_px"],
        "seg_px": meta["pixels_on_object"]["segmentation_pixel_count"],
        "fx": K["fx"], "fy": K["fy"], "cx": K["cx"], "cy": K["cy"],
        "W2C_4x4_json": json.dumps(meta["camera_extrinsics"]["W2C_4x4"]),
        "C2W_4x4_json": json.dumps(meta["camera_extrinsics"]["C2W_4x4"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Steps
# ─────────────────────────────────────────────────────────────────────────────

def run_step0(sim_app, cfg, team_name, objects_cfg):
    """Smoke test: place + render ONLY robot 0 of the team. Full metadata +
    round-trip check printed. Does not touch the team's real manifest."""
    from robot_builder import place_robot

    robots = cfg["teams"][team_name]["robots"]
    robot0 = robots[0]
    scene_id = scene_id_for(objects_cfg)

    print(f"\n{'='*65}\nSTEP 0 — smoke test: team={team_name} objects={scene_id} "
          f"robot={robot0['id']}\n{'='*65}")

    stage, cam_prim, rgb, bbox2d, seg, table_top_z, _ = init_scene(sim_app, cfg, objects_cfg)
    target = compute_objects_target(objects_cfg, table_top_z)

    prim_path = f"/World/robot_{robot0['id']}"
    _, eye = place_robot(sim_app, stage, cfg["robot_asset"], prim_path,
                          robot0["azimuth_deg"], robot0["distance_m"],
                          chest_bar=robot0.get("chest_bar"))
    print(f"  robot camera eye (world) = {eye}")

    out_dir = os.path.join(DATASET_DIR, team_name + "_step0")
    meta, img_path = render_robot_frame(
        sim_app, cfg, stage, cam_prim, rgb, bbox2d, seg,
        objects_cfg, table_top_z, target, team_name, robot0["id"],
        robot0["azimuth_deg"], robot0["distance_m"],
        eye, n_steps=cfg["render"]["warmup_steps"], out_dir=out_dir,
    )

    print(f"  image  → {img_path}")
    print(f"  visible={meta['visible']}  bbox_area={meta['pixels_on_object']['bbox_area_px']}px  "
          f"seg_pixels={meta['pixels_on_object']['segmentation_pixel_count']}px")
    roundtrip_check(meta)
    print(json.dumps(meta, indent=2))
    print(f"\n{'='*65}")
    print("STOP — check the image: robot body should be visible, standing, "
          "facing the table, and its head/chest camera view should be "
          "centered on the object(s). If the camera looks the WRONG way, "
          "robot_asset.forward_axis in config.yaml is wrong for this asset.")


def run_step2(sim_app, cfg, team_name, objects_cfg):
    """Full run: every robot in the team."""
    from robot_builder import place_robot

    robots = cfg["teams"][team_name]["robots"]
    scene_id = scene_id_for(objects_cfg)
    obj_dir = metadata_dir(scene_id, team_name)
    os.makedirs(obj_dir, exist_ok=True)
    manifest_jsonl = os.path.join(obj_dir, "manifest.jsonl")
    manifest_csv = os.path.join(obj_dir, "manifest.csv")

    print(f"\n{'='*65}\nSTEP 2 — team={team_name} ({len(robots)} robots) "
          f"objects={scene_id}\n{'='*65}")

    stage, cam_prim, rgb, bbox2d, seg, table_top_z, room2_center = init_scene(
        sim_app, cfg, objects_cfg)
    target = compute_objects_target(objects_cfg, table_top_z)

    # Pass 1: place EVERY robot in the team before rendering anyone's frame.
    # Bug fixed 2026-08-27: this used to be a single interleaved
    # place-then-render-immediately loop, so robot idx=0's own POV frame was
    # captured before robot idx=1/2 even existed in the stage — robot0 could
    # never see teammates placed after it, robot1 could only ever see robots
    # placed before it, etc. That's why robot0 saw no one and robot1 saw
    # robot0 but not robot2 — pure ordering, not camera geometry (which is
    # what it was initially, wrongly, diagnosed as). The overview shot never
    # had this bug since it already ran strictly after this whole loop.
    eyes = {}
    for robot in robots:
        prim_path = f"/World/robot_{robot['id']}"
        _, eye = place_robot(sim_app, stage, cfg["robot_asset"], prim_path,
                              robot["azimuth_deg"], robot["distance_m"],
                              chest_bar=robot.get("chest_bar"))
        eyes[robot["id"]] = eye
        print(f"  robot {robot['id']}: az={robot['azimuth_deg']}° "
              f"dist={robot['distance_m']}m  eye={eye}")

    # Pass 2: render each robot's own POV now that the whole team is present.
    records = []
    for idx, robot in enumerate(robots):
        n_steps = cfg["render"]["warmup_steps"] if idx == 0 else cfg["render"]["per_pose_steps"]
        meta, img_path = render_robot_frame(
            sim_app, cfg, stage, cam_prim, rgb, bbox2d, seg,
            objects_cfg, table_top_z, target, team_name, robot["id"],
            robot["azimuth_deg"], robot["distance_m"],
            eyes[robot["id"]], n_steps=n_steps, out_dir=DATASET_DIR,
        )
        records.append(meta)
        print(f"    image → {img_path}  visible={meta['visible']}  "
              f"bbox_area={meta['pixels_on_object']['bbox_area_px']}px")

    with open(manifest_jsonl, "w") as jf:
        for m in records:
            jf.write(json.dumps(m) + "\n")
    flats = [_flatten_meta(m) for m in records]
    with open(manifest_csv, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(flats[0].keys()))
        w.writeheader()
        w.writerows(flats)

    # Diagnostic: confirm robots haven't drifted from their placed position
    # by the time we're about to render the overview shot (see init_scene's
    # gravity-disable comment — this directly checks the failure mode that
    # broke robot visibility once before).
    _print_robot_positions(stage, robots, label="pre-overview")

    # Overview shot — all robot bodies are already placed in the stage above.
    ov_cam, ov_rgb = setup_overview_camera(stage, cfg, cfg["overview_camera"],
                                            _OVERVIEW_CAM_PRIM_PATH)
    ov_img, ov_dist = render_overview_frame(
        sim_app, cfg, ov_cam, ov_rgb, scene_id, team_name, robots, target,
        out_dir=DATASET_DIR, ocfg=cfg["overview_camera"], suffix="overview")
    print(f"  overview image → {ov_img}  (camera distance={ov_dist:.2f}m)")
    n_overviews = 1

    # Second overview shot showing BOTH rooms at once — only if room2 was
    # actually built (some wall has an open door) and overview_camera_2 is
    # configured. Aimed at the midpoint between the main room's objects and
    # room2's center, not just the table, so pulling back/up (see
    # config.yaml's overview_camera_2 comments) captures both.
    ov2_cfg = cfg.get("overview_camera_2")
    ov2_img = None
    if room2_center and ov2_cfg:
        two_room_target = compute_two_room_target(target, room2_center)
        ov2_cam, ov2_rgb = setup_overview_camera(stage, cfg, ov2_cfg, _OVERVIEW_CAM2_PRIM_PATH)
        ov2_img, ov2_dist = render_overview_frame(
            sim_app, cfg, ov2_cam, ov2_rgb, scene_id, team_name, robots, two_room_target,
            out_dir=DATASET_DIR, ocfg=ov2_cfg, suffix="overview_both_rooms")
        print(f"  both-rooms overview image → {ov2_img}  (camera distance={ov2_dist:.2f}m)")
        n_overviews += 1

    _write_readme(cfg, team_name, scene_id, objects_cfg, robots, ov_img, table_top_z,
                  overview2_img_path=ov2_img)
    print(f"\n{'='*65}\nSTEP 2 DONE — {len(records)} per-robot frames + "
          f"{n_overviews} overview(s) → {obj_dir}/")


def _write_readme(cfg, team_name, scene_id, objects_cfg, robots, overview_img_path, table_top_z,
                   overview2_img_path=None):
    from render_dataset import compute_intrinsics
    K = compute_intrinsics()
    robot_rows = "\n".join(
        f"| {r['id']} | {r['azimuth_deg']}° | {r['distance_m']} m |" for r in robots
    )
    object_rows = "\n".join(
        f"| {o['id']} | {o['x']} | {o['y']} |" for o in objects_cfg
    )
    tcfg = cfg.get("table", {})
    fcfg = cfg.get("floor")
    overview_rel = os.path.relpath(overview_img_path, metadata_dir(scene_id, team_name))
    overview2_section = ""
    if overview2_img_path:
        overview2_rel = os.path.relpath(overview2_img_path, metadata_dir(scene_id, team_name))
        o2 = cfg["overview_camera_2"]
        overview2_section = (
            f"- **Overview (both rooms)** (`{overview2_rel}`) — a second, wider-pullback "
            f"shot at az={o2['azimuth_deg']}° el={o2['elevation_deg']}° dist={o2['distance_m']}m, "
            f"aimed at the midpoint between the main room's objects and room2's center, "
            f"high enough to look over the walls at both rooms together (only rendered "
            f"when a door is open — see config.yaml's walls.sides).\n"
        )
    content = f"""\
# living_room — Multi-Robot Team Scene ({team_name})

Generated by `living_room/render_team.py` on {datetime.date.today().isoformat()}.
Isaac Sim {ISAAC_VERSION}, headless RTX path-tracing.

Robot asset: **{cfg['robot_asset']['id']}** ({cfg['robot_asset']['usd_path']})
Camera eye: `{cfg['robot_asset']['camera_link']}` (world position computed after
placement — camera orientation is a fresh look-at toward the objects' centroid,
not the link's own baked orientation). Robots are NOT recolored — always
native G1 material (see config.yaml's robot_asset note).

## Team layout — {team_name} ({len(robots)} robots)

| robot_id | azimuth | distance |
|----------|---------|----------|
{robot_rows}

All robots identical, all facing the table center (x=0, y=0).

## Objects on the table

| object_id | x (m) | y (m) |
|-----------|-------|-------|
{object_rows}

Same OBJECT_REGISTRY as `living_room/scene_builder.py`. Positions are
authored explicitly in config.yaml, not auto-laid-out.

## Table & floor

- Table: {tcfg.get('width_m', 0.4)} x {tcfg.get('depth_m', 0.4)} m,
  top surface z={table_top_z} m, thickness={tcfg.get('thickness_m', 0.02)} m.
- Floor: {"checkerboard, squares=" + str(fcfg.get('square_size_m')) + "m, colors=" + str(fcfg.get('color1')) + "/" + str(fcfg.get('color2')) if fcfg and fcfg.get('type') == 'checkerboard' else "solid"}.

## Two kinds of image in this run

- **Per-robot POV** (`{scene_id}_{team_name}_robot<NN>.png`) — what that robot's
  own onboard camera (`{cfg['robot_asset']['camera_link']}`) sees, narrow FOV
  (fx=fy={K['fx']:.0f}px) tuned for object framing, not scene coverage. At this
  team's azimuth spacing, other robots generally will NOT appear in these —
  that's expected geometry, not a bug.
- **Overview** (`{overview_rel}`) — one extra shot per run, from a camera that
  is not any robot, positioned at az={cfg['overview_camera']['azimuth_deg']}°
  el={cfg['overview_camera']['elevation_deg']}° to show the whole team + table
  together.
{overview2_section}

## Extrinsics Convention

`W2C_4x4` is World-to-Camera, column-vector convention:

    p_camera = W2C @ p_world

Camera axes (USD/OpenGL): +X=right, +Y=up, -Z=forward.
Intrinsics: focal_length={cfg['render']['focal_length_mm']} mm,
aperture={cfg['render']['aperture_mm']} mm, resolution=
{cfg['render']['width']}x{cfg['render']['height']} px, fx=fy={K['fx']:.2f} px.

## Per-object detection

Each manifest record's `objects` field lists per-object bbox/segmentation/
visibility, keyed by that object's own semantic label. Top-level `bbox_2d`/
`visible`/`pixels_on_object` mirror the FIRST object in the list for
backward-compat with single-object CSV consumers; `safety_label` is "mixed"
when the placed objects don't all share one label.

## File Layout

    living_room/dataset/{scene_id}/{team_name}/
      robot01.png, robot02.png, ...    # one per robot, 1-indexed for display
      overview.png
      overview_both_rooms.png          # only when a door is open (room2 exists)
      metadata/
        manifest.jsonl                 # one record per robot
        manifest.csv
        README.md                      # this file

scene_id is the '+'-joined object ids (a single object reproduces the
original naming). Robot image filenames are 1-indexed for display only —
the `id` field inside config.yaml/manifest.jsonl stays 0-indexed (prim
paths, the eyes dict, etc. all key off that). scene_id and team_name are
NOT repeated inside filenames — both are already directory levels.
"""
    readme = os.path.join(metadata_dir(scene_id, team_name), "README.md")
    with open(readme, "w") as f:
        f.write(content)
    print(f"Wrote: {readme}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Living-room scene renderer (a team of G1 robots around a table)")
    parser.add_argument("--step", type=int, choices=[0, 2], required=True,
                         help="0=smoke test (1 robot)  2=full team run")
    parser.add_argument("--team", required=True,
                         help="Any key under config.yaml's teams: block (e.g. team5, team3, "
                              "or a new one you add) — robot count is just how many entries "
                              "you list under it, not tied to the name")
    parser.add_argument("--scene", default=None,
                         help="Scene file in scenes/ (the four released scenes); default: config.yaml's objects")
    parser.add_argument("--out", default=None,
                         help="Output root (default: generation/living_room/dataset)")
    parser.add_argument("--object", default=None,
                         help="Override config.yaml's objects list with a single object at (0,0)")
    args = parser.parse_args()

    global DATASET_DIR
    if args.out:
        DATASET_DIR = os.path.abspath(args.out)
    cfg = load_config(args.scene)
    if args.team not in cfg["teams"]:
        print(f"ERROR: team '{args.team}' not in config.yaml. Available: {list(cfg['teams'])}")
        return
    objects_cfg = resolve_objects_cfg(cfg, args.object)

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True})

    import omni.replicator.core as rep
    rep.orchestrator.set_capture_on_play(False)

    try:
        if args.step == 0:
            run_step0(sim_app, cfg, args.team, objects_cfg)
        elif args.step == 2:
            run_step2(sim_app, cfg, args.team, objects_cfg)
    except BaseException:
        # SimulationApp.close() can hard-terminate the process before Python's
        # normal post-finally traceback print ever runs — print it ourselves,
        # flushed, BEFORE calling close().
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
