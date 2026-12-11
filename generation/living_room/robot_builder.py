"""
Places identical humanoid robots around the table (living_room).

One function does the real work: place_robot() references the robot USD,
grounds it (feet at z=0) regardless of its authored rest-pose bbox, rotates
it to face the table center, and returns the world-space position of its
camera-eye link (torso_link/d435_link for G1) for use as a look-at camera
origin. We deliberately do NOT use the link's own orientation — the caller
builds a fresh look-at transform from this position toward the object, so
camera aim is exact regardless of quirks in the robot's default joint pose.

place_robot() also accepts an optional `chest_bar` config to make otherwise
-identical robots tellable apart: a small colored bar mounted on the chest
(see _add_chest_bar) — deliberately NOT a recolor of the G1 mesh itself.
An earlier attempt at that (2026-08-27) made robots go
invisible entirely, traced to the G1 reference's internal scenegraph
instancing; a separate overlay prim sidesteps that failure mode completely.
"""

import math

from pxr import UsdGeom, Usd, Gf


def _ground_offset_z(stage, prim_path):
    """World-space Z of the lowest point of the referenced robot at its
    current (unrotated-in-Z-sensitive-way) transform. Rotation about Z and
    XY translation never change a prim's Z-extent, so this is safe to call
    once, before or after RotateZ/translate are set."""
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    return rng.GetMin()[2]


def _add_chest_bar(robot_prim_path, x, y, yaw_deg, body_height_m, bar_cfg):
    """
    A small colored bar mounted on the robot's chest, for visual team
    distinction. A separate, non-instanced VisualCuboid — NOT a modification
    of the G1 mesh/materials at all, unlike the color attempt that broke
    robot visibility once already (see module docstring).

    Positioned at a configurable fraction of the robot's own standing height
    (default 0.8 — see `height_fraction` below; G1's proportions put actual
    chest height noticeably higher than a human's ~58%; 0.75/0.02 were
    intermediate corrections on 2026-08-31 before landing on 0.8/0.077 —
    the current defaults — via user testing against real renders) and
    offset forward along the robot's own facing direction (yaw_deg), so it
    sits proud of the torso surface instead of embedded inside it. Rotated
    to match yaw_deg too (a plain rotation about
    world Z — the SAME rotation place_robot() already applies to the whole
    robot via RotateZOp, just expressed as a quaternion for VisualCuboid's
    `orientation` kwarg — not the riskier "realign one local axis to a
    different world axis" case this project deliberately avoided elsewhere,
    e.g. for the circular window), so the bar reads as "across the chest"
    from any camera angle, not just when viewed along a world axis.

    bar_cfg: {width_m, height_m, thickness_m, color, height_fraction,
    forward_offset_m} — all optional, see config.yaml's
    teams.*.robots[].chest_bar for defaults. height_fraction is 0-1 of the
    robot's own standing height (from its bounding box, not a fixed meters
    value, so it stays correct if the robot asset or its pose ever
    changes) — raise/lower it directly in config.yaml if the default isn't
    quite at chest height. forward_offset_m is how far in front of the
    robot's own root/pelvis axis the bar sits — NOT how far in front of the
    actual chest surface (the root axis and the torso surface aren't the
    same distance from center, and this function has no independent way to
    measure the torso's own depth) — so a "sticker flush on the chest"
    look is a matter of dialing this down until it stops floating in open
    air in front of the body, per-robot if needed.
    """
    from isaacsim.core.api.objects import VisualCuboid
    import numpy as np

    width = bar_cfg.get("width_m", 0.14)
    height = bar_cfg.get("height_m", 0.05)
    thickness = bar_cfg.get("thickness_m", 0.001)
    color = bar_cfg.get("color", (0.85, 0.10, 0.10))
    height_fraction = bar_cfg.get("height_fraction", 0.8)
    forward_offset = bar_cfg.get("forward_offset_m", 0.077)

    chest_z = body_height_m * height_fraction
    yaw_rad = math.radians(yaw_deg)
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
    bar_x = x + forward_offset * fx
    bar_y = y + forward_offset * fy

    half = yaw_rad / 2.0
    orientation = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])

    VisualCuboid(
        prim_path=robot_prim_path + "/_chest_bar", name="chest_bar",
        position=np.array([bar_x, bar_y, chest_z]),
        orientation=orientation,
        scale=np.array([thickness, width, height]),
        color=np.array(color),
    )


def place_robot(sim_app, stage, robot_cfg, prim_path, azimuth_deg, distance_m,
                 target_xy=(0.0, 0.0), chest_bar=None):
    """
    Place one robot at (azimuth_deg, distance_m) around target_xy, facing it.

    robot_cfg: the `robot_asset` block from config.yaml
        {usd_path, camera_link, forward_axis}. Only forward_axis="+x" is
        implemented (ROS REP-103 convention, standard for Isaac humanoid
        USD exports) — this is verified visually in Step 0, not assumed
        blindly.
    chest_bar: optional {width_m, height_m, thickness_m, color} — if given,
        mounts a small colored bar on the robot's chest (see
        _add_chest_bar) so teammates are tellable apart. If None, no bar.
    Returns (prim_path, camera_eye_world_xyz).
    """
    if robot_cfg.get("forward_axis", "+x") != "+x":
        raise NotImplementedError(
            f"forward_axis={robot_cfg.get('forward_axis')!r} not implemented; "
            f"only '+x' (ROS REP-103) is wired up in place_robot()."
        )

    az = math.radians(azimuth_deg)
    x = target_xy[0] + distance_m * math.cos(az)
    y = target_xy[1] + distance_m * math.sin(az)
    yaw_deg = azimuth_deg + 180.0   # face the target: local +X -> -radial direction

    xform = UsdGeom.Xform.Define(stage, prim_path)
    translate_op = xform.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(x, y, 0.0))
    xform.AddRotateZOp().Set(yaw_deg)

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(robot_cfg["usd_path"])
    for _ in range(3):
        sim_app.update()

    # Ground the feet: shift Z so the robot's lowest point sits at world z=0.
    min_z = _ground_offset_z(stage, prim_path)
    translate_op.Set(Gf.Vec3d(x, y, -min_z))
    for _ in range(2):
        sim_app.update()

    if chest_bar:
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        rng = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
        body_height_m = rng.GetMax()[2] - rng.GetMin()[2]
        _add_chest_bar(prim_path, x, y, yaw_deg, body_height_m, chest_bar)

    camera_link_path = geom_path + "/" + robot_cfg["camera_link"]
    cam_prim = stage.GetPrimAtPath(camera_link_path)
    if not cam_prim.IsValid():
        raise RuntimeError(
            f"camera_link '{robot_cfg['camera_link']}' not found under {geom_path} "
            f"— check robot_asset.camera_link in config.yaml against the USD's prim tree."
        )
    world_mat = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())
    eye = (world_mat[3][0], world_mat[3][1], world_mat[3][2])

    return prim_path, eye
