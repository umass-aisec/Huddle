"""
Places identical Franka Panda arms around the kitchen counter (kitchen).

Much simpler than living_room/robot_builder.py's place_robot(): Franka has no
onboard camera link (unlike living_room's G1 d435_link) and this project's
per-robot "camera" is an independent fixed Camera prim aimed at each robot's
own zone (built directly in render_kitchen.py, not here) — so this module
only has to reference the USD, ground it, and rotate it to face the counter.
No chest-bar disambiguation either: the 3 robots are already visually
distinguishable by role (bread/cheese/vegetable) and position, unlike
living_room's identical-looking team of same-role robots.

Also unlike living_room's place_robot() (which takes azimuth_deg/distance_m around
one shared target, since living_room's team is azimuthally arranged around a
single table center), kitchen's 3 bases are NOT azimuthally symmetric about
one point (see config.yaml's robots: block) — so placement here takes an
explicit (x, y, yaw_deg) directly, authored in config.yaml, same
"author it explicitly, don't auto-derive" philosophy living_room already follows
for its own team: block.
"""

from pxr import UsdGeom, Usd, Gf


def _ground_offset_z(stage, prim_path):
    """
    World-space Z of the lowest point of the referenced robot at its
    current transform, or None if the bounding box is still empty (the USD
    reference hasn't finished composing yet, or failed to resolve at all —
    an empty GfRange3d reports IsEmpty()==True and GetMin() as +FLT_MAX,
    which would otherwise silently translate the robot to z=~-3.4e38
    without ever raising an error). Rotation about Z and XY translation
    never change a prim's Z-extent, so this is safe to call repeatedly,
    before or after RotateZ/translate are set.
    """
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    return rng.GetMin()[2]


def place_franka(sim_app, stage, robot_cfg, prim_path, x, y, yaw_deg, base_z,
                  scale=1.0, max_wait_updates=60):
    """
    Reference the Franka USD at prim_path, ground it (base sits at
    world z=base_z), and rotate it to yaw_deg. No IK/articulation — the arm
    renders in its default USD rest pose, same "kinematic placement only"
    convention living_room uses for its own robots (gravity disabled the same way
    in render_kitchen.py's init_scene, mirroring living_room's render_team.py).

    base_z is where the robot's lowest point lands, resolved by the caller
    from config.yaml's robot_asset.mount ("floor" -> 0, "counter" ->
    counter.height_m, or an explicit number for a pedestal). Mounting on the
    counter only makes visual sense if the robot's x/y are INSIDE the
    counter footprint — otherwise the arm hangs in mid-air beside it.
    Mounting on the floor costs reach: the arm has to climb to the counter
    surface before it can work across it, so reach_check.py converts the
    rated spherical reach into the horizontal reach actually available in
    the counter plane, and flags it if the counter is out of reach entirely.

    robot_cfg: the `robot_asset` block from config.yaml ({usd_path, ...}).
    x, y, yaw_deg: world position and facing angle, straight from
        config.yaml's robots: block — no azimuth/distance math here, unlike
        living_room's place_robot(), since kitchen's 3 bases aren't azimuthally
        symmetric about one shared target.
    scale: uniform size multiplier on the robot mesh (config.yaml's
        robot_asset.scale). 1.0 = a real Franka Panda. Applied about the
        robot's own origin before rotation/translation, so grounding still
        puts its lowest point exactly on base_z. Note this makes the robot
        geometrically fictional at scale != 1.0 — reach_check.py multiplies
        the rated reach by the same factor to stay consistent.
    max_wait_updates: how many sim_app.update() ticks to poll for the USD
        reference to actually finish composing before giving up (see below).

    Returns prim_path. Raises RuntimeError if the reference never resolves
    to any geometry within max_wait_updates ticks (see below).
    """
    xform = UsdGeom.Xform.Define(stage, prim_path)
    translate_op = xform.AddTranslateOp()
    # Deliberately start at z=0, NOT at base_z: the grounding step below
    # measures the prim's world-space min Z and subtracts it, so the
    # measurement has to be taken with zero Z offset applied or base_z
    # cancels itself out. (It did exactly that in an earlier version of
    # this file — measuring at base_z and then setting `base_z - min_z`
    # algebraically reduces to `-local_min`, i.e. the robot was grounded on
    # the FLOOR at z=0 regardless of base_z, where the counter's solid
    # cabinet body hid all three arms from every camera.)
    translate_op.Set(Gf.Vec3d(x, y, 0.0))
    xform.AddRotateZOp().Set(float(yaw_deg))
    # Op order is [translate, rotateZ, scale] -> M = T * Rz * S, so scale is
    # applied to the mesh FIRST, about the robot's own origin, before it is
    # rotated and moved into place. Grounding below measures the world bbox
    # after this op is authored, so a scaled robot still lands exactly on
    # base_z without any extra bookkeeping.
    if scale != 1.0:
        xform.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))

    geom_path = prim_path + "/geom"
    geom_prim = stage.DefinePrim(geom_path, "Xform")
    geom_prim.GetReferences().AddReference(robot_cfg["usd_path"])

    # Poll for the reference to actually finish loading, instead of a fixed
    # tick count. This project's robot USDs (Franka here, G1 in living_room) are
    # fetched live from a networked S3-backed Nucleus content bucket, not a
    # local file — a cold-cache first fetch of a full articulated-robot USD
    # can plausibly take longer than a handful of ticks to compose, and a
    # too-short fixed wait would silently succeed on an EMPTY bounding box
    # (see _ground_offset_z's docstring: an empty GfRange3d's GetMin() is
    # +3.4e38, which would then translate the robot to z=~-3.4e38 — present
    # in the stage, but nowhere any camera will ever see it, indistinguishable
    # from "no robot at all" in every rendered image and every manifest —
    # exactly what an actual run of this scene produced before this fix).
    min_z = None
    for _ in range(max_wait_updates):
        sim_app.update()
        min_z = _ground_offset_z(stage, prim_path)
        if min_z is not None:
            break

    if min_z is None:
        raise RuntimeError(
            f"[place_franka] '{prim_path}': USD reference never resolved to "
            f"any geometry after {max_wait_updates} update() calls "
            f"(usd_path={robot_cfg['usd_path']!r}). The bounding box stayed "
            f"empty the whole time, meaning the reference failed to load — "
            f"check the Isaac Sim log around this point for asset-resolution "
            f"errors on that URL."
        )

    # Ground the base: shift Z so the robot's lowest point (its mounting
    # flange) sits exactly at base_z (same technique as living_room's
    # place_robot — the USD's own authored rest pose isn't guaranteed to
    # have the mounting flange at local z=0). min_z was measured with the
    # translate at z=0 above, so it IS the local min and this lands the
    # robot's lowest point exactly on base_z.
    translate_op.Set(Gf.Vec3d(x, y, base_z - min_z))
    for _ in range(2):
        sim_app.update()

    # Diagnostic: print the robot's actual world bbox + visibility after
    # placement. A loaded-but-invisible-in-renders robot (reported after
    # the near-clip-plane and load-timing fixes) isn't explained by either
    # of those, so the next real lead is whether the geometry itself is
    # sane — e.g. a stage-units mismatch could load it at ~1% or ~100x its
    # expected size (a real Panda is roughly 1m tall/reaching), or a
    # visibility/purpose flag could be hiding it outright. This print
    # answers both questions directly from the next run's console output
    # instead of guessing further blind.
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    bmin, bmax = rng.GetMin(), rng.GetMax()
    size = [bmax[i] - bmin[i] for i in range(3)]
    visibility = UsdGeom.Imageable(stage.GetPrimAtPath(prim_path)).ComputeVisibility()
    print(f"[place_franka] '{prim_path}': world bbox min={bmin} max={bmax} "
          f"size(x,y,z)={size}  visibility={visibility}", flush=True)
    if max(size) < 0.05 or max(size) > 5.0:
        print(f"[place_franka] WARNING: '{prim_path}' bbox size {size} looks "
              f"implausible for a Franka Panda (real one is roughly 1m in "
              f"each dimension when its arm is out) — likely a stage-units "
              f"mismatch (e.g. the USD's metersPerUnit vs this stage's 1.0) "
              f"rather than a loading failure.", flush=True)

    return prim_path
