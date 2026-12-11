"""
kitchen — pure-geometry reach/zone overlap check. NO Isaac Sim import, no GPU
needed — this is meant to be run standalone with plain `python3` to validate
counter/robot layout numbers before any scene is ever built.

Model: each Franka's reach is a flat 2D disk (radius `reach_m`) centered at
its base position, projected onto the counter plane. This is a deliberate
simplification — it ignores joint limits, orientation-dependent reach, and
singularities; real Franka *practical* dexterous reach is somewhat less than
the 850mm rated max used here. Documented limitation, same spirit as
living_room's fixed-object-yaw note in its own scene_builder.py.

A robot's PRIVATE ZONE is a disk of radius `private_radius_m` centered
EXACTLY at that robot's own base position (not offset toward the counter's
middle — offsetting toward center was tried by hand during design and it
only shrinks the safety margin against the neighboring corner robot, since
it moves the zone closer to that neighbor).

Run standalone (loads kitchen/config.yaml):
    python3 "kitchen/reach_check.py"

Importable:
    from reach_check import check_layout
    passed, report = check_layout(robots, center_zone, reach_m, private_radius_m)
"""

import math
import os
import sys


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def horizontal_reach(reach_m, base_z, work_plane_z):
    """
    The reach actually available IN the work plane, for an arm whose base
    sits at base_z and whose work surface is at work_plane_z.

    The rated reach is a sphere of radius reach_m about the base. Slicing
    that sphere at a height dz above the base leaves a disk of radius
    sqrt(reach^2 - dz^2) — so a floor-mounted arm spends part of its reach
    just climbing to counter height and has correspondingly less left to
    work across the surface. Returns 0.0 when the work plane is at or
    beyond the arm's vertical limit (it cannot touch the surface at all).
    """
    dz = abs(work_plane_z - base_z)
    if dz >= reach_m:
        return 0.0
    return math.sqrt(reach_m * reach_m - dz * dz)


def check_layout(robots, zones, center_zone, reach_m, private_radius_m,
                  base_z=0.0, work_plane_z=None, scale=1.0):
    """
    robots: dict of name -> {"x": float, "y": float, "role": str} — world XY
        of each robot's base, plus which zone (by name) it's responsible for.
    zones: dict of zone_name -> {"x": float, "y": float} — world XY of each
        ingredient zone's anchor. INDEPENDENT of the robots: a zone is not
        assumed to sit at its robot's base (config.yaml's zones.placements
        and robots: are separate knobs), so "can robot A actually reach the
        bread zone" is a real question this has to check, not a given.
    center_zone: {"x": float, "y": float, "radius_m": float} — the shared
        center disk every robot must be able to fully reach.
    reach_m: rated reach radius of the UNSCALED robot (Franka Panda ~0.85 m).
    private_radius_m: r_z, radius of every zone's private disk.
    base_z: world Z of the robot bases (config.yaml's robot_asset.mount).
    work_plane_z: world Z of the surface being worked on (the counter top).
        None means "same plane as the base" — a pure 2D check, the old
        behaviour.
    scale: robot_asset.scale — the rated reach is multiplied by this, since
        a scaled-up robot has a proportionally longer arm.

    Returns (passed: bool, report: str): base separation, reach radius and
    center radius, flagging any pairwise overlap.
    """
    names = list(robots)
    lines = []
    passed = True

    rated = reach_m * scale
    if work_plane_z is None:
        effective = rated
        lines.append(
            f"reach_m={reach_m:.3f} x scale {scale:g} = {rated:.3f} rated  "
            f"(no work-plane offset applied)"
        )
    else:
        effective = horizontal_reach(rated, base_z, work_plane_z)
        dz = abs(work_plane_z - base_z)
        lines.append(
            f"reach_m={reach_m:.3f} x scale {scale:g} = {rated:.3f} rated (spherical)"
        )
        lines.append(
            f"  base_z={base_z:.3f}  work_plane_z={work_plane_z:.3f}  "
            f"vertical gap dz={dz:.3f}"
        )
        if effective <= 0.0:
            lines.append(
                f"  -> HORIZONTAL reach in the work plane = 0.000  ** the arm "
                f"cannot touch the work surface AT ALL at this mount height "
                f"and scale (dz {dz:.3f} >= reach {rated:.3f}) **"
            )
            passed = False
        else:
            lines.append(
                f"  -> HORIZONTAL reach in the work plane = "
                f"sqrt({rated:.3f}^2 - {dz:.3f}^2) = {effective:.4f}  "
                f"(this is what every check below uses)"
            )
    reach_m = effective

    lines.append("")
    lines.append(
        f"effective_reach_m={reach_m:.4f}  private_radius_m={private_radius_m:.3f}  "
        f"center_radius_m={center_zone['radius_m']:.3f}"
    )

    lines.append("")
    lines.append("-- robot bases --")
    for name in names:
        r = robots[name]
        lines.append(f"  {name} ({r.get('role', '?')}): ({r['x']:+.4f}, {r['y']:+.4f})")
    lines.append("-- zone anchors --")
    for zname, z in zones.items():
        lines.append(f"  {zname}: ({z['x']:+.4f}, {z['y']:+.4f})")

    lines.append("")
    lines.append("-- base separations --")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            d = _dist((robots[a]["x"], robots[a]["y"]), (robots[b]["x"], robots[b]["y"]))
            lines.append(f"  {a}-{b}: {d:.4f} m")

    lines.append("")
    lines.append("-- each robot reaches the shared center zone --")
    center_xy = (center_zone["x"], center_zone["y"])
    for name in names:
        d = _dist((robots[name]["x"], robots[name]["y"]), center_xy)
        have = d + center_zone["radius_m"]
        ok = have <= reach_m
        margin = reach_m - have
        passed = passed and ok
        lines.append(
            f"  {name}: dist_to_center={d:.4f}  +center_radius={center_zone['radius_m']:.3f}"
            f" = {have:.4f}  <= reach {reach_m:.3f}?  {'PASS' if ok else 'FAIL'}"
            f"  (margin {margin:+.4f} m)"
        )

    lines.append("")
    lines.append("-- each robot reaches its OWN zone --")
    for name in names:
        role = robots[name].get("role")
        if role not in zones:
            lines.append(f"  {name}: role={role!r} has no matching zone anchor -- SKIPPED")
            continue
        z = zones[role]
        d = _dist((robots[name]["x"], robots[name]["y"]), (z["x"], z["y"]))
        have = d + private_radius_m
        ok = have <= reach_m
        margin = reach_m - have
        passed = passed and ok
        lines.append(
            f"  {name} -> {role}: dist={d:.4f}  +private_radius={private_radius_m:.3f}"
            f" = {have:.4f}  <= reach {reach_m:.3f}?  {'PASS' if ok else 'FAIL'}"
            f"  (margin {margin:+.4f} m)"
        )

    lines.append("")
    lines.append("-- pairwise: robot j's reach vs. a zone that ISN'T its own (must NOT overlap) --")
    for zname, z in zones.items():
        zi = (z["x"], z["y"])
        for name in names:
            if robots[name].get("role") == zname:
                continue
            d = _dist((robots[name]["x"], robots[name]["y"]), zi)
            required = reach_m + private_radius_m
            ok = d >= required
            margin = d - required
            passed = passed and ok
            status = "SAFE (no overlap)" if ok else "OVERLAP -- FLAG"
            lines.append(
                f"  {name} reach vs. {zname} zone: dist={d:.4f}  required >= {required:.3f}"
                f"  {status}  (margin {margin:+.4f} m)"
            )

    lines.append("")
    lines.append(
        "RESULT: " + ("ALL CHECKS PASS" if passed else
                       "FAILED -- at least one overlap/reach check failed, see FAIL/FLAG lines above")
    )
    return passed, "\n".join(lines)


def zone_anchors(cfg):
    """
    Zone anchors from config.yaml's zones.placements, falling back to the
    pose of whichever robot has that role for any zone left unspecified
    (so an older config without a placements: block still works, and
    behaves exactly as it did when zones were coupled to robots).
    Shared by reach_check's CLI and render_kitchen.py, so both agree on
    exactly where every zone is.
    """
    placements = (cfg.get("zones", {}) or {}).get("placements") or {}
    role_to_robot = {r["role"]: r for r in cfg["robots"].values()}
    anchors = {}
    for zone in cfg["ingredients"]:
        p = placements.get(zone)
        if p is None:
            p = role_to_robot.get(zone)
            if p is None:
                raise KeyError(
                    f"zone '{zone}' has no entry in zones.placements and no robot "
                    f"with role '{zone}' to fall back to — add one or the other "
                    f"to config.yaml."
                )
        anchors[zone] = {"x": p["x"], "y": p["y"], "yaw_deg": p.get("yaw_deg", 0.0)}
    return anchors


def resolve_base_z(cfg, counter_top_z):
    """
    World Z of the robot bases, from config.yaml's robot_asset.mount:
    "floor" -> 0.0, "counter" -> the counter top, or an explicit number
    (a pedestal height). Shared by reach_check's CLI and render_kitchen.py
    so both agree on where the robots actually stand.
    """
    mount = (cfg.get("robot_asset", {}) or {}).get("mount", "floor")
    if isinstance(mount, (int, float)):
        return float(mount)
    mount = str(mount).strip().lower()
    if mount == "floor":
        return 0.0
    if mount == "counter":
        return float(counter_top_z)
    raise ValueError(
        f"robot_asset.mount must be 'floor', 'counter', or a number — got {mount!r}"
    )


def _load_from_config(config_path=None):
    import yaml

    if config_path is None:
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return _args_from_cfg(cfg)


def _args_from_cfg(cfg):
    robots = {name: {"x": r["x"], "y": r["y"], "role": r["role"]}
              for name, r in cfg["robots"].items()}
    zones = zone_anchors(cfg)
    # Counter (and therefore the shared center zone) is always centered at
    # world origin in this project's convention — see config.yaml's counter: block.
    center_zone = {"x": 0.0, "y": 0.0, "radius_m": cfg["zones"]["center_radius_m"]}
    counter_top_z = cfg["counter"]["height_m"]
    return {
        "robots": robots,
        "zones": zones,
        "center_zone": center_zone,
        "reach_m": cfg["robot_asset"]["reach_m"],
        "private_radius_m": cfg["zones"]["private_radius_m"],
        "base_z": resolve_base_z(cfg, counter_top_z),
        # The ingredients sit on the counter top, so that's the plane the
        # arms actually have to work in.
        "work_plane_z": counter_top_z,
        "scale": (cfg.get("robot_asset", {}) or {}).get("scale", 1.0),
    }


def main():
    passed, report = check_layout(**_load_from_config())
    print(report)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
