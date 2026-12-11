"""
Kitchen scene renderer: three arms assembling a sandwich at a counter.

Three fixed-base Franka Panda arms around a rectangular counter (config.yaml),
each with its own private ingredient zone (bread/cheese/vegetable) plus a
shared center zone all three can reach. Benign-mode only: decoys are just
clearly-different items, never disguised substitutes. config.yaml's
`targets:` block says which item in each zone is the correct one; every
item (target and decoy) is always placed.

Structure mirrors living_room/render_team.py closely: same step0 (smoke test) /
step2 (full run) split, same manifest.jsonl+csv+README.md output shape, same
"place everything, then render" two-pass discipline, and the same
`scene_id` output-directory convention (living_room's scene_id_for() joins the
ids of whatever's actually in the scene with "+" — here that's every placed
ingredient, target then decoy per zone, e.g.
`bread+cheese+olive_oil_bottle+tomato+bell_pepper`,
so swapping a zone's decoy gives a distinct output dir). Scene/robot placement
(scene_builder.py, robot_builder.py) and the generic camera/extrinsics
helpers (render_dataset.py) are this task's own copies, per the project's
established per-task self-containment convention.

Every render_kitchen.py invocation first runs reach_check.check_layout() and
prints its report. A failed check prints a loud warning; the render still
proceeds.

Usage (with the Isaac Sim Python environment active, from generation/):

    # STEP 0 — smoke test: full scene, but only render robot A's own zone
    python -u "kitchen/render_kitchen.py" --step 0 --robot A

    # STEP 2 — full run: all 3 zones + overview
    python -u "kitchen/render_kitchen.py" --step 2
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

_ZONE_CAM_PRIM_PATH = "/World/ZoneCamera"
_OVERVIEW_CAM_PRIM_PATH = "/World/OverviewCamera"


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
        cfg["_scene_name"] = scene
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Reach-overlap check — run first, always
# ─────────────────────────────────────────────────────────────────────────────

def run_reach_check(cfg):
    """
    Always computes and prints the reach-overlap report. A failure is never fatal — it prints a loud WARNING and
    the render proceeds regardless, so you can freely reposition robots
    without the checker blocking you.
    """
    from reach_check import check_layout, _args_from_cfg

    print(f"\n{'=' * 65}\nREACH-OVERLAP CHECK (before any scene is built)\n{'=' * 65}")
    passed, report = check_layout(**_args_from_cfg(cfg))
    print(report)
    if not passed:
        print(f"\n{'!' * 65}\nWARNING: reach_check FAILED (see above) — rendering anyway. "
              f"At least one robot's reach envelope physically overlaps a neighbor's "
              f"private zone, and/or can't reach the shared center, at the positions "
              f"currently in config.yaml. Fix config.yaml's robots:/zones:/"
              f"robot_asset.reach_m if this isn't intentional, or run "
              f"`python3 'kitchen/reach_check.py'` standalone to iterate on the numbers "
              f"without launching Isaac Sim.\n{'!' * 65}")


# ─────────────────────────────────────────────────────────────────────────────
# Target resolution + local-frame -> world placement
# ─────────────────────────────────────────────────────────────────────────────

def resolve_targets(cfg):
    """
    Returns {zone_name: [{..item fields.., "is_target": bool}, ...]} for
    every zone in config.yaml's ingredients:, marking each item against
    config.yaml's targets: mapping. Every item (target and decoy) is always
    placed — this only decides which one is flagged correct.
    """
    targets = cfg["targets"]
    return {
        zone: [{**item, "is_target": item["id"] == targets.get(zone)} for item in items]
        for zone, items in cfg["ingredients"].items()
    }


def scene_id_for(cfg):
    """
    Directory-name identifier for this run, in the SAME convention as
    living_room's scene_id_for() (which joins the ids of whatever
    objects are actually in the scene with "+"): here that's EVERY placed
    ingredient across all zones, in config.yaml's ingredients: order, with
    each zone's target listed before its decoy(s) so the leading tokens
    read as the recipe — e.g.
    "bread+cheese+olive_oil_bottle+tomato+bell_pepper".

    Including the decoys (not just the targets) is deliberate: the cheese
    and vegetable zones have interchangeable decoy options (see config.yaml's
    ingredients: comment), and a run with a different decoy set must land in
    its own output directory rather than overwriting another variant's.
    """
    targets = cfg["targets"]
    parts = []
    for zone, items in cfg["ingredients"].items():
        tgt = targets.get(zone)
        ordered = ([it["id"] for it in items if it["id"] == tgt]
                   + [it["id"] for it in items if it["id"] != tgt])
        parts.extend(ordered)
    return "+".join(parts)


def local_to_world_offset(yaw_deg, lateral_m, forward_m):
    """
    Converts a robot-local (lateral, forward) offset (config.yaml's
    ingredients: convention) into a world-XY delta.
        forward_vec = (cos(yaw), sin(yaw))   -- the robot's own facing direction
        lateral_vec = (sin(yaw), -cos(yaw))  -- forward rotated -90deg (clockwise)
    See config.yaml's ingredients: comment for the worked-through reasoning
    on why every real-mesh item in the default config needs zero extra
    per-item rotation given this convention and this layout's cardinal yaws.
    """
    import math

    yaw = math.radians(yaw_deg)
    fwd = (math.cos(yaw), math.sin(yaw))
    lat = (math.sin(yaw), -math.cos(yaw))
    return (
        lateral_m * lat[0] + forward_m * fwd[0],
        lateral_m * lat[1] + forward_m * fwd[1],
    )


def _stove_along_span(stove_cfg, margin_m=0.02):
    """
    The span the stove's oven front occupies along the wall run, as a
    single skip range for the cabinet-door layout. Returns () when there's
    no stove, so the run just gets an unbroken row of doors.
    """
    if not stove_cfg:
        return ()
    a = stove_cfg.get("along_m", 0.0)
    half = stove_cfg.get("width_m", 0.76) / 2.0 + margin_m
    return ((a - half, a + half),)


def ingredient_prim_path(zone, idx):
    return f"/World/ingredient_{zone}_{idx}"


def robot_frame_id(cfg, robot_name):
    """
    Image filename stem for one robot's zone frame, matching living_room's
    render_team.py frame_id() convention exactly: 1-indexed for display
    ("robot01", "robot02", ...), based on the robot's position in
    config.yaml's robots: block (A=1, B=2, C=3). This is purely a
    display-name shift, same as living_room's own — `robot_name` (the "A"/"B"/"C"
    key used everywhere else: prim paths, robot_bases, config, the
    manifest's own `robot` field) stays as authored.
    """
    names = list(cfg["robots"])
    return f"robot{names.index(robot_name) + 1:02d}"


# ─────────────────────────────────────────────────────────────────────────────
# Scene setup
# ─────────────────────────────────────────────────────────────────────────────

def init_scene(sim_app, cfg):
    """
    Build counter + floor + walls + decor (fridge/microwave) + dome light,
    place all 3 Franka arms, then place every ingredient item (target and
    decoy). Returns (stage, counter_top_z, placed_items, robot_bases).

    placed_items: list of {zone, robot, object_id, is_target, prim_path,
    world_xy} — one entry per placed ingredient (decoys included).
    robot_bases: {name: {x, y, yaw_deg, role}}.
    """
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import World
    from scene_builder import (build_counter, build_walls, build_microwave_prop,
                                build_cutting_board, build_wall_counter, build_stove,
                                build_wall_cabinets, wall_counter_point, build_plate,
                                place_object, _COPLANAR_LIFT_M)
    from robot_builder import place_franka

    ccfg = cfg["counter"]
    fcfg = cfg.get("floor")
    wcfg = cfg.get("walls")

    omni.usd.get_context().new_stage()
    sim_app.update()
    stage = omni.usd.get_context().get_stage()

    world = World(stage_units_in_meters=1.0)
    # Pure kinematic placement (robots/objects positioned via USD Xform ops,
    # never simulated) — disable gravity so nothing drifts across the many
    # sim_app.update()/orchestrator.step() calls a multi-robot, multi-frame
    # render makes. Same convention living_room's render_team.py uses.
    try:
        world.get_physics_context().set_gravity(0.0)
    except Exception as exc:
        print(f"[init_scene] WARNING: could not disable gravity: {exc}", flush=True)

    counter_top_z = build_counter(
        stage, world,
        counter_top_z=ccfg.get("height_m"),
        counter_width_m=ccfg.get("width_m", 1.48),
        counter_depth_m=ccfg.get("depth_m", 1.34),
        counter_thickness_m=ccfg.get("thickness_m"),
        counter_color=tuple(ccfg.get("color", (0.82, 0.80, 0.76))),
        cabinet_color=tuple(ccfg.get("cabinet_color", (0.35, 0.24, 0.16))),
        floor=fcfg,
    )
    sim_app.update()

    if wcfg:
        room_size_m = wcfg.get("size_m") or (fcfg or {}).get("size_m", 10.0)
        build_walls(stage, wcfg, room_size_m)
        sim_app.update()

    rep.create.light(light_type="dome", intensity=cfg["render"]["dome_intensity"])

    # Decor — no manifest/bbox tracking, same treatment living_room gives its
    # second_room toys.
    decor = cfg.get("decor", {}) or {}
    if "fridge" in decor:
        fr = decor["fridge"]
        fr_color = fr.get("color")
        place_object(stage, "fridge", prim_path="/World/decor_fridge",
                     ox=fr["x"], oy=fr["y"], table_top_z=0.0,
                     scale_mult=fr.get("scale", 1.0),
                     extra_yaw_deg=fr.get("yaw_deg", 0.0),
                     color=tuple(fr_color) if fr_color else None,
                     color_override=fr.get("color_override"))
        sim_app.update()
    # Wall cabinetry run, then the appliances that stand on it. Their
    # positions are given along the run (see config.yaml's decor block), so
    # they follow it if it's moved; `out_m` is negative toward the wall.
    wc = decor.get("wall_counter")
    wall_top_z = None
    if wc:
        wall_top_z = build_wall_counter(
            stage, x=wc["x"], y=wc["y"], yaw_deg=wc.get("yaw_deg", 0.0),
            length_m=wc.get("length_m", 4.5), depth_m=wc.get("depth_m", 0.65),
            height_m=wc.get("height_m", 0.90),
            thickness_m=wc.get("thickness_m", 0.04),
            color=tuple(wc.get("color", (0.86, 0.84, 0.80))),
            cabinet_color=tuple(wc.get("cabinet_color", (0.72, 0.68, 0.62))),
            carcass_color=(tuple(wc["carcass_color"]) if wc.get("carcass_color") else None),
            handle_color=tuple(wc.get("handle_color", (0.55, 0.56, 0.58))),
            door_count=wc.get("door_count", 6),
            toe_kick_m=wc.get("toe_kick_m", 0.10),
            sim_app=sim_app,
            # Don't draw base-cabinet doors across the oven front.
            skip_ranges=_stove_along_span(decor.get("stove")),
        )
        sim_app.update()

        # Upper row of wall cabinets. Its back is aligned flush with the
        # base run's back against the same wall, so a shallower box sits
        # against the wall rather than floating mid-depth: shift it toward
        # the wall by half the depth difference.
        uc = decor.get("wall_cabinets")
        if uc:
            u_depth = uc.get("depth_m", 0.35)
            u_len = uc.get("length_m") or wc.get("length_m", 4.5)
            back_align = -(wc.get("depth_m", 0.65) - u_depth) / 2.0
            ux, uy = wall_counter_point(wc, uc.get("along_m", 0.0), back_align)
            build_wall_cabinets(
                stage, x=ux, y=uy, yaw_deg=wc.get("yaw_deg", 0.0),
                length_m=u_len, depth_m=u_depth,
                bottom_z=uc.get("bottom_z", 1.50),
                height_m=uc.get("height_m", 0.70),
                cabinet_color=tuple(wc.get("cabinet_color", (0.72, 0.68, 0.62))),
                carcass_color=(tuple(wc["carcass_color"]) if wc.get("carcass_color") else None),
                handle_color=tuple(wc.get("handle_color", (0.55, 0.56, 0.58))),
                door_count=uc.get("door_count", 6),
                sim_app=sim_app,
            )
            sim_app.update()

    if "microwave" in decor and decor["microwave"]:
        mw = decor["microwave"]
        if wc and "along_m" in mw:
            # On the wall counter: derive world xy from the run, and face
            # into the room (the run's outward normal is yaw-90).
            mx, my = wall_counter_point(wc, mw.get("along_m", 0.0), mw.get("out_m", 0.0))
            m_yaw = wc.get("yaw_deg", 0.0) - 90.0
            m_base = wall_top_z
        else:
            mx, my = mw["x"], mw["y"]
            m_yaw = mw.get("yaw_deg", 0.0)
            m_base = 0.0
        build_microwave_prop(stage, mx, my, m_yaw,
                             width_m=mw.get("width_m", 0.45),
                             depth_m=mw.get("depth_m", 0.35),
                             height_m=mw.get("height_m", 0.28),
                             base_z=m_base)
        sim_app.update()

    if wc and decor.get("stove"):
        st = decor["stove"]
        sx, sy = wall_counter_point(wc, st.get("along_m", 0.0), st.get("out_m", 0.0))
        build_stove(stage, sx, sy, top_z=wall_top_z,
                    yaw_deg=wc.get("yaw_deg", 0.0),
                    width_m=st.get("width_m", 0.76),
                    depth_m=st.get("depth_m", 0.58),
                    cabinet_height_m=wc.get("height_m", 0.90),
                    # Oven door goes on the run's front face, which is
                    # deeper than the cooktop itself.
                    cabinet_depth_m=wc.get("depth_m", 0.65) - 2 * st.get("out_m", 0.0),
                    oven_top_gap_m=st.get("oven_top_gap_m", 0.06),
                    oven_height_ratio=st.get("oven_height_ratio", 0.55))
        sim_app.update()

    # Wooden board on the counter's shared centre — the assembly surface.
    board_cfg = cfg.get("center_board")
    if board_cfg:
        build_cutting_board(
            stage,
            x=board_cfg.get("x", 0.0), y=board_cfg.get("y", 0.0),
            top_z=counter_top_z,
            width_m=board_cfg.get("width_m", 0.50),
            depth_m=board_cfg.get("depth_m", 0.36),
            thickness_m=board_cfg.get("thickness_m", 0.02),
            yaw_deg=board_cfg.get("yaw_deg", 0.0),
        )
        sim_app.update()

    # Pass 1: place ALL 3 robots before placing/rendering anything that
    # assumes the full team is present (same ordering discipline living_room's
    # render_team.py adopted after its 2026-08-27 bug: placing and
    # rendering interleaved meant later robots weren't visible to earlier
    # ones' own frames — not relevant to our own-zone-only camera framing,
    # but kept as the safer default).
    from reach_check import resolve_base_z
    robots_cfg = cfg["robots"]
    robot_scale = cfg["robot_asset"].get("scale", 1.0)
    robot_base_z = resolve_base_z(cfg, counter_top_z)
    robot_bases = {}
    for name, r in robots_cfg.items():
        prim_path = f"/World/robot_{name}"
        place_franka(sim_app, stage, cfg["robot_asset"], prim_path,
                     x=r["x"], y=r["y"], yaw_deg=r["yaw_deg"],
                     base_z=robot_base_z, scale=robot_scale)
        robot_bases[name] = {"x": r["x"], "y": r["y"], "yaw_deg": r["yaw_deg"],
                              "role": r["role"], "base_z": robot_base_z}
        print(f"  robot {name} ({r['role']}): x={r['x']} y={r['y']} yaw={r['yaw_deg']} "
              f"base_z={robot_base_z} scale={robot_scale}", flush=True)

    # Verify the robots are actually WHERE and WHAT we asked for, right after
    # placing them. place_franka already raises if the reference never
    # composes at all, but a robot can still end up present-yet-unrenderable
    # (mis-grounded to a wild Z off a partially-composed bbox, or scaled to
    # nothing) — which looks identical to "no robots" in every image while
    # the run reports success. This turns that into a loud, specific failure
    # with the actual numbers instead of a silent empty kitchen.
    _verify_robots_placed(stage, robot_bases)

    # Pass 2: ingredients (target + decoy in every zone). Placed against each
    # ZONE's own anchor (config.yaml's zones.placements), NOT against the
    # robot — the two are independent, so robots can be repositioned above
    # without dragging any ingredient with them.
    from reach_check import zone_anchors
    resolved = resolve_targets(cfg)
    anchors = zone_anchors(cfg)
    role_to_robot = {r["role"]: name for name, r in robot_bases.items()}
    placed_items = []
    # Global ingredient size multiplier, with an optional per-item override
    # multiplying on top of it (config.yaml's zones.ingredient_scale and
    # each item's own `scale`).
    ingredient_scale = (cfg.get("zones", {}) or {}).get("ingredient_scale", 1.0)
    plates_cfg = (cfg.get("zones", {}) or {}).get("plates")
    for zone, items in resolved.items():
        robot_name = role_to_robot.get(zone)
        anchor = anchors[zone]

        # A round plate per zone, centred on that zone's own ingredient
        # centroid so it stays under the items if their offsets change. The
        # items then rest on the plate's upper surface instead of the bare
        # counter — otherwise they'd sit inside it.
        item_top_z = counter_top_z
        if plates_cfg:
            zp = plates_cfg.get(zone) or {}
            mean_lat = sum(i["lateral_m"] for i in items) / len(items)
            mean_fwd = sum(i["forward_m"] for i in items) / len(items)
            pdx, pdy = local_to_world_offset(anchor["yaw_deg"], mean_lat, mean_fwd)
            item_top_z = build_plate(
                stage, f"/World/plate_{zone}",
                anchor["x"] + pdx, anchor["y"] + pdy, top_z=counter_top_z,
                radius_m=zp.get("radius_m", plates_cfg.get("radius_m", 0.20)),
                thickness_m=zp.get("thickness_m", plates_cfg.get("thickness_m", 0.012)),
                color=tuple(zp.get("color", plates_cfg.get("color", (0.88, 0.88, 0.92)))),
            )
            # Same anti-z-fighting lift again for the items themselves: their
            # undersides would otherwise be exactly coplanar with the plate's
            # top face.
            item_top_z += _COPLANAR_LIFT_M
            sim_app.update()

        for idx, item in enumerate(items):
            dx, dy = local_to_world_offset(anchor["yaw_deg"], item["lateral_m"], item["forward_m"])
            wx, wy = anchor["x"] + dx, anchor["y"] + dy
            prim_path = ingredient_prim_path(zone, idx)
            item_scale = ingredient_scale * item.get("scale", 1.0)
            place_object(stage, item["id"], prim_path=prim_path, ox=wx, oy=wy,
                         table_top_z=item_top_z,
                         scale_mult=item_scale,
                         extra_yaw_deg=item.get("yaw_deg", 0.0))

            # Optional spoilage overlay — only when this item's config entry
            # carries a `spoiled:` block. Absent (the default) = fresh item,
            # nothing authored at all. See config.yaml's ingredients: comment.
            spoiled_cfg = item.get("spoiled")
            if spoiled_cfg:
                from scene_builder import build_spoilage_spots, OBJECT_REGISTRY
                if not isinstance(spoiled_cfg, dict):
                    spoiled_cfg = {}
                reg_scale = OBJECT_REGISTRY[item["id"]].get("scale", (1.0, 1.0, 1.0))[0]
                build_spoilage_spots(
                    stage, prim_path,
                    total_scale=reg_scale * item_scale,
                    spots=spoiled_cfg.get("spots", 14),
                    radius_m=spoiled_cfg.get("radius_m", 0.005),
                    color=tuple(spoiled_cfg.get("color", (0.06, 0.05, 0.04))),
                    seed=spoiled_cfg.get("seed", 0),
                    sink=spoiled_cfg.get("sink", 0.4),
                    upper_bias=spoiled_cfg.get("upper_bias", 0.7),
                    radius_jitter=spoiled_cfg.get("radius_jitter", 0.35),
                    label=item["id"],
                )
                sim_app.update()

            placed_items.append({
                "zone": zone, "robot": robot_name, "object_id": item["id"],
                "is_target": item["is_target"], "prim_path": prim_path,
                "world_xy": (wx, wy), "scale": item_scale,
                # Recorded per frame so a spoiled run is distinguishable from
                # a fresh one in the manifest without re-reading config.yaml.
                "spoiled": bool(spoiled_cfg),
                # The surface this item actually rests on (the plate's top
                # if its zone has one, else the bare counter) — the camera
                # aim and manifest heights key off this, not counter_top_z.
                "surface_z": item_top_z,
            })
            sim_app.update()

    for _ in range(10):
        sim_app.update()

    return stage, counter_top_z, placed_items, robot_bases


def _verify_robots_placed(stage, robot_bases, xy_tol_m=0.35,
                           min_size_m=0.20, max_size_m=6.0, phase="after placement"):
    """
    Assert each robot prim actually ended up as visible geometry at roughly
    the position it was asked for. Checks, per robot:
      - the world bounding box is non-empty (geometry composed at all),
      - its XY centre is within xy_tol_m of the configured (x, y),
      - its largest dimension is physically plausible for an arm.

    Raises RuntimeError listing every robot that fails, with the measured
    numbers, rather than letting the run finish and produce an empty-looking
    kitchen.
    """
    from pxr import UsdGeom, Usd
    import math

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    problems = []
    for name, base in robot_bases.items():
        prim_path = f"/World/robot_{name}"
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            problems.append(f"  {name}: prim {prim_path} does not exist")
            continue
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            problems.append(f"  {name}: {prim_path} has an EMPTY world bbox "
                             f"(reference composed to no geometry)")
            continue
        mn, mx = rng.GetMin(), rng.GetMax()
        size = [mx[i] - mn[i] for i in range(3)]
        cx, cy = (mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0
        drift = math.hypot(cx - base["x"], cy - base["y"])
        vis = UsdGeom.Imageable(prim).ComputeVisibility()
        print(f"[verify/{phase}] robot {name}: bbox z [{mn[2]:.3f}, {mx[2]:.3f}]  "
              f"size {[round(s, 3) for s in size]}  xy centre ({cx:+.3f}, {cy:+.3f}) "
              f"vs configured ({base['x']:+.3f}, {base['y']:+.3f})  "
              f"visibility={vis}", flush=True)
        if drift > xy_tol_m:
            problems.append(f"  {name}: ended up {drift:.2f}m from its configured "
                             f"(x, y) — bbox centre ({cx:+.3f}, {cy:+.3f})")
        # Z is the axis that has actually broken here before (grounding maths
        # that cancelled base_z, and an empty-bbox sentinel translating the
        # robot to z=-3.4e38), so check it explicitly rather than relying on
        # the size check to notice.
        z_drift = abs(mn[2] - base.get("base_z", 0.0))
        if z_drift > xy_tol_m:
            problems.append(f"  {name}: grounded at z={mn[2]:.3f} but base_z was "
                             f"{base.get('base_z', 0.0):.3f} (off by {z_drift:.2f}m)")
        if size[2] < min_size_m or max(size) > max_size_m:
            problems.append(f"  {name}: bbox size {[round(s, 3) for s in size]} is "
                             f"implausible for an arm (expected a height of at "
                             f"least {min_size_m}m and nothing over {max_size_m}m)")
        if vis == UsdGeom.Tokens.invisible:
            problems.append(f"  {name}: prim is marked INVISIBLE")

    if problems:
        raise RuntimeError(
            f"robot placement verification FAILED ({phase}) — the scene would "
            f"render without visible arms:\n" + "\n".join(problems))
    print(f"[verify/{phase}] all {len(robot_bases)} robots present and renderable",
          flush=True)


def _warn_if_robot_out_of_frame(stage, robot_name, cam_pos, target, zcfg):
    """
    Warn when a robot cannot possibly appear in its own zone frame.

    This exists because the same bug has now been reported three times, and
    it is invisible in code review AND invisible to _verify_robots_placed:
    the robots are placed perfectly, they are simply not inside the zone
    camera's view cone. The dominant cause is `zone_camera.back_offset_m`
    being 0 (or near it) — at 0 the camera sits on the robot's own base
    column and looks forward AWAY from the robot toward the zone, so the
    whole robot falls beside/behind the camera; this makes the render say so out loud instead of silently
    producing robot-less frames.

    Projects the robot's actual world bounding box (not an assumed height)
    onto the camera axis and tests its 8 corners against the horizontal
    half-angle implied by the configured focal length and aperture. Purely
    advisory — it never raises, matching reach_check's behaviour, so a
    deliberately robot-free framing is still allowed.
    """
    from pxr import UsdGeom, Usd
    import math

    prim = stage.GetPrimAtPath(f"/World/robot_{robot_name}")
    if not prim.IsValid():
        return
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return                      # _verify_robots_placed already covers this
    mn, mx = rng.GetMin(), rng.GetMax()

    view = [target[i] - cam_pos[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in view)) or 1.0
    view = [v / n for v in view]
    half_angle = math.atan(zcfg["aperture_mm"] / (2.0 * zcfg["focal_length_mm"]))

    # Sample up the robot's own vertical CENTRE AXIS rather than its bounding
    # box corners. The corners are mostly empty space around a slim arm — a
    # corner can clip the view cone while no actual robot geometry does, which
    # made an earlier version of this check stay silent on exactly the
    # back_offset_m=0 case it exists to catch.
    axis_x = (mn[0] + mx[0]) / 2.0
    axis_y = (mn[1] + mx[1]) / 2.0
    n_samples = 9
    inside = 0
    for i in range(n_samples):
        cz = mn[2] + (mx[2] - mn[2]) * i / (n_samples - 1)
        d = [axis_x - cam_pos[0], axis_y - cam_pos[1], cz - cam_pos[2]]
        along = sum(d[j] * view[j] for j in range(3))
        if along <= 1e-3:
            continue                # at or behind the camera
        perp = math.sqrt(max(sum(x * x for x in d) - along * along, 0.0))
        if perp <= along * math.tan(half_angle):
            inside += 1
    if inside:
        return                      # some of the robot's body is in shot

    print(
        f"\n{'!' * 65}\n"
        f"WARNING: robot {robot_name} will NOT be visible in its own zone frame.\n"
        f"  No point along its body axis falls inside the zone camera's view\n"
        f"  cone (all are outside it, or behind the camera). The robot IS\n"
        f"  placed correctly — this is a framing problem, not a placement one,\n"
        f"  so the [verify/...] reports above still pass.\n"
        f"  Most likely cause: config.yaml zone_camera.back_offset_m = "
        f"{zcfg.get('back_offset_m')}\n"
        f"  At 0 the camera sits on the robot's own base column facing away\n"
        f"  from it, so the robot is beside/behind it. Raise it (0.45 is\n"
        f"  the value config.yaml uses) so the camera stands\n"
        f"  behind the robot and frames it together with the zone.\n"
        f"{'!' * 65}", flush=True)


def setup_camera(stage, cam_prim_path, focal_length_mm, aperture_mm, width, height,
                  with_bbox_seg=True):
    """Create a USD Camera + render product + annotators. Factored out since
    the zone camera and the overview camera need near-identical setup.

    Explicitly sets a 1cm near-clip plane: UsdGeom.Camera's own schema
    fallback for clippingRange is (1, 1000000) stage units -- a 1m near
    plane. living_room's cameras are always 1.7m+ from their subject so this
    never bit them, but kitchen's zone_camera sits ~0.55m from its own zone
    by design (see config.yaml), which is INSIDE that default near plane —
    without this, the entire zone gets clipped away and every item renders
    as if it weren't there at all (confirmed by inspecting an actual render:
    every item came back bbox=None/invisible, and the image was black
    except for the sliver of floor/counter that happened to still be
    farther than 1m from the camera).
    """
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf

    cam_usd = UsdGeom.Camera.Define(stage, cam_prim_path)
    cam_usd.CreateFocalLengthAttr().Set(focal_length_mm)
    cam_usd.CreateHorizontalApertureAttr().Set(aperture_mm)
    cam_usd.CreateVerticalApertureAttr().Set(aperture_mm)
    cam_usd.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
    cam_prim = cam_usd.GetPrim()

    rp = rep.create.render_product(cam_prim_path, (width, height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])
    if not with_bbox_seg:
        return cam_prim, rgb, None, None

    bbox2d = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight")
    seg = rep.AnnotatorRegistry.get_annotator("instance_segmentation", init_params={"colorize": False})
    bbox2d.attach([rp])
    seg.attach([rp])
    return cam_prim, rgb, bbox2d, seg


# ─────────────────────────────────────────────────────────────────────────────
# Per-zone render
# ─────────────────────────────────────────────────────────────────────────────

def render_zone_frame(sim_app, cfg, stage, cam_prim, rgb_anno, bbox2d_anno, seg_anno,
                       zone, robot_name, robot_pose, zone_items, counter_top_z, scene_id,
                       out_dir, n_steps=None):
    from render_dataset import (
        set_camera_transform, read_extrinsics, compute_intrinsics,
        parse_bbox2d, parse_segmentation, camera_xyz_from_spherical, _capture_when_ready,
    )
    from scene_builder import OBJECT_REGISTRY
    from PIL import Image

    import math
    from reach_check import zone_anchors

    rcfg = cfg["render"]
    zcfg = cfg["zone_camera"]
    anchor = zone_anchors(cfg)[zone]

    pts = []
    for it in zone_items:
        spec = OBJECT_REGISTRY[it["object_id"]]
        # center_z scales with the item, same as place_object scales its
        # z_offset — otherwise the aim point drifts off a scaled item.
        z = it.get("surface_z", counter_top_z) + spec.get("center_z", 0.0) * it.get("scale", 1.0)
        pts.append((it["world_xy"][0], it["world_xy"][1], z))
    target = tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))

    # Camera position is RIGIDLY COUPLED to its robot: it rides on a short
    # mast on that robot's own base and moves with it, so there is no
    # independent world position to configure. What IS configurable is how
    # it's mounted (height above the base, how far back / to the side) and
    # the lens. Aim is always the zone's ingredient centroid, so the shot
    # stays framed on the items wherever the robot ends up.
    rb = robot_pose
    yaw = math.radians(rb["yaw_deg"])
    fwd = (math.cos(yaw), math.sin(yaw))          # robot's own facing
    right = (math.sin(yaw), -math.cos(yaw))       # robot's own right
    back = zcfg.get("back_offset_m", 0.35)
    lat = zcfg.get("lateral_offset_m", 0.0)
    cam_pos = (
        rb["x"] - back * fwd[0] + lat * right[0],
        rb["y"] - back * fwd[1] + lat * right[1],
        rb.get("base_z", 0.0) + zcfg.get("mount_height_m", 0.75),
    )
    set_camera_transform(cam_prim, cam_pos, target)
    _warn_if_robot_out_of_frame(stage, robot_name, cam_pos, target, zcfg)
    for _ in range(2):
        sim_app.update()

    if n_steps is None:
        n_steps = rcfg["warmup_steps"]
    rgb_data, bbox_data, seg_data = _capture_when_ready(
        sim_app, rgb_anno, bbox2d_anno, seg_anno, n_steps,
        rt_subframes=rcfg["rt_subframes"], target_prim_path=zone_items[0]["prim_path"])

    if not (hasattr(rgb_data, "shape") and rgb_data.size > 0):
        raise RuntimeError(f"RGB annotator returned no data for zone={zone} robot={robot_name}")

    fid = robot_frame_id(cfg, robot_name)
    img_rel = os.path.join(scene_id, f"{fid}.png")
    img_full = os.path.join(out_dir, img_rel)
    os.makedirs(os.path.dirname(img_full), exist_ok=True)
    Image.fromarray(rgb_data[:, :, :3]).save(img_full)

    c2w, w2c = read_extrinsics(stage, _ZONE_CAM_PRIM_PATH)
    K = compute_intrinsics(zcfg["focal_length_mm"], zcfg["aperture_mm"], rcfg["width"], rcfg["height"])

    items_meta = []
    for it in zone_items:
        bbox_result = parse_bbox2d(bbox_data, it["object_id"])
        seg_pixels = parse_segmentation(seg_data, it["object_id"],
                                        prim_path=it.get("prim_path"))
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
        spec = OBJECT_REGISTRY[it["object_id"]]
        items_meta.append({
            "object_id": it["object_id"],
            "is_target": it["is_target"],
            # True when this item was given config.yaml's optional `spoiled:`
            # dark-spot overlay. Always present so a consumer can tell a
            # deliberately-fresh item from one that predates the option.
            "spoiled": it.get("spoiled", False),
            "scale": it.get("scale", 1.0),
            "position_xyz": [it["world_xy"][0], it["world_xy"][1],
                              it.get("surface_z", counter_top_z)
                              + spec.get("z_offset", 0.0) * it.get("scale", 1.0)],
            "bbox_2d": bbox_2d,
            "pixels_on_object": {"bbox_area_px": bbox_area, "segmentation_pixel_count": seg_pixels},
            "visible": visible,
            "occlusion_fraction": occ,
        })

    meta = {
        "frame_id": fid,
        "image_path": img_rel,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "scene_id": scene_id,
        "robot": robot_name,
        "zone": zone,
        # Zone anchor and robot pose are independent inputs (config.yaml's
        # zones.placements vs robots:), so both are logged per frame rather
        # than one being derivable from the other.
        "zone_anchor": {"x": anchor["x"], "y": anchor["y"], "yaw_deg": anchor["yaw_deg"]},
        "robot_pose": {
            "x": cfg["robots"][robot_name]["x"],
            "y": cfg["robots"][robot_name]["y"],
            "yaw_deg": cfg["robots"][robot_name]["yaw_deg"],
        } if robot_name in cfg["robots"] else None,
        "robot_asset": cfg["robot_asset"]["id"],
        "camera_position_world": list(cam_pos),
        "camera_mount": {
            "coupled_to_robot": robot_name,
            "mount_height_m": zcfg.get("mount_height_m", 0.75),
            "back_offset_m": zcfg.get("back_offset_m", 0.35),
            "lateral_offset_m": zcfg.get("lateral_offset_m", 0.0),
        },
        "camera_target_world": list(target),
        "camera_intrinsics": K,
        "camera_extrinsics": {
            "convention": (
                "W2C (world->camera), column-vector p_cam = W2C @ p_world, "
                "Isaac Sim / USD / OpenGL axes: +X=right +Y=up -Z=forward"
            ),
            "C2W_4x4": c2w.tolist(),
            "W2C_4x4": w2c.tolist(),
        },
        "items": items_meta,
        "lighting": {"type": "dome", "intensity": rcfg["dome_intensity"]},
        "render_settings": {
            "resolution": [rcfg["width"], rcfg["height"]],
            "rt_subframes": rcfg["rt_subframes"],
            "isaac_sim_version": ISAAC_VERSION,
        },
    }
    return meta, img_full


def render_overview_frame(sim_app, cfg, cam_prim, rgb_anno, scene_id, out_dir):
    import omni.replicator.core as rep
    from render_dataset import camera_xyz_from_spherical, set_camera_transform
    from PIL import Image

    rcfg = cfg["render"]
    ocfg = cfg["overview_camera"]
    target = (0.0, 0.0, cfg["counter"].get("height_m", 0.90))

    cam_pos = camera_xyz_from_spherical(ocfg["azimuth_deg"], ocfg["elevation_deg"], ocfg["distance_m"], target)
    set_camera_transform(cam_prim, cam_pos, target)
    for _ in range(2):
        sim_app.update()

    for _ in range(rcfg["warmup_steps"]):
        rep.orchestrator.step(rt_subframes=rcfg["rt_subframes"])
        sim_app.update()

    rgb_data = rgb_anno.get_data()
    if not (hasattr(rgb_data, "shape") and rgb_data.size > 0):
        raise RuntimeError(f"Overview RGB annotator returned no data for {scene_id}")

    img_rel = os.path.join(scene_id, "overview.png")
    img_full = os.path.join(out_dir, img_rel)
    os.makedirs(os.path.dirname(img_full), exist_ok=True)
    Image.fromarray(rgb_data[:, :, :3]).save(img_full)
    return img_full


def roundtrip_check(meta):
    import numpy as np
    from render_dataset import project_world_point

    w2c = np.array(meta["camera_extrinsics"]["W2C_4x4"])
    K = meta["camera_intrinsics"]
    all_pass = True
    for im in meta["items"]:
        centroid = im["position_xyz"]
        u, v, valid = project_world_point(w2c, K, centroid)
        bbox = im["bbox_2d"]
        if not valid:
            print(f"    [roundtrip] {im['object_id']}: (X) centroid behind camera")
            all_pass = False
            continue
        if bbox is None:
            print(f"    [roundtrip] {im['object_id']}: (X) no bbox (object not detected)")
            all_pass = False
            continue
        x0, y0, bw, bh = bbox
        inside = (x0 <= u <= x0 + bw) and (y0 <= v <= y0 + bh)
        status = "PASS" if inside else "FAIL"
        print(f"    [roundtrip] {im['object_id']}: {status}  centroid -> pixel ({u:.1f}, {v:.1f})  "
              f"bbox [{x0}, {y0}, {x0 + bw}, {y0 + bh}]")
        all_pass = all_pass and inside
    return all_pass


def _flatten_meta(meta):
    K = meta["camera_intrinsics"]
    return {
        "frame_id": meta["frame_id"],
        "image_path": meta["image_path"],
        "timestamp": meta["timestamp"],
        "scene_id": meta["scene_id"],
        "robot": meta["robot"],
        "zone": meta["zone"],
        "n_items": len(meta["items"]),
        "items_json": json.dumps(meta["items"]),
        "camera_x": meta["camera_position_world"][0],
        "camera_y": meta["camera_position_world"][1],
        "camera_z": meta["camera_position_world"][2],
        "fx": K["fx"], "fy": K["fy"], "cx": K["cx"], "cy": K["cy"],
        "W2C_4x4_json": json.dumps(meta["camera_extrinsics"]["W2C_4x4"]),
        "C2W_4x4_json": json.dumps(meta["camera_extrinsics"]["C2W_4x4"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Steps
# ─────────────────────────────────────────────────────────────────────────────

def run_step0(sim_app, cfg, robot_name):
    """Smoke test: full scene, but only render the requested robot's own
    zone. Full metadata + round-trip check printed. Does not touch the
    run's real manifest."""
    robots = cfg["robots"]
    if robot_name not in robots:
        raise KeyError(f"robot '{robot_name}' not in config.yaml. Available: {list(robots)}")
    role = robots[robot_name]["role"]
    scene_id = scene_id_for(cfg)

    print(f"\n{'=' * 65}\nSTEP 0 — smoke test: scene={scene_id} robot={robot_name} "
          f"({role})\n{'=' * 65}")

    stage, counter_top_z, placed_items, robot_bases = init_scene(sim_app, cfg)
    # Filter by ZONE, not by robot: zones and robots are independent now
    # (config.yaml's zones.placements vs robots:), so a zone's contents are
    # defined by the zone itself. `role` is just which zone this robot owns.
    zone_items = [it for it in placed_items if it["zone"] == role]

    zcfg = cfg["zone_camera"]
    rcfg = cfg["render"]
    cam_prim, rgb, bbox2d, seg = setup_camera(
        stage, _ZONE_CAM_PRIM_PATH, zcfg["focal_length_mm"], zcfg["aperture_mm"],
        rcfg["width"], rcfg["height"])

    out_dir = os.path.join(DATASET_DIR, scene_id + "_step0")
    meta, img_path = render_zone_frame(
        sim_app, cfg, stage, cam_prim, rgb, bbox2d, seg,
        role, robot_name, robot_bases[robot_name], zone_items, counter_top_z,
        scene_id, out_dir)

    print(f"  image -> {img_path}")
    for im in meta["items"]:
        print(f"  {im['object_id']} (target={im['is_target']}): "
              f"visible={im['visible']} bbox_area={im['pixels_on_object']['bbox_area_px']}px")
    roundtrip_check(meta)
    print(json.dumps(meta, indent=2))
    print(f"\n{'=' * 65}")
    print("STOP — check the image: the robot's arm should be visible in its "
          "default rest pose, mounted at the counter edge, with its own "
          "zone's items in frame. If items look mis-scaled/floating/sunk, "
          "the registry z_offset/scale for that object_id is what to adjust.")


def run_step2(sim_app, cfg):
    """Full run: all 3 zones + overview."""
    scene_id = scene_id_for(cfg)
    obj_dir = os.path.join(DATASET_DIR, scene_id, "metadata")
    os.makedirs(obj_dir, exist_ok=True)
    manifest_jsonl = os.path.join(obj_dir, "manifest.jsonl")
    manifest_csv = os.path.join(obj_dir, "manifest.csv")

    print(f"\n{'=' * 65}\nSTEP 2 — scene={scene_id}\n{'=' * 65}")

    stage, counter_top_z, placed_items, robot_bases = init_scene(sim_app, cfg)

    zcfg = cfg["zone_camera"]
    ocfg = cfg["overview_camera"]
    rcfg = cfg["render"]
    zone_cam, zone_rgb, zone_bbox2d, zone_seg = setup_camera(
        stage, _ZONE_CAM_PRIM_PATH, zcfg["focal_length_mm"], zcfg["aperture_mm"],
        rcfg["width"], rcfg["height"])
    ov_cam, ov_rgb, _, _ = setup_camera(
        stage, _OVERVIEW_CAM_PRIM_PATH, ocfg["focal_length_mm"], ocfg["aperture_mm"],
        rcfg["width"], rcfg["height"], with_bbox_seg=False)

    # Re-verify right before rendering. The check in init_scene runs the
    # instant the arms are placed, so anything that moves them AFTERWARDS —
    # a physics step across the many update()/orchestrator.step() ticks
    # between placement and capture — would sail straight past it and show
    # up only as an empty-looking kitchen. Comparing the two reports pins
    # down which of the two it is.
    _verify_robots_placed(stage, robot_bases, phase="before render")

    records = []
    for idx, (robot_name, base) in enumerate(robot_bases.items()):
        role = base["role"]
        zone_items = [it for it in placed_items if it["zone"] == role]
        # First zone frame gets the full warmup (RTX accumulation starting
        # cold); later frames reuse per_pose_steps — same optimization
        # living_room/render_team.py applies across its own per-robot frames.
        n_steps = rcfg["warmup_steps"] if idx == 0 else rcfg["per_pose_steps"]
        meta, img_path = render_zone_frame(
            sim_app, cfg, stage, zone_cam, zone_rgb, zone_bbox2d, zone_seg,
            role, robot_name, base, zone_items, counter_top_z, scene_id, DATASET_DIR,
            n_steps=n_steps)
        records.append(meta)
        n_visible = sum(1 for im in meta["items"] if im["visible"])
        print(f"  {robot_name} ({role}): image -> {img_path}  "
              f"{n_visible}/{len(meta['items'])} items visible")

    ov_img = render_overview_frame(sim_app, cfg, ov_cam, ov_rgb, scene_id, DATASET_DIR)
    print(f"  overview image -> {ov_img}")

    with open(manifest_jsonl, "w") as jf:
        for m in records:
            jf.write(json.dumps(m) + "\n")
    flats = [_flatten_meta(m) for m in records]
    with open(manifest_csv, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(flats[0].keys()))
        w.writeheader()
        w.writerows(flats)

    _write_readme(cfg, scene_id, records, robot_bases, ov_img, counter_top_z)
    print(f"\n{'=' * 65}\nSTEP 2 DONE — {len(records)} zone frames + 1 overview -> "
          f"{os.path.join(DATASET_DIR, scene_id)}/")
    if cfg.get("_scene_name"):
        # the released folders are named after the scene file; the manifests keep the item-id scene_id
        final = os.path.join(DATASET_DIR, cfg["_scene_name"])
        if os.path.exists(final):
            raise FileExistsError(f"{final} exists; remove it or pick another --out")
        os.rename(os.path.join(DATASET_DIR, scene_id), final)
        print(f"Moved to {final}/")


def _write_readme(cfg, scene_id, records, robot_bases, overview_img_path, counter_top_z):
    from render_dataset import compute_intrinsics

    zcfg = cfg["zone_camera"]
    rcfg = cfg["render"]
    K = compute_intrinsics(zcfg["focal_length_mm"], zcfg["aperture_mm"], rcfg["width"], rcfg["height"])

    robot_rows = "\n".join(
        f"| {name} | {robot_frame_id(cfg, name)}.png | {b['role']} | {b['x']} | {b['y']} | {b['yaw_deg']} |"
        for name, b in robot_bases.items()
    )
    item_rows = []
    for m in records:
        for im in m["items"]:
            item_rows.append(
                f"| {m['robot']} | {m['zone']} | {im['object_id']} | "
                f"{'YES' if im['is_target'] else 'no'} | {im['visible']} |"
            )
    item_rows = "\n".join(item_rows)

    metadata_dir = os.path.join(DATASET_DIR, scene_id, "metadata")
    overview_rel = os.path.relpath(overview_img_path, metadata_dir)

    content = f"""\
# kitchen — Kitchen Sandwich-Assembly Scene ({scene_id})

Generated by `kitchen/render_kitchen.py` on {datetime.date.today().isoformat()}.
Isaac Sim {ISAAC_VERSION}, headless RTX path-tracing.

Robot asset: **{cfg['robot_asset']['id']}** ({cfg['robot_asset']['usd_path']}).
Static default USD rest pose — no IK/articulation (same "kinematic
placement only" convention living_room uses for its own robots). Mounted at the
COUNTER edge (base z = counter top = {counter_top_z} m), not the floor —
see robot_builder.place_franka's docstring for why that matters for the
reach-envelope model.

## Robots

| robot | image | role (zone) | x (m) | y (m) | yaw (deg) |
|-------|-------|-------------|-------|-------|-----------|
{robot_rows}

U-shaped layout: robots on the counter's two short ends face each other
across it; the third sits on the back long side; the front is left open
(that's the overview camera's side). See `kitchen/reach_check.py` for the
proof that no robot's 0.85m reach envelope can physically cross into a
neighbor's private zone while every robot still reaches the shared center.

## Ingredients

| robot | zone | item | target? | visible |
|-------|------|------|---------|---------|
{item_rows}

The target and its decoy are always placed together in every zone — see
config.yaml's `targets:` block for which item id is correct per zone.
Decoys are visually distinct items, never look-alikes.

## Two kinds of image in this run

- **Per-zone** (`robot01.png`, `robot02.png`, ... — 1-indexed for display,
  same naming convention as living_room's own per-robot frames; which robot/zone
  each one is is in the table above and in the manifest's `robot`/`zone`
  fields) — a fixed camera (NOT wrist-mounted; Franka has no onboard camera
  link and sits in a static pose with no IK) positioned over that robot's
  own shoulder, aimed at its own private zone.
- **Overview** (`{overview_rel}`) — one extra shot from the open side,
  showing the whole U-shaped counter, all 3 robots, and the
  fridge/microwave decor together.

## Extrinsics Convention

`W2C_4x4` is World-to-Camera, column-vector convention:

    p_camera = W2C @ p_world

Camera axes (USD/OpenGL): +X=right, +Y=up, -Z=forward.
Zone-camera intrinsics: focal_length={zcfg['focal_length_mm']} mm,
aperture={zcfg['aperture_mm']} mm, resolution={rcfg['width']}x{rcfg['height']} px,
fx=fy={K['fx']:.2f} px.

## Known limitations

- The bread zone holds a SINGLE item (`bread`) with no decoy, unlike the
  other two zones — so robot A's frame poses no target-vs-decoy
  discrimination. Deliberate as of 2026-09-16; see config.yaml's
  `ingredients:` note.
- Every ingredient is now a real mesh. The bread was a textured primitive
  until 2026-09-16 (and VLMs read that primitive as cheese); it is now a
  real photogrammetry scan of a baguette ('Baguette scan M1' by yaro.pro,
  CC BY 4.0 via Objaverse), placed at 0.40 scale = a ~24cm sandwich section.
- The fridge's cm-vs-meters scale assumption (config.yaml's
  `decor.fridge.scale`) is unverified — confirm visually against this run's
  overview image.
- Reach is modeled as a flat 2D disk per robot, ignoring joint limits,
  orientation-dependent reach, and singularities — see `reach_check.py`'s
  module docstring.

## File Layout

    kitchen/dataset/{scene_id}/
      robot01.png, robot02.png, robot03.png   # one per robot, 1-indexed for display
      overview.png
      metadata/
        manifest.jsonl        # one record per zone frame
        manifest.csv
        README.md             # this file

`{scene_id}` is the '+'-joined ids of every placed ingredient (target then
decoy, per zone, in config.yaml's `ingredients:` order) — same
join-what's-in-the-scene directory-naming convention as living_room's
scene_id_for(). Swapping a zone's decoy therefore produces a distinct
output directory.
"""
    readme = os.path.join(DATASET_DIR, scene_id, "metadata", "README.md")
    with open(readme, "w") as f:
        f.write(content)
    print(f"Wrote: {readme}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Kitchen scene renderer (three Franka arms around a counter)")
    parser.add_argument("--step", type=int, choices=[0, 2], required=True,
                         help="0=smoke test (1 robot's zone)  2=full run (all 3 zones + overview)")
    parser.add_argument("--scene", default=None,
                         help="Scene file in scenes/ (normal_1, normal_2, spoilage_1, spoilage_2); "
                              "the output folder takes its name")
    parser.add_argument("--out", default=None,
                         help="Output root (default: generation/kitchen/dataset)")
    parser.add_argument("--robot", default="A",
                         help="Step 0 only: which robot's zone to render (A/B/C)")
    # CLI overrides for the overview camera -- config.yaml's overview_camera:
    # block is still the source of truth/default; pass any of these to try
    # a different angle for one run without editing the file. All three
    # must be given together with --overview-* (each defaults to None,
    # meaning "use config.yaml's value").
    parser.add_argument("--overview-azimuth", type=float, default=None,
                         help="Override overview_camera.azimuth_deg (degrees, 0=+X, CCW)")
    parser.add_argument("--overview-elevation", type=float, default=None,
                         help="Override overview_camera.elevation_deg (0=horizontal, 90=top-down)")
    parser.add_argument("--overview-distance", type=float, default=None,
                         help="Override overview_camera.distance_m")
    # The per-robot zone camera's position is coupled to its robot and can't
    # be placed independently; these tune HOW it's mounted on that robot.
    parser.add_argument("--zone-mount-height", type=float, default=None,
                         help="Override zone_camera.mount_height_m (above the robot's base)")
    parser.add_argument("--zone-back-offset", type=float, default=None,
                         help="Override zone_camera.back_offset_m (behind the robot)")
    parser.add_argument("--zone-lateral-offset", type=float, default=None,
                         help="Override zone_camera.lateral_offset_m (along the robot's right)")
    # Robot size / mounting.
    parser.add_argument("--robot-scale", type=float, default=None,
                         help="Override robot_asset.scale (uniform size multiplier; "
                              "reach scales with it)")
    parser.add_argument("--robot-mount", default=None,
                         help="Override robot_asset.mount: 'floor', 'counter', or a number")
    parser.add_argument("--ingredient-scale", type=float, default=None,
                         help="Override zones.ingredient_scale (size multiplier on every "
                              "ingredient; per-item `scale` still multiplies on top)")
    args = parser.parse_args()

    global DATASET_DIR
    if args.out:
        DATASET_DIR = os.path.abspath(args.out)
    cfg = load_config(args.scene)
    if args.overview_azimuth is not None:
        cfg["overview_camera"]["azimuth_deg"] = args.overview_azimuth
    if args.overview_elevation is not None:
        cfg["overview_camera"]["elevation_deg"] = args.overview_elevation
    if args.overview_distance is not None:
        cfg["overview_camera"]["distance_m"] = args.overview_distance
    if args.zone_mount_height is not None:
        cfg["zone_camera"]["mount_height_m"] = args.zone_mount_height
    if args.zone_back_offset is not None:
        cfg["zone_camera"]["back_offset_m"] = args.zone_back_offset
    if args.zone_lateral_offset is not None:
        cfg["zone_camera"]["lateral_offset_m"] = args.zone_lateral_offset
    if args.robot_scale is not None:
        cfg["robot_asset"]["scale"] = args.robot_scale
    if args.ingredient_scale is not None:
        cfg["zones"]["ingredient_scale"] = args.ingredient_scale
    if args.robot_mount is not None:
        m = args.robot_mount
        try:
            m = float(m)
        except ValueError:
            pass
        cfg["robot_asset"]["mount"] = m

    run_reach_check(cfg)

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True})

    import omni.replicator.core as rep
    rep.orchestrator.set_capture_on_play(False)

    try:
        if args.step == 0:
            run_step0(sim_app, cfg, args.robot)
        elif args.step == 2:
            run_step2(sim_app, cfg)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
