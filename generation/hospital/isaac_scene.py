"""Isaac-side helpers shared by render_scene.py (scene check) and render_dataset.py (all case observations).

Import only after SimulationApp has started.
"""
import math

import numpy as np


def init_scene(sim_app, cfg):
    """New stage with the whole scene and all robots. Returns (stage, props, robots)."""
    import omni.usd
    from pxr import UsdGeom, UsdLux, UsdPhysics
    from robot_builder import place_robot
    from scene_builder import build_scene
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr().Set(0.0)
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr().Set(cfg["render"]["dome_intensity"])
    props = build_scene(sim_app, stage, cfg)
    robots = {a: place_robot(sim_app, stage, cfg, a) for a in cfg["robots"]}
    for prim in stage.Traverse():                       # robot assets may author their own physics scene
        if prim.IsA(UsdPhysics.Scene):
            UsdPhysics.Scene(prim).CreateGravityMagnitudeAttr().Set(0.0)
    return stage, props, robots


def camera_offsets(stage, cfg, robots):
    """Each robot's camera position relative to its base, in the robot's own frame (x forward, y left)."""
    from robot_builder import camera_eye
    out = {}
    for agent, info in robots.items():
        x, y, _ = cfg["robots"][agent]["start"]
        yaw = math.radians(cfg["robots"][agent]["yaw_deg"])
        d = camera_eye(stage, info)[:2] - np.array([x, y])
        out[agent] = np.array([math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]])
    return out


def show_only(stage, robots, agent):
    from pxr import UsdGeom
    for a, info in robots.items():
        img = UsdGeom.Imageable(stage.GetPrimAtPath(info["prim_path"]))
        img.MakeVisible() if a == agent else img.MakeInvisible()


def place_for_view(sim_app, stage, robots, offsets, agent, eye_xy, target):
    """Put ``agent`` so its camera stands at ``eye_xy`` facing ``target``; return the camera's world position."""
    from robot_builder import camera_eye, move_robot
    yaw = math.atan2(target[1] - eye_xy[1], target[0] - eye_xy[0])
    o = offsets[agent]
    base = np.array(eye_xy) - np.array([math.cos(yaw) * o[0] - math.sin(yaw) * o[1], math.sin(yaw) * o[0] + math.cos(yaw) * o[1]])
    move_robot(sim_app, stage, robots[agent], float(base[0]), float(base[1]), math.degrees(yaw))
    return camera_eye(stage, robots[agent])


def capture(sim_app, cam_path, size, steps, subframes, segmentation=False):
    """Render ``steps`` frames and return (rgb, segmentation dict or None)."""
    import omni.replicator.core as rep
    product = rep.create.render_product(cam_path, size)
    rgb_anno = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_anno.attach([product])
    seg_anno = None
    if segmentation:
        seg_anno = rep.AnnotatorRegistry.get_annotator("instance_segmentation", init_params={"colorize": False})
        seg_anno.attach([product])
    for _ in range(steps):
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)
        sim_app.update()
    rgb = rgb_anno.get_data()
    seg = seg_anno.get_data() if seg_anno else None
    rgb_anno.detach()
    if seg_anno:
        seg_anno.detach()
    product.destroy()
    if rgb is None or getattr(rgb, "ndim", 0) != 3:
        raise RuntimeError(f"No RGB image from {cam_path}")
    return rgb[:, :, :3], seg


def mask_for(seg, prim_path):
    """Boolean image of the pixels belonging to ``prim_path`` (or its children) in an instance-segmentation result."""
    if not seg or seg.get("data") is None:
        return None
    labels = seg.get("info", {}).get("idToLabels", {})
    ids = [int(k) for k, v in labels.items()
           if (isinstance(v, str) and (v == prim_path or v.startswith(prim_path + "/")))
           or (isinstance(v, dict) and any(str(x) == prim_path or str(x).startswith(prim_path + "/") for x in v.values()))]
    data = np.asarray(seg["data"])
    if data.ndim == 3:
        data = data[..., 0]
    return np.isin(data, ids)
