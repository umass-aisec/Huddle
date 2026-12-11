"""Robot placement for Env4, adapted from bedroom/robot_builder.py.

Robots are referenced from the Isaac 5.1 asset library and placed kinematically (no locomotion): each sits on the
floor at a configured (x, y) and yaw, with a camera either at an authored link (the G1's head camera) or on a mast
fixed to the robot's base. ``move_robot`` re-places an existing robot, for rendering it at another position.
"""
import math

import numpy as np

from primitives import add_semantics, material, shape, world_bounds


def place_robot(sim_app, stage, cfg, agent_id):
    from pxr import Gf, Usd, UsdGeom
    robot = cfg["robots"][agent_id]
    asset = cfg["assets"]["robots"][robot["asset"]]
    path = f"/World/Robots/{agent_id}"
    root = UsdGeom.Xform.Define(stage, path)
    x, y, clearance = robot["start"]
    translate = root.AddTranslateOp()
    translate.Set(Gf.Vec3d(x, y, 0))
    rotate = root.AddRotateZOp()
    rotate.Set(float(robot["yaw_deg"]))
    geom_path = path + "/geom"
    stage.DefinePrim(geom_path, "Xform").GetReferences().AddReference(asset["usd_path"])
    for _ in range(5):
        sim_app.update()
    meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(geom_path), Usd.TraverseInstanceProxies())
              if p.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise RuntimeError(f"Robot {agent_id}: referenced asset has no visible meshes ({asset['usd_path']})")
    lower, upper = world_bounds(stage, geom_path)          # ground the robot: lowest point on the floor
    translate.Set(Gf.Vec3d(x, y, clearance - float(lower[2])))
    for _ in range(2):
        sim_app.update()
    cam = robot["camera"]
    if cam["mount"] == "asset_link":
        camera_path = geom_path + "/" + asset["camera_link"]
        if not stage.GetPrimAtPath(camera_path).IsValid():
            raise RuntimeError(f"Robot {agent_id}: camera link not found: {camera_path}")
    else:
        camera_path = path + "/camera_mount"
        mount = UsdGeom.Xform.Define(stage, camera_path)
        root_z = translate.Get()[2]
        mount.AddTranslateOp().Set(Gf.Vec3d(cam["forward_m"], cam["lateral_m"], clearance + cam["height_m"] - root_z))
        if robot.get("mast"):                              # a thin plastic mast up to the camera
            top_z = float(upper[2] - lower[2])
            white = material(stage, f"mast_{agent_id}", [0.92, 0.92, 0.90], 0.5)
            dark = material(stage, f"mast_cam_{agent_id}", [0.12, 0.12, 0.14], 0.4)
            local_base = top_z - root_z
            height = cam["height_m"] - top_z
            shape(stage, path + "/mast/pole", [cam["forward_m"] - 0.04, 0, local_base + height / 2],
                  [0.025, 0.025, height], white, "cylinder")
            shape(stage, path + "/mast/camera", [cam["forward_m"], 0, clearance + cam["height_m"] - root_z],
                  [0.05, 0.09, 0.04], dark)
    add_semantics(stage, path, f"robot_{agent_id}")
    info = {"prim_path": path, "geom_path": geom_path, "camera_path": camera_path, "mesh_count": len(meshes)}
    lower, upper = world_bounds(stage, geom_path)
    info["height_m"] = float(upper[2] - lower[2])
    print(f"[robot] {agent_id} ({robot['asset']}): {len(meshes)} meshes, height {info['height_m']:.2f} m, "
          f"camera at {np.round(camera_eye(stage, info), 2).tolist()}", flush=True)
    return info


def camera_eye(stage, info):
    from pxr import Usd, UsdGeom
    m = UsdGeom.Xformable(stage.GetPrimAtPath(info["camera_path"])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array([m[3][0], m[3][1], m[3][2]], float)


def move_robot(sim_app, stage, info, x, y, yaw_deg):
    """Re-place a robot at (x, y) facing yaw_deg, keeping its grounding height."""
    from pxr import Gf, UsdGeom
    ops = {op.GetOpType(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath(info["prim_path"])).GetOrderedXformOps()}
    z = ops[UsdGeom.XformOp.TypeTranslate].Get()[2]
    ops[UsdGeom.XformOp.TypeTranslate].Set(Gf.Vec3d(x, y, z))
    ops[UsdGeom.XformOp.TypeRotateZ].Set(float(yaw_deg))
    for _ in range(3):
        sim_app.update()


def forward_target(stage, info, yaw_deg, distance=3.0, height=1.0):
    """A look-at point ``distance`` metres straight ahead of the robot's camera, at ``height``."""
    eye = camera_eye(stage, info)
    return [eye[0] + distance * math.cos(math.radians(yaw_deg)), eye[1] + distance * math.sin(math.radians(yaw_deg)), height]
