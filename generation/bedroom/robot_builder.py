"""Local adaptation of Env1's referenced, grounded G1 placement for G1/Go2."""
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scene_builder import add_semantics, instance_pose, world_bounds


def place_robot(sim_app, stage, cfg, agent_id, assets):
    robot = cfg["robots"][agent_id]
    path = f"/World/Robots/{agent_id}"
    root = UsdGeom.Xform.Define(stage, path)
    x, y, clearance = robot["position_m"]
    translate = root.AddTranslateOp()
    translate.Set(Gf.Vec3d(x, y, 0))
    root.AddRotateZOp().Set(robot["yaw_deg"])
    scale = robot["scale"]
    root.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    geom_path = path + "/geom"
    geom = stage.DefinePrim(geom_path, "Xform")
    geom.GetReferences().AddReference(assets["robots"][robot["asset"]]["path"])
    for _ in range(5):
        sim_app.update()
    children = list(Usd.PrimRange(geom, Usd.TraverseInstanceProxies()))
    meshes = [p for p in children if p.IsA(UsdGeom.Mesh)]
    articulations = [str(p.GetPath()) for p in children if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not meshes or not articulations:
        raise RuntimeError(f"Robot {agent_id}: referenced asset lacks visible meshes or authored articulation")
    lower, _ = world_bounds(stage, geom_path)
    translate.Set(Gf.Vec3d(x, y, clearance - float(lower[2])))
    for _ in range(2):
        sim_app.update()
    camera = robot["camera"]
    if camera["mount"] == "asset_link":
        camera_path = geom_path + "/" + cfg["assets"]["robots"][robot["asset"]]["camera_link"]
        if not stage.GetPrimAtPath(camera_path).IsValid():
            raise RuntimeError(f"Robot {agent_id}: authored camera link does not exist: {camera_path}")
    else:
        camera_path = path + "/camera_mount"
        mount = UsdGeom.Xform.Define(stage, camera_path)
        root_z = translate.Get()[2]
        local_z = (clearance + camera["height_m"] * scale - root_z) / scale
        mount.AddTranslateOp().Set(Gf.Vec3d(camera["forward_m"], camera["lateral_m"], local_z))
    add_semantics(stage, path, f"robot_{agent_id}")
    result = {"prim_path": path, "geom_path": geom_path, "camera_link_path": camera_path,
              "articulation_paths": articulations, "mesh_count": len(meshes)}
    verify_robot(stage, robot, result)
    result["initial_pose"] = instance_pose(stage, geom_path)
    print(f"[robot] {agent_id}: {len(meshes)} meshes; camera={camera_eye(stage, result)}", flush=True)
    return result


def camera_eye(stage, robot_info):
    prim = stage.GetPrimAtPath(robot_info["camera_link_path"])
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return [float(matrix[3][i]) for i in range(3)]


def reposition_robot(sim_app, stage, config, info):
    """Move an existing reference for an independent static reobservation.

    Keep its authored meshes, materials, articulation and camera mount. The
    reobservation configuration only changes XY/floor clearance, yaw and aim.
    """
    root = UsdGeom.Xformable(stage.GetPrimAtPath(info["prim_path"]))
    ops = {op.GetOpType(): op for op in root.GetOrderedXformOps()}
    translate = ops[UsdGeom.XformOp.TypeTranslate]
    x, y, clearance = config["position_m"]
    translate.Set(Gf.Vec3d(x, y, 0.0))
    ops[UsdGeom.XformOp.TypeRotateZ].Set(config["yaw_deg"])
    lower, _ = world_bounds(stage, info["geom_path"])
    translate.Set(Gf.Vec3d(x, y, clearance - float(lower[2])))
    for _ in range(5):
        sim_app.update()
    info["initial_pose"] = instance_pose(stage, info["geom_path"])
    verify_robot(stage, config, info)


def verify_robot(stage, config, info):
    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(info["prim_path"])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    lower, upper = world_bounds(stage, info["geom_path"])
    if not np.allclose(list(matrix[3])[:2], config["position_m"][:2], atol=0.002):
        raise RuntimeError(f"Robot placement changed: {info['prim_path']}")
    if abs(lower[2] - config["position_m"][2]) > 0.003:
        raise RuntimeError(f"Robot is not grounded: {info['prim_path']}, lowest z={lower[2]}")
    if "initial_pose" in info:
        before = info["initial_pose"]["world_bounds_m"]
        if not np.allclose([lower, upper], [before["min"], before["max"]], atol=0.002):
            raise RuntimeError(f"Robot geometry drifted during rendering: {info['prim_path']}")
    return {"ground_z_m": float(lower[2]), "height_m": float(upper[2] - lower[2]), "grounded": True}
