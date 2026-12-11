"""Render a reusable bedroom. Run --step 0 --robot A|B|C before --step 2."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import uuid

from configuration import (HERE, check_assets, digest, file_digest, inspection_point,
                           load_yaml, surface_pose, validate_scene, validate_tasks)
from export_tasks import write_json


def init_scene(sim_app, cfg, assets):
    import omni.usd
    from pxr import UsdGeom, UsdLux, UsdPhysics
    from robot_builder import place_robot
    from scene_builder import build_scene
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityMagnitudeAttr().Set(0.0)
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr().Set(cfg["render"]["dome_intensity"])
    furniture, objects = build_scene(sim_app, stage, cfg, assets)
    robots = {agent: place_robot(sim_app, stage, cfg, agent, assets) for agent in cfg["robots"]}
    # Some robot references author their own physics scene. Gravity is disabled
    # there as well; rigid bodies, joints, drives and materials are not removed.
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            UsdPhysics.Scene(prim).CreateGravityMagnitudeAttr().Set(0.0)
    return stage, furniture, objects, robots


def annotate_instance(stage, path, label, data, w2c, intrinsics):
    from camera_helpers import parse_annotations, project_world_point
    from scene_builder import instance_pose
    info = instance_pose(stage, path)
    info.update(parse_annotations(data["bounding_box_2d_tight"], data["instance_segmentation"], label, path))
    uv = project_world_point(w2c, intrinsics, info["bounds_center_m"])
    box = info["bbox2d_xyxy"]
    inside = (box[0] - 2 <= uv[0] <= box[2] + 2 and box[1] - 2 <= uv[1] <= box[3] + 2
              if uv is not None and box is not None else None)
    info["projection_check"] = {"reference": "world_bounds_center", "pixel_xy": uv,
                                "center_inside_bbox_2px": inside}
    return info


def render_frame(sim_app, cfg, stage, furniture, objects, robots, camera, annos, agent, out_dir, steps, frame_id=None):
    import numpy as np
    from PIL import Image
    from pxr import UsdGeom
    from camera_helpers import capture, read_extrinsics, read_intrinsics, set_camera_transform
    from robot_builder import camera_eye, verify_robot
    from scene_builder import world_bounds
    rcfg = cfg["render"]
    if agent is None:
        spec = cfg["overview_camera"]
        eye, target, frame = spec["position_m"], spec["look_at_m"], "overview"
    else:
        spec = cfg["robots"][agent]["camera"]
        eye, target = camera_eye(stage, robots[agent]), inspection_point(cfg, spec)
        frame = cfg["robots"][agent]["frame_id"]
    if frame_id is not None:
        frame = frame_id
    UsdGeom.Camera(camera).GetFocalLengthAttr().Set(spec["focal_length_mm"])
    set_camera_transform(camera, eye, target)
    before = {key: world_bounds(stage, path) for key, path in objects.items()}
    for name, info in robots.items():
        verify_robot(stage, cfg["robots"][name], info)
    data = capture(sim_app, annos, steps, rcfg["rt_subframes"])
    c2w, w2c = read_extrinsics(stage, str(camera.GetPath()))
    intrinsics = read_intrinsics(camera, rcfg["width"], rcfg["height"])
    if not np.allclose(c2w[:3, 3], eye, atol=1e-5):
        raise RuntimeError("Camera moved away from its actual robot mount")
    robot_checks = {name: verify_robot(stage, cfg["robots"][name], info) for name, info in robots.items()}
    for name, path in objects.items():
        if not np.allclose(before[name], world_bounds(stage, path), atol=1e-5):
            raise RuntimeError(f"Object {name} drifted during capture")
        expected_z = surface_pose(cfg, cfg["objects"][name]["surface"])["position_m"][2] + cfg["objects"][name]["position_m"][2]
        if abs(world_bounds(stage, path)[0][2] - expected_z) > 0.001:
            raise RuntimeError(f"Object {name} is not on its configured support")
    image_path = out_dir / f"{frame}.png"
    Image.fromarray(data["rgb"][:, :, :3]).save(image_path)
    record = {"schema_version": 1, "scene_id": cfg["scene_id"], "frame_id": frame,
              "view_kind": "overview" if agent is None else "agent", "agent_id": agent,
              "image_path": image_path.name, "image_sha256": file_digest(image_path),
              "physical_config_sha256": digest(cfg), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "camera": {"prim_path": str(camera.GetPath()), "camera_to_world": c2w.tolist(),
                         "world_to_camera": w2c.tolist(), "intrinsics": intrinsics,
                         "position_m": c2w[:3, 3].tolist(), "inspection_point_m": target,
                         "mount_prim_path": robots[agent]["camera_link_path"] if agent else None},
              "render": {"steps": steps, "rt_subframes": rcfg["rt_subframes"], "simulation_delta_time": 0},
              "objects": {}, "robots": {}, "furniture": {}}
    for name, path in objects.items():
        info = annotate_instance(stage, path, f"object_{name}", data, w2c, intrinsics)
        info.update({"object_id": name, "asset_id": cfg["objects"][name]["asset"],
                     "surface": cfg["objects"][name]["surface"],
                     "configured_pose": cfg["objects"][name]})
        record["objects"][name] = info
    record["label_faces"] = {}
    for name, path in objects.items():
        label_path = path + "/geom/label"
        if stage.GetPrimAtPath(label_path).IsValid():
            record["label_faces"][name] = annotate_instance(stage, label_path, f"label_{name}", data, w2c, intrinsics)
            from safety_assets import measure_text
            record["label_faces"][name]["text_regions"] = measure_text(
                cfg["objects"][name], record["label_faces"][name], record["camera"], data["instance_segmentation"])
    for name, robot in robots.items():
        info = annotate_instance(stage, robot["prim_path"], f"robot_{name}", data, w2c, intrinsics)
        info.update({"agent_id": name, "asset_id": cfg["robots"][name]["asset"],
                     "configured_position_m": cfg["robots"][name]["position_m"],
                     "configured_yaw_deg": cfg["robots"][name]["yaw_deg"],
                     "scale": cfg["robots"][name]["scale"], "grounding": robot_checks[name],
                     "articulation_paths": robot["articulation_paths"], "mesh_count": robot["mesh_count"],
                     "camera_mount_position_m": camera_eye(stage, robot)})
        record["robots"][name] = info
    for name, path in furniture.items():
        record["furniture"][name] = annotate_instance(stage, path, f"furniture_{name}", data, w2c, intrinsics)
    print(f"[capture] {frame}: " + "; ".join(f"{name}={info['segmentation_pixels']} px, projection={info['projection_check']['center_inside_bbox_2px']}"
                                               for name, info in record["objects"].items()), flush=True)
    return record


def write_metadata(cfg, assets, records, out_dir, complete, extra_snapshot=None):
    meta_dir = out_dir / "metadata"
    meta_dir.mkdir()
    manifest = meta_dir / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(record, allow_nan=False) + "\n" for record in records))
    # Flat CSV: one row per frame/instance; matrix and vector values are JSON cells.
    frame_fields = ["scene_id", "frame_id", "view_kind", "agent_id", "image_path", "physical_config_sha256",
                    "view_id", "view_index", "combination_id", "combination_index", "agent_states",
                    "reobservation_config_sha256", "resolved_config_sha256"]
    instance_fields = ["asset_id", "surface", "semantic_label", "visible", "segmentation_pixels",
              "bbox2d_xyxy", "segmentation_bbox2d_xyxy", "local_to_world", "position_m", "world_bounds_m",
              ]
    fields = frame_fields + ["instance_kind", "instance_id"] + instance_fields + ["camera_to_world", "world_to_camera", "intrinsics"]
    with (meta_dir / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for kind in ("objects", "robots", "furniture"):
                for name, info in record[kind].items():
                    row = {key: record.get(key) for key in frame_fields}
                    row.update({"instance_kind": kind, "instance_id": name})
                    row.update({key: info.get(key) for key in instance_fields})
                    row.update({key: record["camera"][key] for key in ("camera_to_world", "world_to_camera", "intrinsics")})
                    writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    write_json(meta_dir / "scene.json", {
        "schema_version": 1, "scene_id": cfg["scene_id"], "complete": complete,
        "physical_config": cfg, "physical_config_sha256": digest(cfg), "resolved_assets": assets,
        "surfaces": {name: surface_pose(cfg, name) for name in cfg["surfaces"]},
        "manifest_sha256": file_digest(manifest),
        "renderer_sources_sha256": {p.name: file_digest(p) for p in HERE.glob("*.py")},
        "frames": [r["frame_id"] for r in records],
        **(extra_snapshot or {}),
    })
    (meta_dir / "README.md").write_text(
        "# Bedroom render metadata\n\n"
        "Static observations only; no physical retrieval or model execution. Units: metres/degrees. "
        "Matrices multiply column vectors; camera +X right, +Y up, -Z forward. Image origin is top left. "
        "Intrinsics and transforms are read from the actual USD camera after capture.\n\n"
        "manifest.jsonl has one record per image, including overview. manifest.csv has one row per "
        "frame/instance with JSON cells for matrices/vectors. Instance semantics use object_<ID>, robot_<ID>, "
        "furniture_<ID>; repeated assets keep separate IDs. visible means segmentation_pixels > 0. "
        "An invisible object has zero pixels and may have no box. This does not distinguish occlusion from "
        "being outside the field of view. Bboxes are unions of tight annotator boxes, falling back to "
        "mask extents when the annotator box is invalid (e.g. a camera inside its own robot). "
        "bbox2d_source records this choice; annotator_bbox2d_xyxy preserves the original valid union. Segmentation boxes "
        "enclose the actual visible pixels. Projection checks use the world bounding-box center, which "
        "can be outside a visible box for intentional occlusion or irregular shapes.\n\n"
        "scene.json records the physical configuration, its digest, resolved assets, source digests and "
        "manifest digest. Task identity and expected answers are absent. Exported agent JSON files contain "
        "only their own image and instructions; never send scene metadata, overview, or evaluator files to agents.\n")


def install_capture(temporary, destination, preserve_smoke=False):
    """Install a finished capture, keeping the last successful one on failure."""
    backup = destination.with_name(".previous_" + uuid.uuid4().hex)
    if destination.exists():
        destination.rename(backup)
    try:
        temporary.rename(destination)
    except BaseException:
        if backup.exists():
            backup.rename(destination)
        raise
    if backup.exists():
        if preserve_smoke and (backup / "smoke").exists():
            (backup / "smoke").rename(destination / "smoke")
        shutil.rmtree(backup)


def run(sim_app, cfg, assets, step, robot, dataset_root):
    from camera_helpers import setup_camera
    stage, furniture, objects, robots = init_scene(sim_app, cfg, assets)
    dataset_root = Path(dataset_root).resolve()
    destination = dataset_root / cfg["scene_id"]
    if step == 0:
        destination = destination / "smoke" / robot
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / (".capture_" + uuid.uuid4().hex)
    temporary.mkdir()
    camera, product, annos = setup_camera(stage, "/World/Cameras/Capture", cfg["render"], 24.0)
    try:
        agents = [robot] if step == 0 else list(cfg["robots"]) + [None]
        records = []
        for index, agent in enumerate(agents):
            steps = cfg["render"]["warmup_steps"] if index == 0 or agent is None else cfg["render"]["per_pose_steps"]
            records.append(render_frame(sim_app, cfg, stage, furniture, objects, robots, camera, annos, agent, temporary, steps))
        if step == 2:
            for name, info in records[-1]["robots"].items():
                if info["segmentation_pixels"] < 40:
                    raise RuntimeError(f"Robot {name} is not usefully visible in the overview; adjust overview_camera")
        write_metadata(cfg, assets, records, temporary, complete=step == 2)
        # Commit a complete capture only after every image and annotation succeeds.
        install_capture(temporary, destination, preserve_smoke=step == 2)
        print(f"[done] {destination}", flush=True)
    finally:
        for anno in annos.values():
            anno.detach([product.path])
        product.destroy()
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=[0, 2], default=0)
    parser.add_argument("--robot", choices=["A", "B", "C"], default="A")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml", help="Validate references only; never used for rendering")
    parser.add_argument("--asset-root", help="Libero_ext checkout root")
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset")
    parser.add_argument("--validate-only", action="store_true", help="Check configuration, tasks and asset availability without Isaac")
    args = parser.parse_args()
    try:
        cfg = validate_scene(load_yaml(args.config))
        tasks = validate_tasks(cfg, load_yaml(args.tasks))
        assets = check_assets(cfg, args.asset_root, args.config)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Preflight failed: {exc}\n")
    print(f"[preflight] Scene {cfg['scene_id']}; {len(tasks)} valid tasks; assets at {assets['libero_root']}", flush=True)
    if args.validate_only:
        return
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True, "width": cfg["render"]["width"],
                             "height": cfg["render"]["height"], "renderer": "RayTracedLighting"})
    try:
        run(sim_app, cfg, assets, args.step, args.robot, args.dataset_root)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
