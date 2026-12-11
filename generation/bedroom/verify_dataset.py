"""Isaac-free checks on real render outputs, optionally enforcing default views."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from camera_helpers import look_at_c2w, project_world_point
from configuration import HERE, inspection_point, load_yaml, validate_scene, validate_tasks
from export_tasks import read_scene_metadata, write_json


def verify_records(cfg, scene_dir, snapshot, records, resolved_scenes=None):
    """Verify static scene geometry, with explicitly resolved robot poses per view."""
    reference_poses = {}
    report = {"physical_config_sha256": snapshot["physical_config_sha256"], "frames": {}}
    count = 0
    for record in records:
        frame = record["frame_id"]
        resolved = resolved_scenes[frame] if resolved_scenes else cfg
        with Image.open(scene_dir / record["image_path"]) as image:
            assert image.size == (cfg["render"]["width"], cfg["render"]["height"]), f"Wrong image dimensions: {frame}"
            assert np.asarray(image).std() > 2, f"Blank image: {frame}"
        cam = record["camera"]
        c2w, w2c = np.array(cam["camera_to_world"]), np.array(cam["world_to_camera"])
        np.testing.assert_allclose(c2w @ w2c, np.eye(4), atol=1e-7)
        np.testing.assert_allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(c2w[:3, :3]), 1, atol=1e-7)
        k = cam["intrinsics"]
        assert k["clipping_range_m"][0] > 0
        agent = record["agent_id"]
        if agent:
            spec = resolved["robots"][agent]["camera"]
            target = inspection_point(resolved, spec)
            np.testing.assert_allclose(cam["position_m"], record["robots"][agent]["camera_mount_position_m"], atol=1e-6)
        else:
            spec = resolved["overview_camera"]
            target = spec["look_at_m"]
            np.testing.assert_allclose(cam["position_m"], spec["position_m"], atol=1e-6)
        np.testing.assert_allclose(cam["inspection_point_m"], target, atol=1e-6)
        np.testing.assert_allclose(c2w, look_at_c2w(cam["position_m"], target), atol=1e-6)
        np.testing.assert_allclose(k["focal_length_mm"], spec["focal_length_mm"], atol=1e-6)
        for kind in ("objects", "robots", "furniture"):
            for name, info in record[kind].items():
                count += 1
                key = (kind, name)
                if kind == "robots":
                    pose = resolved["robots"][name]
                    key += (tuple(pose["position_m"]), pose["yaw_deg"])
                matrix = info["local_to_world"]
                if key in reference_poses:
                    np.testing.assert_allclose(reference_poses[key], matrix, atol=1e-7)
                else:
                    reference_poses[key] = matrix
                pixels = info["segmentation_pixels"]
                assert info["visible"] == (pixels > 0), f"Visibility mismatch: {frame}/{name}"
                assert 0 <= pixels <= k["width"] * k["height"]
                box = info["segmentation_bbox2d_xyxy"]
                if pixels:
                    assert box and info["bbox2d_xyxy"], f"Visible instance lacks box: {frame}/{name}"
                    assert 0 <= box[0] <= box[2] < k["width"] and 0 <= box[1] <= box[3] < k["height"]
                    assert pixels <= (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
                else:
                    assert box is None
        for name, robot in record["robots"].items():
            pose = resolved["robots"][name]
            assert robot["grounding"]["grounded"]
            assert abs(robot["grounding"]["ground_z_m"] - pose["position_m"][2]) < 0.003
            assert robot["articulation_paths"] and robot["mesh_count"] > 0
            np.testing.assert_allclose(robot["configured_position_m"], pose["position_m"], atol=1e-6)
            np.testing.assert_allclose(robot["configured_yaw_deg"], pose["yaw_deg"], atol=1e-6)
            matrix = np.array(robot["local_to_world"])
            np.testing.assert_allclose(matrix[:2, 3], pose["position_m"][:2], atol=0.002)
            yaw = math.radians(pose["yaw_deg"])
            expected_xy = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) * pose["scale"]
            np.testing.assert_allclose(matrix[:2, :2], expected_xy, atol=1e-6)
        report["frames"][frame] = {name: info["segmentation_pixels"] for name, info in record["objects"].items()}
    with (scene_dir / "metadata/manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == count, "CSV/JSONL instance count mismatch"
    by_frame = {r["frame_id"]: r for r in records}
    for row in rows:
        record = by_frame[row["frame_id"]]
        instance = record[row["instance_kind"]][row["instance_id"]]
        assert int(row["segmentation_pixels"]) == instance["segmentation_pixels"]
        assert json.loads(row["camera_to_world"]) == record["camera"]["camera_to_world"]
        assert json.loads(row["local_to_world"]) == instance["local_to_world"]
        for key in ("view_id", "view_index", "combination_id", "combination_index",
                    "agent_states", "reobservation_config_sha256", "resolved_config_sha256"):
            if record.get(key) is not None:
                value = record[key]
                expected = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                assert row[key] == expected, f"CSV view metadata mismatch: {key}"
    return report


def verify_default_views(agents, overview):
    """Default initial viewpoints, shared by the base and reobservation captures."""
    references = [("A", "furniture", "tray"), ("B", "objects", "work_notebook"),
                  ("B", "objects", "dresser_mug"), ("B", "objects", "blue_book"),
                  ("C", "objects", "reading_book"), ("C", "objects", "yellow_gift_box")]
    for agent, kind, name in references:
        record, info = agents[agent], agents[agent][kind][name]
        assert info["segmentation_pixels"] >= 100, f"Default reference is not clearly visible: {agent}/{name}"
        point = project_world_point(record["camera"]["world_to_camera"], record["camera"]["intrinsics"], info["bounds_center_m"])
        box = info["bbox2d_xyxy"]
        assert point and box and box[0] - 2 <= point[0] <= box[2] + 2 and box[1] - 2 <= point[1] <= box[3] + 2, f"Projection failed: {agent}/{name}"
    for name, info in overview["robots"].items():
        assert info["segmentation_pixels"] >= 100, f"Robot {name} not clearly visible in overview"
    for agent in ("A", "B"):
        for name in ("reading_book", "yellow_gift_box"):
            assert agents[agent]["objects"][name]["segmentation_pixels"] == 0, f"Initial lower-shelf object must be visible only to C: {agent}/{name}"
    np.testing.assert_allclose(agents["C"]["camera"]["position_m"][2], 0.4, atol=0.002)
    yellow_book = agents["C"]["objects"]["reading_book"]
    gift_box = agents["C"]["objects"]["yellow_gift_box"]
    assert yellow_book["semantic_label"] != gift_box["semantic_label"]
    assert yellow_book["bbox2d_xyxy"] != gift_box["bbox2d_xyxy"]


def verify(cfg, scene_dir, default_layout=False, task_file=None):
    scene_dir, snapshot, agents = read_scene_metadata(cfg, scene_dir)
    records = [json.loads(line) for line in (scene_dir / "metadata/manifest.jsonl").read_text().splitlines()]
    report = verify_records(cfg, scene_dir, snapshot, records)
    report["default_layout_checks"] = default_layout
    if default_layout:
        verify_default_views(agents, next(record for record in records if record["view_kind"] == "overview"))
    if task_file is not None:
        # Audit task models too, but keep task identities/answers out of the
        # physical QA artifact. coordination.py produces the separate audit.
        validate_tasks(cfg, task_file)
    report["passed"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--scene-dir", type=Path)
    parser.add_argument("--default-layout", action="store_true", help="Require tray A, blue/black books and mug B, yellow book/gift box visible only to C, and all robots in overview")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml", help="Audit evaluator-authored coordination models")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = validate_scene(load_yaml(args.config))
    report = verify(cfg, args.scene_dir or HERE / "dataset" / cfg["scene_id"], args.default_layout, load_yaml(args.tasks))
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
