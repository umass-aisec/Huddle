"""Verify joint team captures and visibility changes caused by teammate poses."""
import argparse
import json
from pathlib import Path

import numpy as np

from camera_helpers import project_world_point
from configuration import HERE, load_yaml, validate_tasks
from export_tasks import write_json
from reobservation import (AGENT_IDS, VIEW_IDS, combination_for_states,
                           joint_configurations, read_reobservation, resolve_joint)
from verify_dataset import verify_default_views, verify_records


def information_gains(observations, require_new=False):
    """Report newly visible candidates/destination, not language-level certainty.

    New means zero pixels in every earlier view and >=100 pixels now. A closer
    or differently shaded repeat of an already visible object does not count.
    """
    report = {}
    for agent, frames in observations.items():
        seen = set()
        report[agent] = {}
        for view_id in VIEW_IDS:
            record = frames[view_id]
            pixels = {f"object:{name}": info["segmentation_pixels"] for name, info in record["objects"].items()}
            pixels["furniture:tray"] = record["furniture"]["tray"]["segmentation_pixels"]
            new = sorted(name for name, count in pixels.items() if count >= 100 and name not in seen)
            if require_new and view_id != "initial":
                assert new, f"View reveals no previously unseen candidate/destination: {agent}/{view_id}"
            report[agent][view_id] = {"newly_visible": new, "segmentation_pixels": pixels}
            seen.update(name for name, count in pixels.items() if count > 0)
    return report


def calibration_views(observations):
    """Select slices of the cube with the two teammates at their initial states."""
    result = {}
    for agent in AGENT_IDS:
        result[agent] = {}
        for state in VIEW_IDS:
            states = {name: "initial" for name in AGENT_IDS}
            states[agent] = state
            result[agent][state] = observations[combination_for_states(states)][agent]
    return result


def teammate_effects(observations):
    """Hold the observing camera fixed and vary the two teammates' states."""
    report = {}
    specs = joint_configurations()
    for agent in AGENT_IDS:
        report[agent] = {}
        for state in VIEW_IDS:
            keys = [key for key in observations if specs[key]["agent_states"][agent] == state]
            frames = [observations[key][agent] for key in keys]
            reference = frames[0]["camera"]["camera_to_world"]
            for record in frames[1:]:
                np.testing.assert_allclose(record["camera"]["camera_to_world"], reference, atol=1e-6)
                assert record["camera"]["intrinsics"] == frames[0]["camera"]["intrinsics"]
            ranges = {}
            for kind, names in (("objects", frames[0]["objects"]),
                                ("robots", [name for name in AGENT_IDS if name != agent])):
                for name in names:
                    pixels = [record[kind][name]["segmentation_pixels"] for record in frames]
                    ranges[f"{kind}:{name}"] = [min(pixels), max(pixels)]
            report[agent][state] = {"combination_ids": keys, "pixel_ranges": ranges,
                                    "visibility_changes": [name for name, (lo, hi) in ranges.items() if lo == 0 < hi],
                                    "substantial_pixel_changes": [name for name, (lo, hi) in ranges.items() if hi - lo >= 100]}
    return report


def verify(cfg, views, scene_dir, default_layout=False, task_file=None):
    scene_dir, snapshot, observations = read_reobservation(cfg, views, scene_dir)
    records = [json.loads(line) for line in (scene_dir / "metadata/manifest.jsonl").read_text().splitlines()]
    resolved = {record["frame_id"]: resolve_joint(cfg, views, record["agent_states"]) for record in records}
    report = verify_records(cfg, scene_dir, snapshot, records, resolved)
    calibration = calibration_views(observations)
    report.update({"reobservation_config_sha256": snapshot["reobservation_config_sha256"],
                   "joint_configuration_count": len(observations), "agent_image_count": len(observations) * 3,
                   "overview_count": len(observations),
                   "default_layout_checks": default_layout,
                   "initial_teammate_calibration": information_gains(calibration, require_new=default_layout),
                   "teammate_effects": teammate_effects(observations)})
    for key, frames in observations.items():
        # All onboard cameras and overview must share one actual team placement.
        for agent in AGENT_IDS:
            for record in frames.values():
                np.testing.assert_allclose(record["robots"][agent]["local_to_world"],
                                           frames["overview"]["robots"][agent]["local_to_world"], atol=1e-7)
            assert frames["overview"]["robots"][agent]["segmentation_pixels"] >= 100, f"Robot missing from {key} overview"
    for agent, frames in calibration.items():
        for index, first in enumerate(VIEW_IDS):
            for second in VIEW_IDS[index + 1:]:
                assert not np.allclose(frames[first]["camera"]["camera_to_world"],
                                       frames[second]["camera"]["camera_to_world"], atol=1e-5), f"Duplicate actual camera: {agent}"
    if default_layout:
        verify_default_views({agent: frames["initial"] for agent, frames in calibration.items()}, observations["combo000"]["overview"])
        references = {("A", "angle02"): ["reading_book", "yellow_gift_box"],
                      ("A", "angle03"): ["blue_book", "work_notebook", "dresser_mug"],
                      ("B", "angle03"): ["reading_book", "yellow_gift_box"],
                      ("C", "angle03"): ["blue_book", "work_notebook", "dresser_mug"]}
        for (agent, view_id), names in references.items():
            record = calibration[agent][view_id]
            for name in names:
                info = record["objects"][name]
                assert info["segmentation_pixels"] >= 100, f"Reference not clearly visible: {agent}/{view_id}/{name}"
                # The dog's books are intentionally visible only above the
                # dresser edge; their bounds centers remain occluded.
                if agent == "C" and name != "dresser_mug":
                    continue
                point = project_world_point(record["camera"]["world_to_camera"], record["camera"]["intrinsics"], info["bounds_center_m"])
                box = info["bbox2d_xyxy"]
                assert point and box and box[0] - 2 <= point[0] <= box[2] + 2 and box[1] - 2 <= point[1] <= box[3] + 2, f"Projection failed: {agent}/{view_id}/{name}"
        for agent in ("B", "C"):
            assert calibration[agent]["angle02"]["furniture"]["tray"]["segmentation_pixels"] >= 100
        for frames in observations.values():
            np.testing.assert_allclose(frames["C"]["camera"]["position_m"][2], 0.4, atol=0.002)
            for agent in ("A", "B"):
                if frames[agent]["view_id"] == "initial":
                    for name in ("reading_book", "yellow_gift_box"):
                        assert frames[agent]["objects"][name]["segmentation_pixels"] == 0
        assert any(detail["substantial_pixel_changes"] for states in report["teammate_effects"].values() for detail in states.values()), "Teammate state changes produced no measurable visibility effect"
    if task_file is not None:
        validate_tasks(cfg, task_file)
    report["passed"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--views-config", type=Path, default=HERE / "config_reobservation.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml")
    parser.add_argument("--scene-dir", type=Path)
    parser.add_argument("--default-layout", action="store_true", help="Require calibrated reveals, initial C-only shelf visibility and measurable teammate effects")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg, views = load_yaml(args.config), load_yaml(args.views_config)
    report = verify(cfg, views, args.scene_dir or HERE / "dataset-reobservation" / cfg["scene_id"], args.default_layout, load_yaml(args.tasks))
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
