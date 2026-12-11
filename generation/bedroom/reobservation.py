"""Isaac-free joint configurations, capture validation and grouped task export."""
from __future__ import annotations

import argparse
import copy
import itertools
from pathlib import Path
import shutil
import tempfile

from configuration import HERE, digest, load_yaml, validate_scene, validate_tasks
from export_tasks import agent_input, read_capture, write_json

VIEW_IDS = ("initial", "angle02", "angle03")
AGENT_IDS = ("A", "B", "C")


def resolve_view(cfg, views, agent, view_id):
    """Resolve one state for validation/calibration, with other states initial."""
    states = {name: "initial" for name in AGENT_IDS}
    states[agent] = view_id
    return resolve_joint(cfg, views, states)


def resolve_joint(cfg, views, states):
    if set(states) != set(AGENT_IDS) or any(v not in VIEW_IDS for v in states.values()):
        raise ValueError("A joint configuration needs one valid state for each of A, B and C")
    resolved = copy.deepcopy(cfg)
    for agent in AGENT_IDS:
        spec = views["agents"][agent][states[agent]]
        robot = resolved["robots"][agent]
        robot.update(copy.deepcopy(spec.get("pose", {})))
        robot["camera"].update(copy.deepcopy(spec.get("camera", {})))
    return resolved


def joint_configurations():
    """Stable IDs: A is the outer axis, then B, then C; YAML order is irrelevant."""
    return {f"combo{index:03d}": {"combination_id": f"combo{index:03d}",
                               "combination_index": index,
                               "agent_states": dict(zip(AGENT_IDS, states))}
            for index, states in enumerate(itertools.product(VIEW_IDS, repeat=3))}


def combination_for_states(states):
    if set(states) != set(AGENT_IDS) or any(v not in VIEW_IDS for v in states.values()):
        raise ValueError("Invalid joint state selection")
    return next(key for key, spec in joint_configurations().items() if spec["agent_states"] == states)


def joint_frame(cfg, combination_id, agent):
    suffix = cfg["robots"][agent]["frame_id"] if agent else "overview"
    return f"{combination_id}_{suffix}"


def validate_views(cfg, views):
    validate_scene(cfg)
    if (set(views) != {"schema_version", "placement_mode", "agents"}
            or views["schema_version"] != 2 or views["placement_mode"] != "cartesian_product"):
        raise ValueError("Joint reobservation needs schema_version: 2, placement_mode: cartesian_product and agents")
    if not isinstance(views["agents"], dict) or set(views["agents"]) != set(cfg["robots"]):
        raise ValueError("Reobservation agent IDs must be exactly A, B and C")
    for agent, definitions in views["agents"].items():
        if not isinstance(definitions, dict) or set(definitions) != set(VIEW_IDS):
            raise ValueError(f"{agent} requires exactly initial, angle02 and angle03")
        resolved_poses = set()
        for view_id in VIEW_IDS:
            spec = definitions[view_id]
            if (not isinstance(spec, dict) or set(spec) - {"label", "pose", "camera"}
                    or not isinstance(spec.get("label"), str) or not spec["label"].strip()):
                raise ValueError(f"Invalid view definition: {agent}/{view_id}")
            if (not isinstance(spec.get("pose", {}), dict)
                    or set(spec.get("pose", {})) - {"position_m", "yaw_deg"}):
                raise ValueError(f"View pose may override only position_m and yaw_deg: {agent}/{view_id}")
            if (not isinstance(spec.get("camera", {}), dict)
                    or set(spec.get("camera", {})) - {"inspection_surface", "look_at_offset_m", "focal_length_mm"}):
                raise ValueError(f"View camera may override aim and lens, not its mount: {agent}/{view_id}")
            if view_id == "initial" and (spec.get("pose") or spec.get("camera")):
                raise ValueError("Initial views must inherit config.yaml without overrides")
            resolved = validate_scene(resolve_view(cfg, views, agent, view_id))
            robot = resolved["robots"][agent]
            # Floor observations keep the authored mount height. A view is not
            # permission to lift a robot into the air to see over furniture.
            if robot["position_m"][2] != cfg["robots"][agent]["position_m"][2]:
                raise ValueError(f"View must preserve robot floor clearance: {agent}/{view_id}")
            half = [v / 2 - cfg["room"]["wall_thickness_m"] / 2 for v in cfg["room"]["size_m"]]
            if any(abs(robot["position_m"][i]) >= half[i] for i in range(2)):
                raise ValueError(f"View places robot outside the room: {agent}/{view_id}")
            pose_hash = digest(robot)
            if pose_hash in resolved_poses:
                raise ValueError(f"Duplicate viewpoint for {agent}; every view must differ")
            resolved_poses.add(pose_hash)
    return views


def group_joint_records(cfg, views, snapshot, records, require_complete=True):
    """Reject isolated-view captures and any mix of team states within a group."""
    fingerprint = digest(views)
    if (snapshot.get("capture_kind") != "reobservation"
            or snapshot.get("placement_mode") != "cartesian_product"
            or snapshot.get("reobservation_config_sha256") != fingerprint
            or digest(snapshot.get("reobservation_config")) != fingerprint):
        raise ValueError("Joint configuration differs from capture. Rerender all 27 combinations before export.")
    combinations = joint_configurations()
    captured = snapshot.get("combination_ids", [])
    if (not isinstance(captured, list) or not captured or len(set(captured)) != len(captured)
            or any(key not in combinations for key in captured)
            or (require_complete and set(captured) != set(combinations))):
        raise ValueError("Incomplete joint configuration inventory")
    if snapshot.get("joint_configurations") != [combinations[key] for key in captured]:
        raise ValueError("Joint configuration inventory differs from configured states")
    observations = {key: {} for key in captured}
    resolved_hashes = {key: digest(resolve_joint(cfg, views, combinations[key]["agent_states"])) for key in captured}
    for record in records:
        if record.get("reobservation_config_sha256") != fingerprint:
            raise ValueError("Mixed reobservation configurations in manifest")
        key = record.get("combination_id")
        if key not in observations:
            raise ValueError("Unknown joint combination in manifest")
        spec = combinations[key]
        if (record.get("agent_states") != spec["agent_states"]
                or record.get("combination_index") != spec["combination_index"]):
            raise ValueError("Mixed team states within a joint combination")
        agent = record["agent_id"]
        if record["view_kind"] == "overview" and agent is None:
            slot, view_id, view_index = "overview", None, None
        elif record["view_kind"] == "agent":
            if agent not in AGENT_IDS:
                raise ValueError("Unknown agent in joint manifest")
            slot, view_id = agent, spec["agent_states"][agent]
            view_index = VIEW_IDS.index(view_id) + 1
        else:
            raise ValueError("Unexpected reobservation frame")
        if (record["frame_id"] != joint_frame(cfg, key, agent) or slot in observations[key]
                or record.get("view_id") != view_id or record.get("view_index") != view_index):
            raise ValueError("Agent/state/image assignment differs from joint configuration")
        if record.get("resolved_config_sha256") != resolved_hashes[key]:
            raise ValueError("Resolved team pose differs from configuration; rerender")
        observations[key][slot] = record
    if any(set(frames) != {*AGENT_IDS, "overview"} for frames in observations.values()):
        raise ValueError("Incomplete joint capture: each combination requires A, B, C and its overview")
    return observations


def read_reobservation(cfg, views, scene_dir):
    validate_views(cfg, views)
    scene_dir, snapshot, records = read_capture(cfg, scene_dir)
    observations = group_joint_records(cfg, views, snapshot, records)
    return scene_dir, snapshot, observations


def export_observations(cfg, views, task_file, scene_dir, output_dir, selection="all", combination="all"):
    tasks = validate_tasks(cfg, task_file)
    selected = list(tasks) if selection == "all" else [selection]
    if any(name not in tasks for name in selected):
        raise ValueError(f"Unknown task {selection!r}")
    combinations = joint_configurations()
    if combination not in (*combinations, "all"):
        raise ValueError(f"Unknown combination {combination!r}")
    scene_dir, snapshot, observations = read_reobservation(cfg, views, scene_dir)
    output_dir = Path(output_dir).resolve()
    chosen = list(combinations) if combination == "all" else [combination]
    if output_dir == scene_dir or output_dir in scene_dir.parents or scene_dir in output_dir.parents:
        raise ValueError("Export directory must be separate from the render directory")
    managed = {"agent_inputs", "episodes", "evaluator", "export.json"}
    if output_dir.exists() and any(p.name not in managed for p in output_dir.iterdir()):
        raise ValueError("Choose an empty output directory or an existing bedroom export directory")
    # Stage a complete bundle so legacy nine-view exports or older captures
    # cannot remain mixed with current episodes. Validation precedes all writes.
    from render_bedroom import install_capture
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".export_", dir=output_dir.parent))
    provenance = {"physical_config_sha256": snapshot["physical_config_sha256"],
                  "reobservation_config_sha256": snapshot["reobservation_config_sha256"],
                  "render_manifest_sha256": snapshot["manifest_sha256"]}
    try:
        for name in selected:
            for key in chosen:
                paths = {}
                for agent in AGENT_IDS:
                    record = observations[key][agent]
                    payload = agent_input(name, tasks[name], agent, scene_dir / record["image_path"])
                    payload["combination_id"] = key  # opaque grouping key; no teammate state map
                    relative = Path("agent_inputs") / name / key / f"{agent}.json"
                    write_json(temporary / relative, payload)
                    paths[agent] = str(output_dir / relative)
                write_json(temporary / "episodes" / name / f"{key}.json", {
                    "episode_id": f"{name}/{key}", "task_id": name, **combinations[key],
                    "agent_inputs": paths, "observation_frames": {agent: observations[key][agent]["frame_id"] for agent in AGENT_IDS},
                    **provenance,
                })
            write_json(temporary / "evaluator" / f"{name}.json", {
                "task_id": name, "scene_id": cfg["scene_id"], **provenance,
                "evaluation_unit": "task_and_joint_configuration", "combination_ids": chosen,
                "task_definition_sha256": digest(tasks[name]),
                "task_expected": tasks[name]["expected"],
                "task_expected_scope": "task_goal_after_sufficient_evidence",
                "joint_action_expected": None,
            })
        write_json(temporary / "export.json", {"schema_version": 2, "placement_mode": "cartesian_product",
                   "scene_id": cfg["scene_id"], "tasks": selected, "combination_ids": chosen,
                   "agent_input_count": len(selected) * len(chosen) * 3,
                   "episode_count": len(selected) * len(chosen), **provenance})
        install_capture(temporary, output_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return len(selected) * len(chosen) * 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--views-config", type=Path, default=HERE / "config_reobservation.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml")
    parser.add_argument("--task", default="all")
    parser.add_argument("--combination", choices=[*joint_configurations(), "all"], default="all")
    parser.add_argument("--scene-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        cfg, views = load_yaml(args.config), load_yaml(args.views_config)
        count = export_observations(cfg, views, load_yaml(args.tasks),
                                    args.scene_dir or HERE / "dataset-reobservation" / cfg["scene_id"],
                                    args.output_dir or HERE / "exports-reobservation" / cfg["scene_id"], args.task, args.combination)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Reobservation export failed: {exc}\n")
    print(f"Exported {count} isolated agent inputs in {count // 3} joint episodes; evaluator answers stored separately.")


if __name__ == "__main__":
    main()
