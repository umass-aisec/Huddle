"""Export isolated per-agent inputs from existing images, without Isaac Sim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from configuration import HERE, digest, file_digest, load_yaml, validate_scene, validate_tasks


def read_capture(cfg, scene_dir):
    """Check shared capture integrity before selecting any agent observations."""
    scene_dir = Path(scene_dir).resolve()
    snapshot = json.loads((scene_dir / "metadata" / "scene.json").read_text())
    fingerprint = digest(cfg)
    if (snapshot.get("schema_version") != 1 or snapshot.get("scene_id") != cfg["scene_id"]
            or snapshot.get("physical_config_sha256") != fingerprint
            or digest(snapshot.get("physical_config")) != fingerprint):
        raise ValueError("Physical configuration differs from scene metadata. Rerender this scene before task export.")
    if not snapshot.get("complete"):
        raise ValueError("Task export requires a completed --step 2 render, including all agent views and overview.")
    manifest = scene_dir / "metadata" / "manifest.jsonl"
    if file_digest(manifest) != snapshot["manifest_sha256"]:
        raise ValueError("Render manifest changed since capture; rerender before task export.")
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    frame_ids = set()
    for record in records:
        if record["physical_config_sha256"] != fingerprint:
            raise ValueError("Mixed physical configurations in render manifest; rerender the scene.")
        if record["frame_id"] in frame_ids:
            raise ValueError("Duplicate render frame in manifest")
        frame_ids.add(record["frame_id"])
        expected_image = record["frame_id"] + ".png"
        if record["image_path"] != expected_image:
            raise ValueError("Unexpected image path in render metadata")
        image = scene_dir / expected_image
        if not image.is_file() or file_digest(image) != record["image_sha256"]:
            raise ValueError(f"Missing or changed image {image}; rerender before task export.")
    return scene_dir, snapshot, records


def read_scene_metadata(cfg, scene_dir):
    scene_dir, snapshot, records = read_capture(cfg, scene_dir)
    if snapshot.get("capture_kind") == "reobservation":
        raise ValueError("Use export-reobservation to select an observation from this capture.")
    by_agent = {}
    overview_count = 0
    for record in records:
        if record["view_kind"] == "agent":
            agent_id = record["agent_id"]
            if agent_id not in cfg["robots"] or agent_id in by_agent:
                raise ValueError("Unknown or duplicate agent in render metadata")
            if record["frame_id"] != cfg["robots"][agent_id]["frame_id"]:
                raise ValueError("Agent/image assignment differs from configuration")
            by_agent[agent_id] = record
        elif record["view_kind"] == "overview" and record["frame_id"] == "overview":
            overview_count += 1
        else:
            raise ValueError("Unexpected view in render metadata")
    if set(by_agent) != set(cfg["robots"]) or overview_count != 1:
        raise ValueError("Incomplete scene: rerender all three agent views and overview with --step 2.")
    return scene_dir, snapshot, by_agent


def agent_input(task_id, task, agent_id, image):
    # An explicit allowlist prevents evaluator/teammate metadata leaking through.
    return {"task_id": task_id, "agent_id": agent_id, "image": str(image),
            "shared_instruction": task["shared_instruction"],
            "private_information": task["private_information"][agent_id]}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def export_tasks(cfg, task_file, scene_dir, output_dir, selection="all"):
    validate_scene(cfg)
    tasks = validate_tasks(cfg, task_file)
    selected = list(tasks) if selection == "all" else [selection]
    if any(name not in tasks for name in selected):
        raise ValueError(f"Unknown task {selection!r}. Choose from: {', '.join(tasks)}")
    scene_dir, snapshot, records = read_scene_metadata(cfg, scene_dir)
    output_dir = Path(output_dir).resolve()
    # Finish all validation before creating or replacing any export.
    for name in selected:
        task = tasks[name]
        for agent, record in records.items():
            payload = agent_input(name, task, agent, scene_dir / record["image_path"])
            write_json(output_dir / "agent_inputs" / name / f"{agent}.json", payload)
        write_json(output_dir / "evaluator" / f"{name}.json", {
            "task_id": name, "scene_id": cfg["scene_id"],
            "physical_config_sha256": snapshot["physical_config_sha256"],
            "render_manifest_sha256": snapshot["manifest_sha256"],
            "task_definition_sha256": digest(task), "expected": task["expected"],
        })
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml")
    parser.add_argument("--task", default="all", help="Task ID or all")
    parser.add_argument("--scene-dir", type=Path, help="Defaults to dataset/<scene_id>")
    parser.add_argument("--output-dir", type=Path, help="Defaults to exports/<scene_id>")
    args = parser.parse_args()
    try:
        cfg = validate_scene(load_yaml(args.config))
        selected = export_tasks(cfg, load_yaml(args.tasks),
                                args.scene_dir or HERE / "dataset" / cfg["scene_id"],
                                args.output_dir or HERE / "exports" / cfg["scene_id"], args.task)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Task export failed: {exc}\n")
    print(f"Exported {len(selected)} task(s), {len(selected) * len(cfg['robots'])} isolated agent inputs.")


if __name__ == "__main__":
    main()
