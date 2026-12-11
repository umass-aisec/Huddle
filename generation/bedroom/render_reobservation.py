"""Render all 27 joint bedroom configurations, using the real robot mounts.

Each agent independently selects one of three authored states. Like Env1, place
the entire team for a Cartesian-product combination, then capture all three
onboard cameras before moving anyone again. A team overview accompanies each
combination: 81 agent images and 27 overviews. All helpers are local to Env3.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import uuid

from configuration import HERE, check_assets, digest, load_yaml, validate_scene, validate_tasks
from render_bedroom import init_scene, install_capture, render_frame, write_metadata
from reobservation import (AGENT_IDS, VIEW_IDS, combination_for_states, joint_configurations,
                           joint_frame, resolve_joint, validate_views)
from joint_gallery import write_gallery


def activate_view(sim_app, stage, previous, resolved, robots):
    from robot_builder import reposition_robot
    moved = False
    for agent, info in robots.items():
        before, after = previous["robots"][agent], resolved["robots"][agent]
        if any(before[key] != after[key] for key in ("position_m", "yaw_deg")):
            reposition_robot(sim_app, stage, after, info)
            moved = True
    return moved


def run(sim_app, cfg, views, assets, step, selected, dataset_root):
    from camera_helpers import setup_camera
    stage, furniture, objects, robots = init_scene(sim_app, cfg, assets)
    destination = Path(dataset_root).resolve() / cfg["scene_id"]
    if step == 0:
        destination = destination / "smoke" / ("joint_" + "_".join(selected))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / (".capture_" + uuid.uuid4().hex)
    temporary.mkdir()
    camera, product, annos = setup_camera(stage, "/World/Cameras/Capture", cfg["render"], 24.0)
    combinations = joint_configurations()
    previous = cfg
    records = []
    try:
        for index, key in enumerate(selected):
            spec = combinations[key]
            resolved = resolve_joint(cfg, views, spec["agent_states"])
            activate_view(sim_app, stage, previous, resolved, robots)
            # No robot placement changes inside this loop. All four images
            # observe the exact same joint scene, including teammate occlusions.
            for agent_index, agent in enumerate([*AGENT_IDS, None]):
                steps = cfg["render"]["warmup_steps"] if agent_index == 0 or agent is None else cfg["render"]["per_pose_steps"]
                record = render_frame(sim_app, resolved, stage, furniture, objects, robots,
                                      camera, annos, agent, temporary, steps, frame_id=joint_frame(cfg, key, agent))
                view_id = spec["agent_states"][agent] if agent else None
                record.update({"physical_config_sha256": digest(cfg),
                               "reobservation_config_sha256": digest(views),
                               "resolved_config_sha256": digest(resolved), **spec,
                               "view_id": view_id, "view_index": VIEW_IDS.index(view_id) + 1 if agent else None})
                records.append(record)
            for agent, info in records[-1]["robots"].items():
                if info["segmentation_pixels"] < 100:
                    raise RuntimeError(f"Robot {agent} is not clearly visible in {key}'s overview")
            previous = resolved
            print(f"[joint] {index + 1}/{len(selected)} {key}: {spec['agent_states']}", flush=True)
        write_metadata(cfg, assets, records, temporary, complete=step == 2, extra_snapshot={
            "capture_kind": "reobservation", "reobservation_config": views,
            "reobservation_config_sha256": digest(views),
            "placement_mode": "cartesian_product", "combination_ids": selected,
            "joint_configurations": [combinations[key] for key in selected],
        })
        with (temporary / "metadata/README.md").open("a") as stream:
            stream.write("\nEach agent independently selects initial, angle02 or angle03. The complete Cartesian "
                         "product has 27 joint configurations. For each, all three robots take their selected poses "
                         "before any capture; three agent images and one overview share that unchanged team state. "
                         "A fixed onboard camera is captured again for every teammate configuration; images are not "
                         "assembled from an isolated-view pool. Each record includes combination_id, combination_index, "
                         "agent_states, view_id, view_index and resolved_config_sha256. Object/furniture poses stay fixed. "
                         "Group joint decisions by task_id and combination_id. No action, movement trajectory or "
                         "decision is inferred from poses. gallery.html is human-only; agent inputs exclude other "
                         "agents' views, state maps, captions, evaluator answers and overviews.\n")
        write_gallery(cfg, views, records, temporary)
        install_capture(temporary, destination, preserve_smoke=step == 2)
        print(f"[done] {destination}\n[gallery] {destination / 'gallery.html'}", flush=True)
    finally:
        for anno in annos.values():
            anno.detach([product.path])
        product.destroy()
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--views-config", type=Path, default=HERE / "config_reobservation.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml")
    parser.add_argument("--step", type=int, choices=[0, 2], default=0)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--combination", nargs="+", choices=list(joint_configurations()), help="Smoke joint configuration IDs; default combo000")
    selector.add_argument("--states", nargs=3, type=int, choices=[1, 2, 3], metavar=("A", "B", "C"), help="Smoke state numbers for A B C, e.g. --states 1 2 3")
    parser.add_argument("--asset-root")
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset-reobservation")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.step == 2 and (args.combination or args.states):
        parser.error("--step 2 captures all 27 combinations; use --step 0 for selected joint configurations")
    if args.step == 2:
        selected = list(joint_configurations())
    elif args.states:
        selected = [combination_for_states(dict(zip(AGENT_IDS, (VIEW_IDS[n - 1] for n in args.states))))]
    else:
        selected = args.combination or ["combo000"]
    if len(set(selected)) != len(selected):
        parser.error("Duplicate combination selection")
    try:
        cfg = validate_scene(load_yaml(args.config))
        views = validate_views(cfg, load_yaml(args.views_config))
        tasks = validate_tasks(cfg, load_yaml(args.tasks))
        assets = check_assets(cfg, args.asset_root, args.config)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Reobservation preflight failed: {exc}\n")
    print(f"[preflight] {cfg['scene_id']}: 3^3 = 27 joint configurations, 81 agent images + 27 overviews; {len(tasks)} valid tasks", flush=True)
    if args.validate_only:
        return
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": True, "width": cfg["render"]["width"],
                             "height": cfg["render"]["height"], "renderer": "RayTracedLighting"})
    try:
        run(sim_app, cfg, views, assets, args.step, selected, args.dataset_root)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
