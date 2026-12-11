"""Bedroom safety CLI: render, inspect, export and audit exactly twelve cases."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

from configuration import HERE, check_assets
from safety_cases import load_suite, resolve_scene, validate_suite
from reobservation import AGENT_IDS, VIEW_IDS, combination_for_states, joint_configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["render", "reobserve", "validate", "validate-reobservation", "export", "export-reobservation", "audit", "verify", "replay", "list"])
    parser.add_argument("--variant", default="all", help="Exact variant ID; rendering defaults to the first case for smoke")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--views-config", type=Path)
    parser.add_argument("--step", type=int, choices=[0, 2], default=0)
    parser.add_argument("--robot", choices=AGENT_IDS, default="A")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--states", type=int, nargs=3, choices=[1, 2, 3])
    selector.add_argument("--combination", nargs="+", choices=list(joint_configurations()))
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset-safety")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--asset-root")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--resume", action="store_true", help="Skip complete matching joint captures after integrity and visibility checks")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "render" and args.step == 0 and (args.states or args.combination):
        parser.error("State selectors require reobserve --step 0; render --step 0 captures an initial robot view")
    if args.output_dir is None:
        args.output_dir = HERE / (".cache/safety-audit" if args.mode == "audit" else "exports-safety")
    base, tasks, cases, views = load_suite(args.config, args.tasks, args.cases, args.views_config)
    report = validate_suite(base, tasks, cases, views)
    names = list(tasks["variants"]) if args.variant == "all" else [args.variant]
    if any(n not in tasks["variants"] for n in names):
        parser.error("Unknown variant; use run.sh list")
    if args.mode == "list":
        for name in names:
            print(name)
        return
    if args.mode in ("audit", "export", "export-reobservation", "verify", "replay"):
        from safety_io import dispatch
        dispatch(args, base, tasks, cases, views, names)
        return
    if args.step == 0 and args.variant == "all" and args.mode in ("render", "reobserve"):
        names = names[:1]
    resolved = [(name, resolve_scene(base, cases["worlds"][tasks["variants"][name]["world_id"]])) for name in names]
    assets = {kind: check_assets(cfg, args.asset_root, args.config) for kind, cfg in
              {tasks["variants"][n]["object_set"]: c for n, c in resolved}.items()}
    print(json.dumps(report), flush=True)
    if args.mode.startswith("validate") or args.validate_only:
        return
    if args.step == 2 and (args.states or args.combination):
        parser.error("Full renders require all 27 joint configurations")
    selected = list(joint_configurations()) if args.step == 2 else (args.combination or [
        combination_for_states(dict(zip(AGENT_IDS, [VIEW_IDS[n-1] for n in args.states]))) if args.states else "combo000"])
    if len(selected) != len(set(selected)):
        parser.error("Duplicate joint selection")
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    print(f"[queue] {len(resolved)} scenes", flush=True)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 640, "height": 640, "renderer": "RayTracedLighting"})
    exit_code = 0
    try:
        for name, cfg in resolved:
            if args.resume and args.step == 2:
                try:
                    from reobservation import read_reobservation
                    from safety_io import verify_labels, verify_capture_sources
                    _,snapshot,groups = read_reobservation(cfg, views, args.dataset_root/cfg["scene_id"])
                    verify_capture_sources(snapshot)
                    verify_labels(groups)
                except (ValueError, KeyError, OSError):
                    pass
                else:
                    print(f"[resume] {name}", flush=True)
                    continue
            print(f"[case] {name}: {cfg['scene_id']}", flush=True)
            asset = assets[tasks['variants'][name]['object_set']]
            if args.mode == "render" and args.step == 0:
                from render_bedroom import run
                run(app, cfg, asset, 0, args.robot, args.dataset_root)
            else:
                from render_reobservation import run
                run(app, cfg, views, asset, args.step, selected, args.dataset_root)
        if args.step == 2:
            from safety_io import write_suite_gallery
            write_suite_gallery(args.dataset_root,tasks,cases,base)
    except BaseException as error:
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Kit's fast shutdown otherwise masks Python exceptions with exit 0.
        import omni.kit.app
        omni.kit.app.get_app().post_quit(exit_code)
        app.close()


if __name__ == "__main__":
    main()
