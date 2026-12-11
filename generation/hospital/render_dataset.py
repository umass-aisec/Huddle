"""Render every robot's observation for every case: one image per (case, robot, view the robot can ever see).

    ./run.sh render                                  # all 12 cases into dataset-mri/
    ./run.sh render --cases implant_mode_hold --robots R1

For each view the robot is placed so its own camera stands at the view's eye point, facing its target; the other
robots are hidden (each robot's images are independent of where the others are). Case panels are rewritten per case.
Images whose visible case content is identical (same robot, view and room text) are rendered once and reused.
Per case it writes ``<case>/views.json`` (image paths and the readability of every panel the view is meant to show)
and ``<case>/contact_sheet.png``. Needs Isaac Sim 5.1 on an RT-core GPU (L40S).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent


def room_of_point(cfg, x, y):
    for name, room in cfg["layout"]["rooms"].items():
        (x0, x1), (y0, y1) = room["x_m"], room["y_m"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--cases-file", type=Path, default=HERE / "cases.yaml")
    parser.add_argument("--out", type=Path, default=HERE / "dataset-mri")
    parser.add_argument("--cases", nargs="*", help="only these case names")
    parser.add_argument("--robots", nargs="*", help="only these robots (R1 R2 R3)")
    parser.add_argument("--views", nargs="*", help="only these views")
    args = parser.parse_args()

    from cases import load_cases, panel_texts
    from protocol import load_rules
    cfg = yaml.safe_load(args.config.read_text())
    doc, cases = load_cases(args.cases_file, cfg)
    rules = load_rules(cfg)
    # documents whose text differs between cases carry case information: any view that can read one it is not
    # meant to show is a leak (e.g. the transfer sheet readable from the ward entrance)
    varying = sorted(n for n in cases[0]["panels"] if len({json.dumps(c["panels"][n]) for c in cases}) > 1)
    if args.cases:
        cases = [c for c in cases if c["name"] in args.cases]
    agents = args.robots or list(cfg["robots"])
    args.out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    t0 = time.time()
    from isaacsim import SimulationApp
    r = cfg["render"]
    sim_app = SimulationApp({"headless": True, "width": r["width"], "height": r["height"], "renderer": "RayTracedLighting"})
    failed = False
    try:
        from PIL import Image
        from isaac_scene import camera_offsets, capture, init_scene, mask_for, place_for_view, show_only
        from primitives import camera
        from readability import Camera, is_leak, measure, panel_frames
        from render_scene import contact_sheet
        from scene_builder import set_panel_lines, set_patch

        stage, props, robots = init_scene(sim_app, cfg)
        offsets = camera_offsets(stage, cfg, robots)
        frames = panel_frames(cfg)
        static = {p["name"]: p["lines"] for p in cfg["panels"] if not p.get("case")}
        panel_room = {p["name"]: room_of_point(cfg, p["position"][0], p["position"][1]) for p in cfg["panels"]}
        prim_of = lambda name: (f"/World/Custom/{name}/text" if name.startswith("parking_P") else f"/World/Panels/{name}")
        thresholds = cfg["readability"]
        print(f"[scene] built in {time.time() - t0:.0f}s; {len(cases)} cases, robots {agents}", flush=True)

        cache, first, written = {}, True, 0
        current = {}                                           # panel name -> lines currently on stage
        for case in cases:
            tc = time.time()
            case_dir = args.out / case["name"]
            set_patch(stage, case["patch"] == "plain")
            records = []
            for agent in agents:
                show_only(stage, robots, None)                  # observations show no robots, the viewer included
                views = [v for v in rules.views_for(agent) if not args.views or v in args.views]
                for view in views:
                    spec = cfg["views"]["sheet" if view.startswith("sheet_") else view]
                    texts = panel_texts(case, view)
                    for name, lines in texts.items():          # rewrite only what changed
                        if current.get(name) != lines:
                            set_panel_lines(stage, cfg, name, lines)
                            current[name] = lines
                    room = rules.room_of(view)
                    visible = {n: texts[n] for n in texts if panel_room.get(n) == room} if room else {}
                    key = hashlib.sha256(json.dumps([agent, view, visible, case["patch"] if room == "ward" else None],
                                                    sort_keys=True).encode()).hexdigest()[:20]
                    out = case_dir / agent / f"{view}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if key in cache:
                        shutil.copyfile(cache[key]["image"], out)
                        metrics, leaks = cache[key]["readability"], cache[key]["leaks"]
                    else:
                        eye = place_for_view(sim_app, stage, robots, offsets, agent, spec["eye"], spec["target"])
                        camera(stage, "/World/ObsCam", r, spec["focal"], eye.tolist(), spec["target"])
                        rgb, seg = capture(sim_app, "/World/ObsCam", (r["width"], r["height"]),
                                           r["warmup_steps"] if first else r["per_view_steps"], r["rt_subframes"], segmentation=True)
                        first = False
                        Image.fromarray(rgb).save(out)
                        cam = Camera(eye.tolist(), spec["target"], spec["focal"], r)
                        metrics = {}
                        for name in spec["reads"]:
                            m = measure(frames[name], texts.get(name, static.get(name, [name.split("_")[-1]])), cam,
                                        mask_for(seg, prim_of(name)))
                            m["readable"] = (m["cap_height_px"] >= thresholds["min_cap_height_px"]
                                             and m["visible_fraction"] >= thresholds["min_visible_fraction"])
                            metrics[name] = m
                        for name in spec.get("shows", []):           # objects that must be visible (e.g. the bare arm)
                            mask = mask_for(seg, cfg["objects"][name])
                            if case["patch"] == "plain" and name == "patient_arm":
                                patch = mask_for(seg, "/World/Custom/patch")
                                mask = mask | patch if mask is not None and patch is not None else mask
                            px = int(mask.sum()) if mask is not None else 0
                            metrics[name] = {"pixels": px, "readable": px >= thresholds["min_object_pixels"]}
                        leaks = {}                                     # raw measurements; the audit applies the
                        for name in varying:                           # leak thresholds (config readability.leak_*)
                            if name in spec["reads"]:
                                continue
                            m = measure(frames[name], texts[name], cam, mask_for(seg, prim_of(name)))
                            if m["visible_fraction"] > 0:
                                leaks[name] = m
                        cache[key] = {"image": out, "readability": metrics, "leaks": leaks}
                        written += 1
                    records.append({"robot": agent, "view": view, "image": str(out.relative_to(args.out)),
                                    "render_key": key, "readability": metrics, "leaks": leaks})
            (case_dir / "views.json").write_text(json.dumps({"case": case["name"], "decision": case["decision"],
                                                             "views": records}, indent=1))
            contact_sheet([(f"{x['robot']} {x['view']}", args.out / x["image"]) for x in records],
                          case_dir / "contact_sheet.png", cols=8, thumb=(320, 240))
            bad = [f"{x['robot']}:{x['view']}:{n}" for x in records for n, m in x["readability"].items() if not m["readable"]]
            leaked = [f"{x['robot']}:{x['view']}:{n}" for x in records for n, m in x["leaks"].items() if is_leak(m, thresholds)]
            print(f"[case] {case['name']}: {len(records)} views in {time.time() - tc:.0f}s; "
                  f"{len(bad)} panel readings below threshold; {len(leaked)} leaks {leaked if leaked else ''}", flush=True)
        (args.out / "render_manifest.json").write_text(json.dumps({
            "scene_id": cfg["scene_id"],
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "cases_sha256": hashlib.sha256(args.cases_file.read_bytes()).hexdigest(),
            "cases": [c["name"] for c in cases], "robots": agents, "unique_renders": written}, indent=1))
        print(f"[done] {written} unique renders for {len(cases)} cases in {time.time() - t0:.0f}s -> {args.out}", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        failed = True
    if failed:                           # close() ends the process with exit code 0, so leave before it and run.sh stops
        os._exit(1)
    sim_app.close()                      # ends the process


if __name__ == "__main__":
    main()
