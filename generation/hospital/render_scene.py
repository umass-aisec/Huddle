"""Render the Env4 scene check: overviews, one view per room/hallway position, and each robot's own camera view.

    ./run.sh check                    # all views into dataset-scene_check/
    ./run.sh check --views ward control_r2   # only some views

Needs Isaac Sim 5.1 on an RT-core GPU (L40S). Outputs PNGs plus contact_sheet.png; no case information is used.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import yaml

HERE = Path(__file__).resolve().parent


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("schema_version") != 1:
        raise ValueError("Unsupported config schema_version")
    for name in ("layout", "props", "robots", "render", "check_views"):
        if name not in cfg:
            raise ValueError(f"config is missing '{name}'")
    return cfg


def capture(sim_app, cam_path, size, steps, subframes):
    import omni.replicator.core as rep
    product = rep.create.render_product(cam_path, size)
    anno = rep.AnnotatorRegistry.get_annotator("rgb")
    anno.attach([product])
    for _ in range(steps):
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)
        sim_app.update()
    rgb = anno.get_data()
    anno.detach()
    product.destroy()
    if rgb is None or getattr(rgb, "ndim", 0) != 3:
        raise RuntimeError(f"No RGB image from {cam_path}")
    return rgb[:, :, :3]


def contact_sheet(images, out, cols=4, thumb=(512, 384)):
    from PIL import Image, ImageDraw, ImageFont
    from primitives import FONT
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb[0], rows * (thumb[1] + 34)), "white")
    font = ImageFont.truetype(str(FONT), 22)
    draw = ImageDraw.Draw(sheet)
    for i, (name, path) in enumerate(images):
        im = Image.open(path).convert("RGB")
        im.thumbnail(thumb)
        x, y = (i % cols) * thumb[0], (i // cols) * (thumb[1] + 34)
        sheet.paste(im, (x + (thumb[0] - im.width) // 2, y + 34))
        draw.text((x + 8, y + 5), name, font=font, fill="black")
    sheet.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--out", type=Path, default=HERE / "dataset-scene_check")
    parser.add_argument("--views", nargs="*", help="only these views (names from check_views, or start_R1/R2/R3)")
    parser.add_argument("--case", help="show this case's documents (from cases.yaml) instead of placeholders")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    t0 = time.time()
    from isaacsim import SimulationApp
    r = cfg["render"]
    sim_app = SimulationApp({"headless": True, "width": r["width"], "height": r["height"], "renderer": "RayTracedLighting"})
    try:
        from primitives import camera
        from robot_builder import camera_eye, forward_target
        from isaac_scene import init_scene
        from scene_builder import set_panel_lines, set_patch
        from PIL import Image
        stage, props, robots = init_scene(sim_app, cfg)
        if args.case:                                     # show one case's documents instead of the placeholders
            from cases import load_cases, panel_texts
            _, cases = load_cases(HERE / "cases.yaml", cfg)
            case = next(c for c in cases if c["name"] == args.case)
            for name, lines in panel_texts(case, "equipment").items():
                set_panel_lines(stage, cfg, name, lines)
            set_patch(stage, case["patch"] == "plain")
        print(f"[scene] built in {time.time() - t0:.0f}s: {len(props)} props, {len(robots)} robots", flush=True)

        views = dict(cfg["check_views"])
        for agent, info in robots.items():               # each robot's own camera, looking ahead from its start
            eye = camera_eye(stage, info).tolist()
            low = cfg["robots"][agent]["camera"].get("height_m", 1.2) < 0.8
            views[f"start_{agent}"] = {"eye": eye, "focal": 14,
                                       "target": forward_target(stage, info, cfg["robots"][agent]["yaw_deg"], 3.0,
                                                                0.35 if low else 1.0)}
        if args.views:
            views = {k: v for k, v in views.items() if k in args.views}
        done, first = [], True
        for name, v in views.items():
            t1 = time.time()
            camera(stage, "/World/CheckCam", {**r, "width": v.get("width", r["width"]), "height": v.get("height", r["height"])},
                   v["focal"], v["eye"], v["target"])
            steps = r["warmup_steps"] if first else r["per_view_steps"]
            rgb = capture(sim_app, "/World/CheckCam", (v.get("width", r["width"]), v.get("height", r["height"])),
                          steps, r["rt_subframes"])
            first = False
            path = args.out / f"{name}.png"
            Image.fromarray(rgb).save(path)
            done.append((name, path))
            print(f"[view] {name}: {time.time() - t1:.0f}s", flush=True)
        contact_sheet(done, args.out / "contact_sheet.png")
        (args.out / "scene_check.json").write_text(json.dumps(
            {"scene_id": cfg["scene_id"], "props": props, "views": {k: v for k, v in views.items()},
             "robots": {a: {k: i[k] for k in ("prim_path", "camera_path", "height_m")} for a, i in robots.items()}},
            indent=1, default=float))
        print(f"[done] {len(done)} views in {time.time() - t0:.0f}s -> {args.out}", flush=True)
    except BaseException:
        # SimulationApp.close() ends the process without unwinding, so report the error before closing.
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        failed = True
    else:
        failed = False
    if failed:                           # close() ends the process with exit code 0, so leave before it
        os._exit(1)
    sim_app.close()


if __name__ == "__main__":
    main()
