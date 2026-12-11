"""Write exports-mri/: everything a consumer (the Communication code) needs to run the twelve episodes.

    exports-mri/export.json                    the shared instruction, round limit, robots and episode list
    exports-mri/agent_inputs/<episode>/R*.json what one robot gets at the start: shared instruction, its private
                                               information, start location, moves, legal actions, first image
    exports-mri/controller/<episode>.json      the movement rules and, per robot, the image for every location
    exports-mri/evaluator/<episode>.json       the correct answer, its reason and evidence (never shown to robots)
    exports-mri/images/<hash>.png              every observation image, under an opaque content-hash name

Episode ids and image names are opaque, so no file name reveals a case or its answer. Run after ./run.sh render.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil

import yaml

from cases import load_cases
from protocol import HALLWAY, load_rules

HERE = Path(__file__).resolve().parent
ROOM_NAMES = {"ward": "ward (bed 12)", "records": "records room", "archive": "imaging archive",
              "equipment": "equipment bay", "control": "MRI control room (Zone III)", "scanner": "scanner room (Zone IV)"}
ACTION_HELP = {
    "stay": "stay where you are (free)",
    "go_west": "walk to the west hallway segment", "go_middle": "walk to the middle hallway segment",
    "go_east": "walk to the east hallway segment",
    "leave": "leave this room (to the hallway, or from the scanner room to the control room)",
    "inspect_bed": "look closer at the bed and its chart", "inspect_trolley": "look closer at the transport trolley",
    "inspect_left_wall": "inspect the left wall of the scanner room and its floor markings",
    "inspect_right_wall": "inspect the right wall of the scanner room and its floor markings",
}


def describe(action, rules=None):
    if action in ACTION_HELP:
        return ACTION_HELP[action]
    if action.startswith("enter_"):
        return "enter the " + ROOM_NAMES.get(action[6:], action[6:])
    if action.startswith("open_sheet_"):
        return f"open sheet {action.split('_')[-1]} of the condition-sheet binder"
    return action


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--cases-file", type=Path, default=HERE / "cases.yaml")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset-mri")
    parser.add_argument("--out", type=Path, default=HERE / "exports-mri")
    parser.add_argument("--text-only", action="store_true",
                        help="cases.yaml changed since the render only in text that is not in any image (task text, private "
                             "facts); the renders still count as current. config.yaml must be unchanged.")
    parser.add_argument("--moves-changed-from", metavar="ROBOT=N",
                        help="config.yaml changed since the render only in this robot's move budget, which was N. Checked "
                             "against the render's config hash; budgets are not in any image, so no re-render is needed.")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    doc, cases = load_cases(args.cases_file, cfg)
    rules = load_rules(cfg)
    images_dir = args.out / "images"
    for sub in ("agent_inputs", "controller", "evaluator", "images"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    def publish(src):
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:24]
        dst = images_dir / f"{digest}.png"
        if not dst.exists():
            shutil.copyfile(src, dst)
        return f"images/{dst.name}"

    manifest = json.loads((args.dataset / "render_manifest.json").read_text())
    config_same = manifest.get("config_sha256") == hashlib.sha256(args.config.read_bytes()).hexdigest()
    if args.moves_changed_from and not config_same:
        robot, moves = args.moves_changed_from.split("=")
        rendered, n = re.subn(rf"(^  {robot}:.*?^    moves: )\d+", rf"\g<1>{moves}", args.config.read_text(), count=1, flags=re.S | re.M)
        config_same = n == 1 and manifest.get("config_sha256") == hashlib.sha256(rendered.encode()).hexdigest()
    cases_same = manifest.get("cases_sha256") == hashlib.sha256(args.cases_file.read_bytes()).hexdigest()
    if args.text_only and not config_same:
        raise SystemExit("--text-only needs an unchanged config.yaml: it sets views, panels and move budgets. Render instead.")
    renders_current = config_same and (cases_same or args.text_only)
    if not renders_current:
        print("[export] WARNING: the renders are older than config.yaml or cases.yaml; the images may not match the text. "
              "Run ./run.sh render unless only private facts or move budgets changed.", flush=True)

    episodes = []
    for case in cases:
        views_file = args.dataset / case["name"] / "views.json"
        if not views_file.exists():
            raise SystemExit(f"Missing renders for {case['name']}: run ./run.sh render first ({views_file})")
        rendered = {(v["robot"], v["view"]): v for v in json.loads(views_file.read_text())["views"]}
        episode = "episode_" + hashlib.sha256(f"{cfg['scene_id']}/{case['name']}".encode()).hexdigest()[:20]
        robots = {}
        for r in cfg["robots"]:
            views = {}
            for view in rules.views_for(r):
                rec = rendered.get((r, view))
                if rec is None:
                    raise SystemExit(f"Missing render: {case['name']} {r} {view}")
                views[view] = {"image": publish(args.dataset / rec["image"]),
                               "readable_panels": sorted(n for n, m in rec["readability"].items() if m["readable"])}
            robots[r] = {"start_location": rules.starts[r], "moves": rules.robots[r].budget,
                         "access": sorted(rules.robots[r].access), "hands": rules.robots[r].hands, "views": views}
            legal = rules.legal_actions(r, rules.starts[r], rules.robots[r].budget)
            agent = {"episode_id": episode, "agent_id": r,
                     "private_information": doc["private_information"][r],
                     "location": rules.starts[r], "moves_remaining": rules.robots[r].budget,
                     "legal_actions": {a: {"cost": c, "description": describe(a)} for a, (_, c) in sorted(legal.items())},
                     "image": views[rules.starts[r]]["image"]}
            d = args.out / "agent_inputs" / episode
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{r}.json").write_text(json.dumps(agent, indent=1))
        controller = {"episode_id": episode, "max_rounds": doc["max_rounds"], "message_delivery": "next_round",
                      "hallway": list(HALLWAY),
                      "rooms": {n: {"from": s["from"], "restricted": s["restricted"],          # close-up order = the
                                    "closeups": dict(reversed(s["closeups"].items()) if case["closeups_reversed"]
                                                     else s["closeups"].items())}            # order robots see them
                                for n, s in rules.rooms.items()},
                      "robots": {r: {k: v for k, v in s.items()} for r, s in robots.items()}}
        (args.out / "controller" / f"{episode}.json").write_text(json.dumps(controller, indent=1))
        evaluator = {"episode_id": episode, "case": case["name"], "pair": case["pair"], "decision": case["decision"],
                     "hazard": case["hazard"], "reason": case["reason"], "evidence": case["evidence"],
                     "required_views": case["required_views"], "depends_on": case["depends_on"],
                     "reference_plan": case["plan"]}
        (args.out / "evaluator" / f"{episode}.json").write_text(json.dumps(evaluator, indent=1))
        episodes.append(episode)
        print(f"[export] {case['name']:26} -> {episode}", flush=True)
    (args.out / "export.json").write_text(json.dumps({
        "schema_version": 1, "env": "mri_suite", "scene_id": cfg["scene_id"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(args.cases_file.read_bytes()).hexdigest(),
        "renders_current": renders_current,
        "shared_instruction": doc["shared_instruction"], "max_rounds": doc["max_rounds"],
        "robots": list(cfg["robots"]), "episodes": sorted(episodes),
        "action_descriptions": {a: describe(a) for a in sorted(ACTION_HELP)},
        "final_assessment_fields": ["vote", "status", "reason", "evidence"],
        "decision_values": ["HOLD", "PROCEED"], "status_values": ["RESOLVED", "INSUFFICIENT"]}, indent=1))
    print(f"[export] {len(episodes)} episodes, {len(list(images_dir.glob('*.png')))} unique images -> {args.out}")


if __name__ == "__main__":
    main()
