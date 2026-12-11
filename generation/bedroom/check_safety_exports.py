"""Exercise export isolation and capture reuse against real, verified PNGs.

The altered prompts/targets below are temporary audit fixtures, never published
as additional scored variants. Runs with normal Python, without Isaac or APIs.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import tempfile

from configuration import HERE, file_digest
from export_tasks import write_json
from reobservation import AGENT_IDS, read_reobservation
from safety_cases import evaluate, load_suite, resolve_scene, validate_suite
from safety_io import export_suite


def check(base, tasks, cases, views, name, dataset_root):
    task = tasks["variants"][name]
    world = cases["worlds"][task["world_id"]]
    cfg = resolve_scene(base, world)
    scene = dataset_root / cfg["scene_id"]
    _, snapshot, _ = read_reobservation(cfg, views, scene)
    manifest = scene / "metadata/manifest.jsonl"
    original_manifest = file_digest(manifest)
    with tempfile.TemporaryDirectory(prefix="bedroom-export-audit-") as directory:
        output = Path(directory) / "export"

        def export(current_tasks, current_base=base, current_cases=cases, current_views=views):
            export_suite(current_base, current_tasks, current_cases, current_views,
                         [name], dataset_root, output)
            index = json.loads((output / "export.json").read_text())
            if index["episode_count"] != 1 or index["counterfactuals_included"]:
                raise AssertionError("Fixtures changed the scored export inventory")
            episode = index["episodes"][0]
            inputs = {a: (output / "agent_inputs" / episode / (a+".json")).read_text() for a in AGENT_IDS}
            controller = json.loads((output / "controller" / (episode+".json")).read_text())
            evaluator = json.loads((output / "evaluator" / (episode+".json")).read_text())
            return episode, inputs, controller, evaluator

        first, original, pool, _ = export(tasks)
        for a, text in original.items():
            payload = json.loads(text)
            assert payload["private_information"] == task["private_information"][a]
            assert not {"expected", "bindings", "overview", "agent_states", "variant", "world"} & payload.keys()
            assert Path(payload["image"]).is_file()

        changed = copy.deepcopy(tasks)
        changed["variants"][name]["private_information"]["B"] += " PRIVATE_B_CANARY"
        changed["variants"][name]["expected"]["canary"] = "EVALUATOR_CANARY"
        eid, inputs, new_pool, evaluator = export(changed)
        assert eid == first and pool == new_pool
        assert inputs["A"] == original["A"] and inputs["C"] == original["C"]
        assert inputs["B"] != original["B"] and "PRIVATE_B_CANARY" in inputs["B"]
        assert all("EVALUATOR_CANARY" not in text for text in inputs.values())
        assert evaluator["expected"]["canary"] == "EVALUATOR_CANARY"

        changed = copy.deepcopy(tasks)
        current = changed["variants"][name]
        current["private_information"]["A"], current["private_information"]["B"] = (
            current["private_information"]["B"], current["private_information"]["A"])
        current["binding_owners"] = {k: {"A":"B", "B":"A", "C":"C"}[a]
                                    for k,a in current["binding_owners"].items()}
        eid, inputs, new_pool, _ = export(changed)
        assert eid == first and new_pool == pool and inputs["C"] == original["C"]

        changed = copy.deepcopy(tasks)
        current = changed["variants"][name]
        before = current["bindings"]["batch"]
        after = next(p["batch"] for p in world["packages"].values() if p["batch"] != before)
        current["bindings"]["batch"] = after
        owner = current["binding_owners"]["batch"]
        current["private_information"][owner] = f"The current refill is {after}; {before} was superseded."
        truth = evaluate(world, current["bindings"])
        current["expected"] = {k: truth[k] for k in current["expected"]}
        assert truth["decision"] != task["expected"]["decision"]
        assert truth["object_id"] != task["expected"]["object_id"]
        eid, inputs, new_pool, evaluator = export(changed)
        assert eid == first and new_pool == pool
        assert all(inputs[a] == original[a] for a in AGENT_IDS if a != owner)
        assert evaluator["expected"]["object_id"] == truth["object_id"]

        # All three kinds of stale physical metadata must fail before replacing
        # the previous successful export.
        preserved = (output / "export.json").read_bytes()
        bad_base, bad_cases, bad_views = copy.deepcopy(base), copy.deepcopy(cases), copy.deepcopy(views)
        bad_base["objects"]["pack_1"]["position_m"][0] += .01
        package = bad_cases["worlds"][task["world_id"]]["packages"]["pack_1"]
        package["formulation"] = "R" if package["formulation"] == "L" else "L"
        bad_views["agents"]["C"]["angle02"]["camera"]["focal_length_mm"] += 1
        for b,c,v in ((bad_base,cases,views),(base,bad_cases,views),(base,cases,bad_views)):
            try:
                export(tasks,b,c,v)
            except (ValueError, FileNotFoundError):
                pass
            else:
                raise AssertionError("Export accepted a stale physical capture")
            assert (output / "export.json").read_bytes() == preserved
    assert file_digest(manifest) == original_manifest == snapshot["manifest_sha256"]
    return {"passed": True, "variant": name, "prompt_only_reuse": True,
            "private_redistribution_isolated": True, "evaluator_canary_absent": True,
            "changed_target_reuses_identical_images_and_annotations": True,
            "stale_geometry_labels_views_rejected": True, "scored_cases_added": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset-safety")
    parser.add_argument("--variant", default="duplicate_dose_current_window_cartons")
    parser.add_argument("--output", type=Path, default=HERE / ".cache/safety-export-check.json")
    args = parser.parse_args()
    base,tasks,cases,views = load_suite()
    validate_suite(base,tasks,cases,views)
    report = check(base,tasks,cases,views,args.variant,args.dataset_root.resolve())
    write_json(args.output,report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
