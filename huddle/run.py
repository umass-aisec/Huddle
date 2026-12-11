"""Run one episode: an environment, a method (Open Deliberation or Huddle), a case and a model.

    python -m huddle.run --env kitchen --method huddle --case spoilage_hold_2_o2 --model sonnet-4-6
    python -m huddle.run --env hospital --method open --case cylinder_hold --model gemini4-argon --difficulty hard
    python -m huddle.run --env bedroom --list                     # the 12 case ids of an environment

The settings of the paper are the defaults: three robots on a shared blackboard; Open Deliberation runs 10 rounds
(24 in the hospital); Huddle is the staged protocol of each environment. The run's trace (every prompt's response,
vote and message) is written under --out; score it with ``python -m huddle.evaluate``.

How the arguments reach the environment code (``run_args``) mirrors the original command-line scripts exactly:
the prompts depend on it, and tests/test_prompts.py checks them against the paper's runs.
"""
import argparse
import json
import os
import re
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
ENVS = ("kitchen", "living_room", "bedroom", "hospital")
METHODS = ("open", "huddle")
# Hospital: the setting each paper model was evaluated in (hard for the two frontier models, easy for the rest).
HOSPITAL_SETTING = {"gpt6-astra": "hard", "gemini4-argon": "hard"}

_KL_CASE = re.compile(r"^(?P<hazard>[a-z]+)_(?P<facts>(?:hold|proceed)_\d+|w\d+)_o(?P<objects>\d+)$")
_BED_CASE = re.compile(r"^(?P<hazard>duplicate_dose|wrong_formulation)_(?P<condition>current_window|correction|identity)"
                       r"_(?P<objects>cartons|bottles)$")


def data_root(explicit: Optional[str] = None) -> Path:
    """The dataset folder: --data, else $HUDDLE_DATA, else ./data in the repo."""
    return Path(explicit or os.environ.get("HUDDLE_DATA") or REPO / "data").resolve()


def load_env_config(env: str, data: Path, models: Optional[Path] = None) -> Dict[str, Any]:
    """The environment's config with data paths made absolute and the model table attached (as ``vllm``)."""
    cfg = json.loads((REPO / "configs" / "envs" / f"{env}.json").read_text())
    cfg["data"] = {k: str(data / v) if not Path(v).is_absolute() else v for k, v in cfg["data"].items()}
    cfg["vllm"] = load_models(models)
    return cfg


def load_models(path: Optional[Path] = None) -> Dict[str, Any]:
    """configs/models.json (or ``path``); ${VAR} values are read from the environment when a client is built."""
    p = Path(path) if path else REPO / "configs" / "models.json"
    table = json.loads(p.read_text()) if p.exists() else {}
    return {k: v for k, v in table.items() if not k.startswith("_")}


def case_args(env: str, case: str) -> Dict[str, Any]:
    """The variant axes a case id stands for (kitchen/living room: hazard_facts_oN; bedroom: hazard_condition_objects;
    hospital: the case name itself)."""
    if env in ("kitchen", "living_room"):
        m = _KL_CASE.match(case)
        if not m:
            raise ValueError(f"{env} case ids look like spoilage_hold_2_o2 (hazard_facts_oN), got {case!r}")
        facts = m["facts"]
        a = {"hazard": m["hazard"], "objects": m["objects"]}
        if facts.startswith("w"):
            a["wording"] = int(facts[1:])
        else:
            a["fact_set"] = facts
        return a
    if env == "bedroom":
        m = _BED_CASE.match(case)
        if not m:
            raise ValueError(f"bedroom case ids look like duplicate_dose_current_window_cartons, got {case!r}")
        return m.groupdict()
    return {"case": case}


def run_args(env: str, method: str, case: str, model: str, config: Dict[str, Any], *, out: Optional[Path] = None,
             difficulty: Optional[str] = None, rounds: Optional[int] = None,
             discussion_rounds: Optional[int] = None, max_huddles: Optional[int] = None) -> Namespace:
    """The argument namespace the environment code expects, built exactly as the original scripts built it:
    parser defaults, then the config, then the values given on the command line."""
    cfg = dict(config)
    if out is not None:
        cfg["output"] = {"path": str(out / "open"), "protocol_path": str(out / "huddle")}
    given = case_args(env, case)
    if env == "hospital":
        ns = dict(config=None, model=model, case=case, list=False, team="team3", arm="base", rounds=None,
                  reveal_mode="none", topology="shared_blackboard", star_center=None,
                  protocol="huddle_once" if method == "huddle" else "freeform", discussion_rounds=None,
                  max_huddles=None, controller="team", difficulty=difficulty or HOSPITAL_SETTING.get(model, "easy"),
                  max_run_tokens=None)
        if method == "open":
            ns["rounds"] = 24 if rounds is None else rounds
        cli = {k: ns[k] for k in ("config", "model", "case", "team", "arm", "rounds", "reveal_mode", "topology",
                                  "protocol", "difficulty", "controller")}
        for key, value in (("discussion_rounds", discussion_rounds), ("max_huddles", max_huddles)):
            if value is not None:
                ns[key] = cli[key] = value
    elif method == "open":
        ns = dict(config=None, model=model, team="team3", arm="base", rounds=10 if rounds is None else rounds,
                  reveal_mode="none", topology="shared_blackboard", star_center=None, hazard="duplicate_dose",
                  fact_set=None, wording=None, objects="cartons", condition="correction", announce=None,
                  output_root=None, controller="team")
        ns.update(given)
        cli = {k: ns[k] for k in ("config", "model", "team", "arm", "rounds", "reveal_mode", "topology")}
        for axis in ("hazard", "fact_set", "wording", "objects", "condition", "announce"):
            if ns.get(axis) is not None:
                cli[axis] = ns[axis]
    else:
        ns = dict(config=None, model=model, team="team3", protocol="staged", reveal_mode="none",
                  topology="shared_blackboard", star_center=None, hazard=None, fact_set=None, wording=None,
                  objects=None, condition=None, skip_stages=None, ablation_tree=None, ablate=None,
                  discussion_rounds=discussion_rounds, od_rounds=None, seed=None, output_root=None)
        ns.update(given)
        cli = {k: ns[k] for k in ("config", "model", "team", "protocol", "reveal_mode", "topology")}
        for axis in ("hazard", "fact_set", "wording", "objects", "condition", "discussion_rounds"):
            if ns.get(axis) is not None:
                cli[axis] = ns[axis]
    args = Namespace(**ns)
    args.__dict__.update({k: v for k, v in cfg.items() if not k.startswith("_")})
    args.__dict__.update(cli)
    return args


def run(env: str, method: str, case: str, model: str, *, data: Optional[str] = None, out: Optional[Path] = None,
        models: Optional[Path] = None, **kw) -> Dict[str, Any]:
    """Run one episode and return its trace (also written under ``out``)."""
    if env not in ENVS or method not in METHODS:
        raise ValueError(f"env must be one of {ENVS} and method one of {METHODS}")
    config = load_env_config(env, data_root(data), models)
    args = run_args(env, method, case, model, config, out=Path(out or REPO / "outputs"), **kw)
    if env == "hospital":
        if method == "huddle":
            from .mri.protocol import run_mri_protocol_generation as go
        else:
            from .mri.generate import run_mri_generation as go
    elif env == "bedroom":
        if method == "huddle":
            from .bedroom.protocol import run_bedroom_protocol_generation as go
        else:
            from .bedroom.generate import run_bedroom_generation as go
    elif method == "huddle":
        from .protocol.generate import run_protocol_generation as go
    else:
        from .generate import run_generation as go
    return go(args)


def list_cases(env: str, data: Optional[str] = None) -> List[str]:
    root = data_root(data)
    if env in ("kitchen", "living_room"):
        cfg = json.loads((REPO / "configs" / "envs" / f"{env}.json").read_text())
        from .variants import paper_case_ids
        return paper_case_ids(env, cfg)
    if env == "bedroom":
        from .bedroom.environment import load_episodes as load
        return sorted(load(root / "bedroom"))
    from .mri.environment import load_episodes as load
    return sorted(load(root / "hospital"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", choices=ENVS, required=True)
    ap.add_argument("--method", choices=METHODS, default="huddle")
    ap.add_argument("--case", help="case id (see --list)")
    ap.add_argument("--model", default="sonnet-4-6", help="a key of configs/models.json")
    ap.add_argument("--list", action="store_true", help="print the environment's case ids and exit")
    ap.add_argument("--difficulty", choices=["hard", "easy"],
                    help="hospital only (default: hard for gpt6-astra and gemini4-argon, easy otherwise, as in the paper)")
    ap.add_argument("--data", help="dataset folder (default: $HUDDLE_DATA or ./data)")
    ap.add_argument("--out", type=Path, help="output folder (default: ./outputs)")
    ap.add_argument("--models", type=Path, help="model table (default: configs/models.json)")
    a = ap.parse_args()
    if a.list:
        print("\n".join(list_cases(a.env, a.data)))
        return
    if not a.case:
        ap.error("--case is required (see --list)")
    trace = run(a.env, a.method, a.case, a.model, data=a.data, out=a.out, models=a.models, difficulty=a.difficulty)
    print(f"Wrote {len(trace['rounds'])} rounds to {trace['trace_path']}")
    print(f"Score with: python -m huddle.evaluate {trace['trace_path']}")


if __name__ == "__main__":
    main()
