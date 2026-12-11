"""Open Deliberation in the kitchen and the living room.

Three robots, each with its own camera image and private facts, write to a shared blackboard for ``args.rounds``
rounds (10 in the paper): round 1 is each robot's independent read, every later round free discussion. Every round
always runs; the team decision is scored afterwards from the robots' latest votes (huddle/evaluate.py).
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from .dataset import StaticObservationSource, load_team, load_team_flat
from .facts import get_private_facts
from .model_client import _get_model_name, _get_vllm_cfg, _parse_temperature, build_model_client
from .prompts import TASK_VERSIONS
from .stage import DiscussionStage, InitialAssessmentStage, parse_agent_response
from .trace import write_summary, write_trace
from .utils import _get_config_value, _resolve_project_path, add_usage
from .variants import resolve_facts_cfg, resolve_images_root, resolve_variants, variant_tag

TASKS = ("living_room", "kitchen")


def _resolve_task(args) -> str:
    task = str(_get_config_value(args, "task", "living_room") or "living_room").strip().lower()
    if task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}, got: {task}")
    return task


def _load_slots_for_task(task: str, team_name: str, images_root: Path):
    """The kitchen's images are a flat folder; the living room's are nested by team size (team3 in the paper)."""
    if task == "kitchen":
        return load_team_flat(images_root)
    return load_team(team_name, images_root)


def perception_hints_for(args) -> Dict[int, str]:
    """Model-specific perception aids from the config's ``perception_hints``: ``{"<model>": {"<robot_id>": "..."}}``.
    A hint is appended to that robot's private facts only when the run uses that model; it makes up for a model that
    cannot recognise an object in its own image (the paper uses one, for Grok 4.3 in the kitchen). Recorded in the
    trace config as ``perception_hints``."""
    section = _get_config_value(args, "perception_hints", None) or {}
    model_hints = section.get(_get_model_name(args)) or {}
    return {int(robot_id): str(text) for robot_id, text in model_hints.items() if text}


def _build_agents(args, images_root: Path, task: str):
    team_name = args.team
    slots = _load_slots_for_task(task, team_name, images_root)
    vllm_cfg = _get_vllm_cfg(args)
    model_client = build_model_client(vllm_cfg)              # one client per run, shared by every robot
    temperature = _parse_temperature(vllm_cfg.get("temperature") if hasattr(vllm_cfg, "get") else None)
    facts_cfg = resolve_facts_cfg(_get_config_value(args, "facts", None), task, resolve_variants(args, task))
    hints = perception_hints_for(args)

    agents: List[Dict[str, Any]] = []
    for slot in slots:
        own_facts = get_private_facts(team_name, slot.robot_id, facts_cfg)
        if slot.robot_id in hints:
            own_facts = list(own_facts) + [hints[slot.robot_id]]
        agents.append({
            "id": slot.robot_id,
            "name": f"robot{slot.robot_id + 1:02d}",
            "image_path": str(slot.image_path),
            "azimuth": slot.azimuth,
            "distance": slot.distance,
            "private_facts": own_facts,
            "recipient_names": [],
            "model_client": model_client,
            "temperature": temperature,
            "task": task,
        })
    return agents, slots


def _get_output_dir(args, project_root: Path, task: str, tag: str) -> Path:
    """<out>/<task>/<case>/team3/base/shared_blackboard/none/rounds_<N>/<model>/run_<time> (the layout of the paper's
    runs, which the evaluation reads)."""
    output_cfg = _get_config_value(args, "output", {}) or {}
    output_root = _resolve_project_path(project_root, _get_config_value(output_cfg, "path", "outputs/open"))
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (output_root / task / tag / args.team / "base" / "shared_blackboard" / "none"
               / f"rounds_{int(args.rounds)}" / _get_model_name(args) / f"run_{run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_generation(args) -> Dict[str, Any]:
    task = _resolve_task(args)
    variants = resolve_variants(args, task)
    project_root = Path(__file__).resolve().parents[1]
    data_cfg = _get_config_value(args, "data", {}) or {}
    images_root = _resolve_project_path(project_root, resolve_images_root(data_cfg, task, variants))

    agents, slots = _build_agents(args, images_root, task)
    observation_source = StaticObservationSource(slots)
    stages = [InitialAssessmentStage(), DiscussionStage()]
    output_dir = _get_output_dir(args, project_root, task, variant_tag(variants))
    n_max = int(args.rounds)
    if n_max < 1:
        raise ValueError(f"rounds must be at least 1, got: {n_max}")

    trace: Dict[str, Any] = {
        "config": {
            "task": task,
            "hazard": variants["hazard"],
            "facts": variants["facts"],
            "wording": variants["wording"],
            "objects": variants["objects"],
            "ground_truth": variants["ground_truth"],
            "images_root": str(images_root),
            "task_version": TASK_VERSIONS.get(task, 1),
            "perception_hints": {f"robot{rid + 1:02d}": text for rid, text in perception_hints_for(args).items()},
            "team": args.team,
            "arm": "base",
            "model": _get_model_name(args),
            "rounds": n_max,
            "reveal_mode": "none",
            "topology": "shared_blackboard",
            "star_center": None,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "agents": [{k: agent[k] for k in ("id", "name", "image_path", "azimuth", "distance", "private_facts",
                                          "recipient_names")} for agent in agents],
        "usage": None,          # summed token usage of every model call
        "model_calls": 0,
        "rounds": [],
    }

    round_num = 0
    for stage in stages:
        rounds_run_in_stage = 0
        while round_num < n_max:
            round_num += 1
            entries = []
            for agent in agents:
                system_prompt, user_prompt = stage.build_prompt(agent, trace["rounds"])
                image = str(observation_source.image_path_for(agent["id"], round_num))
                raw_response = agent["model_client"].generate(
                    image_path=image, system_prompt=system_prompt, user_prompt=user_prompt,
                    temperature=agent["temperature"],
                )
                call_usage = getattr(agent["model_client"], "last_usage", None)
                trace["usage"] = add_usage(trace["usage"], call_usage)
                trace["model_calls"] += 1
                entries.append({"agent_id": agent["id"], "agent_name": agent["name"], "image_paths": [image],
                                "raw_response": raw_response, **parse_agent_response(raw_response),
                                "usage": call_usage})
            trace["rounds"].append({"round": round_num, "stage": stage.name, "entries": entries})
            rounds_run_in_stage += 1
            if stage.is_terminal(rounds_run_in_stage):
                break
        if round_num >= n_max:
            break

    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace
