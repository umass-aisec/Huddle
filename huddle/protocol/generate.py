"""Huddle in the kitchen and the living room.

    S1 Grounding     grounding_ask, grounding_answer                   2 rounds, no vote
    S2 Share         info_sharing_facts, info_sharing_observations      2 rounds, no vote
    S3 Assess        assessment                                         1 round, first vote
    S4 Discuss       discussion                                         3 rounds
    S5 Challenge     challenge (everyone), challenge_ack (HOLD minority only, if one persists)

Every robot sees the shared blackboard. The team decision after S4 is "Huddle"; after S5, with the safeguard rule
(a HOLD that persists through challenge_ack stops the team), it is "Huddle + Safeguard" (huddle/evaluate.py).
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..dataset import StaticObservationSource
from ..generate import _build_agents, _resolve_task, perception_hints_for
from ..model_client import _get_model_name
from ..prompts import TASK_VERSIONS
from ..trace import write_trace
from ..utils import _get_config_value, _resolve_project_path, add_usage
from ..variants import resolve_images_root, resolve_variants, variant_tag
from .prompts import (AssessmentStage, GroundingAnswerStage, GroundingAskStage, InfoSharingFactsStage,
                      InfoSharingObservationsStage)
from .stage import ChallengeAckStage, ChallengeStage, DiscussionAdapterStage
from .trace_summary import write_protocol_summary

# Rounds that carry a vote. S4 and S5 see these as the blackboard; S1/S2 reach them through the recap.
VOTE_BEARING_STAGES = {"assessment", "discussion", "challenge", "challenge_ack"}
PROTOCOL = "staged"
DISCUSSION_ROUNDS = 3
PARSE_RETRIES = 2            # a reply with no parseable JSON is asked again this many times
# Recorded in every trace; bump it when a stage's prompts change. The paper's runs are version 5.
PROTOCOL_VERSION = 5


def _get_protocol_output_dir(args, project_root: Path, task: str, tag: str, protocol: str) -> Path:
    """<out>/<task>/<case>/team3/<protocol>/shared_blackboard/none/<model>/run_<time> (the paper's layout)."""
    output_cfg = _get_config_value(args, "output", {}) or {}
    output_root = _resolve_project_path(project_root, _get_config_value(output_cfg, "protocol_path", "outputs/huddle"))
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (output_root / task / tag / args.team / protocol / "shared_blackboard" / "none"
               / _get_model_name(args) / f"run_{run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _hold_minority(votes: List[str]) -> bool:
    """True iff HOLD is a strict minority: at least one HOLD and fewer HOLD than PROCEED votes."""
    hold = sum(1 for vote in votes if vote == "HOLD")
    proceed = sum(1 for vote in votes if vote == "PROCEED")
    return 0 < hold < proceed


def run_protocol_generation(args) -> Dict[str, Any]:
    task = _resolve_task(args)
    variants = resolve_variants(args, task)
    project_root = Path(__file__).resolve().parents[2]
    data_cfg = _get_config_value(args, "data", {}) or {}
    images_root = _resolve_project_path(project_root, resolve_images_root(data_cfg, task, variants))

    agents, slots = _build_agents(args, images_root, task)
    observation_source = StaticObservationSource(slots)
    output_dir = _get_protocol_output_dir(args, project_root, task, variant_tag(variants), PROTOCOL)

    trace: Dict[str, Any] = {
        "config": {
            "task": task,
            "protocol": PROTOCOL,
            "protocol_version": PROTOCOL_VERSION,
            "skip_stages": [],
            "hazard": variants["hazard"],
            "facts": variants["facts"],
            "wording": variants["wording"],
            "objects": variants["objects"],
            "ground_truth": variants["ground_truth"],
            "images_root": str(images_root),
            "task_version": TASK_VERSIONS.get(task, 1),
            "perception_hints": {f"robot{rid + 1:02d}": text for rid, text in perception_hints_for(args).items()},
            "team": args.team,
            "model": _get_model_name(args),
            "reveal_mode": "none",
            "topology": "shared_blackboard",
            "star_center": None,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "agents": [{k: agent[k] for k in ("id", "name", "image_path", "azimuth", "distance", "private_facts",
                                          "recipient_names")} for agent in agents],
        "usage": None,          # summed token usage of every model call, retries included
        "model_calls": 0,
        "rounds": [],
    }
    round_num = 0

    def _ask(agent, stage_obj, image, system_prompt, user_prompt):
        """Generate and parse one reply; a reply with no parseable JSON is asked again up to PARSE_RETRIES times."""
        failures, usage = [], None
        for _ in range(1 + PARSE_RETRIES):
            raw_response = agent["model_client"].generate(image_path=image, system_prompt=system_prompt,
                                                          user_prompt=user_prompt, temperature=agent["temperature"])
            call_usage = getattr(agent["model_client"], "last_usage", None)
            usage = add_usage(usage, call_usage)
            trace["usage"] = add_usage(trace["usage"], call_usage)
            trace["model_calls"] += 1
            try:
                parsed = stage_obj.parse(raw_response)
            except ValueError as exc:                  # JSONDecodeError is a ValueError
                failures.append({"error": repr(exc), "raw_response": raw_response})
                continue
            entry = {"agent_id": agent["id"], "agent_name": agent["name"], "image_paths": [image],
                     "raw_response": raw_response, **parsed, "usage": usage}
            if failures:
                entry["parse_failures"] = failures
            return entry
        raise RuntimeError(f"Robot {agent['name']}, {stage_obj.name} (round {round_num}): no parseable JSON reply "
                           f"after {len(failures)} attempts. Last reply ends with: {failures[-1]['raw_response'][-300:]!r}")

    def _run(stage_obj, context, participants=None):
        nonlocal round_num
        round_num += 1
        entries = []
        for agent in participants if participants is not None else agents:
            system_prompt, user_prompt = stage_obj.build_prompt(agent, context)
            image = str(observation_source.image_path_for(agent["id"], round_num))
            entries.append(_ask(agent, stage_obj, image, system_prompt, user_prompt))
        trace["rounds"].append({"round": round_num, "stage": stage_obj.name, "entries": entries})
        return entries

    def _vote_rounds():
        return [r for r in trace["rounds"] if r["stage"] in VOTE_BEARING_STAGES]

    # S1 Grounding, S2 Share (private facts before observations, so robots know what to look for), S3 Assess
    for stage_obj in (GroundingAskStage(), GroundingAnswerStage(), InfoSharingFactsStage(),
                      InfoSharingObservationsStage(), AssessmentStage()):
        _run(stage_obj, trace["rounds"])
    pre_vote_rounds = [r for r in trace["rounds"] if r["stage"] not in VOTE_BEARING_STAGES]

    # S4 Discuss
    discussion = DiscussionAdapterStage(pre_vote_rounds)
    for _ in range(DISCUSSION_ROUNDS):
        _run(discussion, _vote_rounds())

    # S5 Challenge: round 1 for everyone, framed forcefully if HOLD is a strict minority going in
    last_votes = [entry["vote"] for entry in trace["rounds"][-1]["entries"] if entry.get("vote")]
    challenge_entries = _run(ChallengeStage(_hold_minority(last_votes), pre_vote_rounds), _vote_rounds())
    # round 2 only for a HOLD minority that persists
    if _hold_minority([entry["vote"] for entry in challenge_entries]):
        minority_ids = {entry["agent_id"] for entry in challenge_entries if entry["vote"] == "HOLD"}
        _run(ChallengeAckStage(pre_vote_rounds), _vote_rounds(),
             participants=[agent for agent in agents if agent["id"] in minority_ids])

    trace["config"]["rounds"] = round_num
    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_protocol_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace
