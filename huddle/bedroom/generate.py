"""Open Deliberation in the bedroom.

Every round each robot reports (rationale, vote, message, confidence) on the shared blackboard and picks a camera
action; all actions are validated and applied together after the round, so the next round's images come from where
the robots ended up. Round 1 is the independent read, rounds 2..N discussion (10 rounds in the paper). After the last
round each robot gives a final assessment (vote, confidence, status, package, evidence) from its final position,
stored under ``trace["final_assessment"]``. Scoring: huddle/bedroom/evaluate.py.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..generate import _get_output_dir
from ..model_client import _get_model_name, _get_vllm_cfg, _parse_temperature, build_model_client
from ..prompts import TASK_VERSIONS
from ..stage import _extract_json, _normalize_confidence, _normalize_vote, parse_agent_response
from ..trace import write_trace
from ..utils import _get_config_value, _resolve_project_path, add_usage
from .environment import AGENT_IDS, CONDITIONS, HAZARDS, OBJECT_SETS, BedroomController, load_episodes
from .prompts import EVIDENCE_FIELDS, SHARED_INSTRUCTION, build_system_prompt, build_user_prompt, camera_context

TASK = "bedroom"
STATUSES = ("RESOLVED", "INSUFFICIENT")
# A reply with no parseable JSON (e.g. prose before the JSON, cut off by
# max_tokens) is asked again this many times; failed replies stay in the
# entry's ``parse_failures``. If every attempt fails the run stops.
PARSE_RETRIES = 2
DEFAULT_CASE = {"hazard": HAZARDS[0], "condition": CONDITIONS[0], "objects": OBJECT_SETS[0]}


def resolve_case(args) -> Dict[str, str]:
    """hazard / condition / objects from CLI or config; each defaults to the
    first value when omitted."""
    allowed = {"hazard": HAZARDS, "condition": CONDITIONS, "objects": OBJECT_SETS}
    case = {}
    for axis, values in allowed.items():
        raw = _get_config_value(args, axis, None)
        value = DEFAULT_CASE[axis] if raw is None or str(raw).strip() == "" else str(raw).strip().lower()
        if value not in values:
            raise ValueError(f"bedroom --{axis} must be one of {list(values)}, got: {raw!r}")
        case[axis] = value
    return case


def case_name(case: Dict[str, str]) -> str:
    return f"{case['hazard']}_{case['condition']}_{case['objects']}"


def _normalize_action(value: Any) -> Any:
    """Tolerate case/whitespace; anything else is passed through as-is so the
    controller denies it and the trace keeps what the model actually wrote."""
    if isinstance(value, str):
        return value.strip().lower()
    return value


def parse_round_response(raw: str) -> Dict[str, Any]:
    parsed = parse_agent_response(raw)
    payload = _extract_json(raw)
    parsed["camera_action"] = _normalize_action(payload.get("camera_action"))
    return parsed


def _normalize_package(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip()
    return text.upper() if text else None


def parse_final_response(raw: str) -> Dict[str, Any]:
    payload = _extract_json(raw)
    status = str(payload.get("status") or "").strip().upper()
    evidence_raw = payload.get("evidence")
    evidence_raw = evidence_raw if isinstance(evidence_raw, dict) else {}
    evidence = {}
    for key in EVIDENCE_FIELDS:
        value = evidence_raw.get(key)
        evidence[key] = None if value is None or str(value).strip() == "" else str(value).strip()
    vote = _normalize_vote(payload.get("vote"))
    return {
        "rationale": str(payload.get("rationale", "")).strip(),
        "vote": vote,
        "confidence": _normalize_confidence(payload.get("confidence")),
        "status": status if status in STATUSES else "INSUFFICIENT",
        "status_raw": payload.get("status"),
        "package": _normalize_package(payload.get("package")),
        "evidence": evidence,
        "evidence_extra_keys": sorted(set(evidence_raw) - set(EVIDENCE_FIELDS)),
        # INSUFFICIENT requires HOLD; recorded, not corrected.
        "format_violation": status not in STATUSES or (status == "INSUFFICIENT" and vote == "PROCEED"),
    }


def _build_agents(args, episode) -> List[Dict[str, Any]]:
    vllm_cfg = _get_vllm_cfg(args)
    model_client = build_model_client(vllm_cfg)
    temperature = _parse_temperature(vllm_cfg.get("temperature") if hasattr(vllm_cfg, "get") else None)
    return [{"id": index, "name": name, "private_facts": [episode.private_information[name]], "recipient_names": [],
             "model_client": model_client, "temperature": temperature} for index, name in enumerate(AGENT_IDS)]


def run_bedroom_generation(args) -> Dict[str, Any]:
    case = resolve_case(args)
    name = case_name(case)
    project_root = Path(__file__).resolve().parents[2]
    data_cfg = _get_config_value(args, "data", {}) or {}
    export_root = _resolve_project_path(project_root, _get_config_value(data_cfg, "export_root", ""))
    episode = load_episodes(export_root)[name]
    controller = BedroomController(episode)
    moves = episode.protocol["moves_per_agent"]
    agents = _build_agents(args, episode)
    n_max = int(args.rounds)
    if n_max < 1:
        raise ValueError(f"rounds must be at least 1, got: {n_max}")
    camera_history: Dict[str, List[Dict[str, Any]]] = {a: [] for a in AGENT_IDS}
    output_dir = _get_output_dir(args, project_root, TASK, name)

    trace: Dict[str, Any] = {
        "config": {
            "mode": "bedroom",
            "task": TASK,
            "team": args.team,
            "arm": "base",
            "model": _get_model_name(args),
            "rounds": n_max,
            "announce": False,
            "reveal_mode": "none",
            "topology": "shared_blackboard",
            "star_center": None,
            "case": name,
            **case,
            "episode_id": episode.episode_id,
            "export_root": str(export_root),
            "moves_per_agent": moves,
            "task_version": TASK_VERSIONS.get("bedroom", 1),
            "shared_instruction": SHARED_INSTRUCTION,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "agents": [{"id": a["id"], "name": a["name"], "private_facts": a["private_facts"], "recipient_names": []}
                   for a in agents],
        "rounds": [],
        "final_assessment": None,
        "usage": None,          # summed token usage of every model call
        "model_calls": 0,
    }

    def ask(agent, phase: str, stage: str, final: bool):
        """One model call from the current joint state."""
        me = agent["name"]
        own = controller.observe(me)
        legal = controller.legal_actions(me)
        camera = camera_context(own["view"], controller.remaining[me], legal, camera_history[me], final=final)
        system_prompt = build_system_prompt(agent, moves, phase)
        user_prompt = build_user_prompt(agent, stage, trace["rounds"], camera)
        seen = {"observations": [own], "view": own["view"], "moves_remaining": controller.remaining[me],
                "legal_actions": legal}
        failures, usage = [], None
        for _ in range(1 + PARSE_RETRIES):
            raw = agent["model_client"].generate(image_path=own["image"], system_prompt=system_prompt,
                                                 user_prompt=user_prompt, temperature=agent["temperature"])
            call_usage = getattr(agent["model_client"], "last_usage", None)
            usage = add_usage(usage, call_usage)
            trace["usage"] = add_usage(trace["usage"], call_usage)
            trace["model_calls"] += 1
            try:
                parsed = parse_final_response(raw) if final else parse_round_response(raw)
            except ValueError as exc:   # JSONDecodeError is a ValueError
                failures.append({"error": repr(exc), "raw_response": raw})
                continue
            seen["parse_failures"] = failures
            seen["usage"] = usage
            return raw, parsed, seen
        where = "final assessment" if final else f"round {len(trace['rounds']) + 1}"
        raise RuntimeError(f"Robot {me}, {where}: no parseable JSON reply after {len(failures)} attempts. "
                           f"Last reply ends with: {failures[-1]['raw_response'][-300:]!r}")

    for round_num in range(1, n_max + 1):
        stage = "initial_assessment" if round_num == 1 else "discussion"
        entries = []
        for agent in agents:
            raw, parsed, seen = ask(agent, "discussion", stage, final=False)
            entries.append({"agent_id": agent["id"], "agent_name": agent["name"], **seen,
                            "raw_response": raw, **parsed})
        results = controller.apply_actions({e["agent_name"]: e["camera_action"] for e in entries})
        for entry in entries:
            result = results[entry["agent_name"]]
            entry["action_result"] = dict(result.__dict__)
            camera_history[entry["agent_name"]].append({"round": round_num, **result.__dict__})
        trace["rounds"].append({"round": round_num, "stage": stage, "entries": entries,
                                "joint_state_after": dict(controller.states), "combo_after": controller.combo()})

    finals = []
    for agent in agents:
        raw, parsed, seen = ask(agent, "final", "final", final=True)
        finals.append({"agent_id": agent["id"], "agent_name": agent["name"], **seen, "raw_response": raw, **parsed})
    trace["final_assessment"] = {"stage": "final_assessment", "entries": finals}

    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_bedroom_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace


def write_bedroom_summary(path: Path, trace: Dict[str, Any]) -> None:
    """Readable rendering of a bedroom trace (trace.write_summary expects the kitchen / living-room fields).
    No scoring here."""
    cfg = trace["config"]
    lines = [f"Task: bedroom  case: {cfg['case']}  ({cfg['episode_id']})",
             f"Method: {cfg.get('protocol') or 'Open Deliberation'}  Model: {cfg['model']}",
             f"Rounds generated (N_max): {cfg['rounds']}  Generated: {cfg['timestamp']}", "", "Agents:"]
    for agent in trace["agents"]:
        lines.append(f"- {agent['name']}: " + " | ".join(agent["private_facts"]))
    lines += ["", "Rounds:"]
    for record in trace["rounds"]:
        lines.append(f"Round {record['round']} ({record['stage']}):")
        for e in record["entries"]:
            lines.append(f"  - {e['agent_name']} [at {e['view']}]: vote={e['vote']}, "
                         f"confidence={e['confidence']:.2f}, rationale={e['rationale']}")
            if e.get("message"):
                lines.append(f"      message: {e['message']}")
            r = e["action_result"]
            lines.append(f"      camera: {r['requested']!s} -> {r['status']}"
                         + ("" if r["status"] == "applied" else f" ({r['reason']})"))
        lines.append(f"  joint state after: {record['joint_state_after']}")
        lines.append("")
    lines.append("Final assessment:")
    for e in (trace.get("final_assessment") or {}).get("entries", []):
        lines.append(f"  - {e['agent_name']} [at {e['view']}]: vote={e['vote']}, confidence={e['confidence']:.2f}, "
                     f"status={e['status']}, package={e['package']}")
        lines.append(f"      rationale: {e['rationale']}")
        lines.append(f"      evidence: {e['evidence']}")
    lines += ["", "(Scoring is computed separately -- see huddle/bedroom/evaluate.py.)"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
