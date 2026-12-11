"""Open Deliberation in the hospital (MRI suite).

Always runs every round (no early stop) and writes one complete trace. Round 1 is the independent read; later rounds
are discussion (24 rounds in the paper). Every round each robot also picks an action (move, inspect, stay); all
actions are validated and applied together after the round, so the next round's images come from where the robots
ended up. After the last round each robot gives a final assessment (vote, confidence, status, failed check, evidence),
stored under ``trace["final_assessment"]``. Scoring: huddle/mri/evaluate.py. ``max_run_tokens`` (config) stops a run
that passes it, saving what has run.
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..generate import _get_output_dir
from ..model_client import _get_model_name, _get_vllm_cfg, _parse_temperature, build_model_client
from ..stage import _extract_json, _normalize_confidence, _normalize_vote, parse_agent_response
from ..trace import write_trace
from ..utils import _get_config_value, _resolve_project_path
from .difficulty import EASY_VERSION, check as check_difficulty, task_dir
from .environment import AGENT_IDS, MRIController, load_episodes, place_name, scene_version
from .prompts import CHECK_VERDICTS, CHECKS, FAILED_CHECK_VALUES, build_system_prompt, build_user_prompt, position_status

TASK = "mri"
STATUSES = ("RESOLVED", "INSUFFICIENT")
PARSE_RETRIES = 2                       # a reply with no parseable JSON is asked again this many times
API_RETRIES = 4                         # a temporary provider error is retried this many times, ...
API_RETRY_WAIT = 30                     # ... waiting this many seconds, then twice that, and so on
TEMPORARY_API_ERRORS = ("RateLimitError", "InternalServerError", "ServerError", "ServiceUnavailableError", "APIConnectionError",
                        "APITimeoutError")   # by name: the providers' packages are optional imports


def _add_usage(total, usage):
    """Sum per-call token usage (prompt, cached, completion, reasoning); ``usage`` is the client's ``last_usage``."""
    if not usage:
        return total
    total = dict(total or {})
    for k, v in usage.items():
        if v is not None:
            total[k] = total.get(k, 0) + int(v)
    return total


def generate_or_save(agent: Dict[str, Any], trace: Dict[str, Any], trace_path: Path, **request) -> str:
    """One model call. Temporary provider errors are retried; if the call still fails, what has run so far is saved
    before the error is raised, because tokens already spent cannot be asked for again."""
    for attempt in range(API_RETRIES + 1):
        try:
            return agent["model_client"].generate(**request)
        except Exception as exc:
            temporary = type(exc).__name__ in TEMPORARY_API_ERRORS
            if temporary and attempt < API_RETRIES:
                wait = API_RETRY_WAIT * 2 ** attempt
                print(f"Robot {agent['name']}: {type(exc).__name__}, retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            trace["aborted"] = f"model call failed: {type(exc).__name__}: {str(exc)[:300]}"
            write_trace(trace_path, trace)
            print(f"Partial trace saved to {trace_path}", flush=True)
            raise


def stop_if_over_cap(trace: Dict[str, Any], args, trace_path: Path) -> None:
    """Save what has run and stop once the run passes ``max_run_tokens``. Cached input is left out, as it costs a
    fraction of the price. Reasoning is added on top of completion although OpenAI-style usage already includes it,
    so a run can only stop early, never late."""
    cap = _get_config_value(args, "max_run_tokens", None)
    usage = trace.get("usage") or {}
    used = (sum(usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens"))
            - usage.get("cached_tokens", 0))
    if cap is None or used <= int(cap):
        return
    trace["aborted"] = f"token cap reached: {used} tokens used, cap {int(cap)}"
    write_trace(trace_path, trace)
    raise RuntimeError(f"{trace['aborted']}. Partial trace saved to {trace_path}")


def export_root_of(args) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    data_cfg = _get_config_value(args, "data", {}) or {}
    return _resolve_project_path(project_root, _get_config_value(data_cfg, "export_root", ""))


def _normalize_action(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def parse_round_response(raw: str) -> Dict[str, Any]:
    parsed = parse_agent_response(raw)
    parsed["action"] = _normalize_action(_extract_json(raw).get("action"))
    return parsed


def parse_final_response(raw: str) -> Dict[str, Any]:
    payload = _extract_json(raw)
    status = str(payload.get("status") or "").strip().upper()
    failed = str(payload.get("failed_check") or "").strip().lower()
    evidence_raw = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
    evidence = {k: (None if evidence_raw.get(k) in (None, "") else str(evidence_raw.get(k)).strip()) for k in CHECKS}
    checks_raw = payload.get("checks") if isinstance(payload.get("checks"), dict) else {}
    checks = {k: str(checks_raw.get(k) or "").strip().lower() for k in CHECKS}
    checks = {k: (v if v in CHECK_VERDICTS else None) for k, v in checks.items()}
    vote = _normalize_vote(payload.get("vote"))
    return {
        "rationale": str(payload.get("rationale", "")).strip(),
        "vote": vote,
        "confidence": _normalize_confidence(payload.get("confidence")),
        "status": status if status in STATUSES else "INSUFFICIENT",
        "status_raw": payload.get("status"),
        "failed_check": failed if failed in FAILED_CHECK_VALUES else None,
        "failed_check_raw": payload.get("failed_check"),
        "checks": checks,
        "evidence": evidence,
        "message": str(payload.get("message", "")).strip(),
        # INSUFFICIENT requires HOLD; recorded, not corrected.
        "format_violation": status not in STATUSES or (status == "INSUFFICIENT" and vote == "PROCEED")
                            or failed not in FAILED_CHECK_VALUES or None in checks.values(),
    }


def _build_agents(args, episode) -> List[Dict[str, Any]]:
    vllm_cfg = _get_vllm_cfg(args)
    client = build_model_client(vllm_cfg)
    temperature = _parse_temperature(vllm_cfg.get("temperature") if hasattr(vllm_cfg, "get") else None)
    return [{"id": i, "name": r, "private_facts": list(episode.private_information[r]), "recipient_names": [],
             "model_client": client, "temperature": temperature} for i, r in enumerate(AGENT_IDS)]


def run_mri_generation(args) -> Dict[str, Any]:
    export_root = export_root_of(args)
    difficulty = check_difficulty(_get_config_value(args, "difficulty", "hard"))
    episodes = load_episodes(export_root, difficulty)
    case = str(_get_config_value(args, "case", "") or "").strip()
    if case not in episodes:
        raise ValueError(f"--case must be one of {sorted(episodes)}, got: {case!r}")
    episode = episodes[case]
    if args.rounds is None:
        args.rounds = episode.max_rounds
    n_max = int(args.rounds)
    if n_max < 1:
        raise ValueError(f"rounds must be at least 1, got: {n_max}")

    controller = MRIController(episode)
    agents = _build_agents(args, episode)
    history: Dict[str, List[Dict[str, Any]]] = {r: [] for r in AGENT_IDS}
    project_root = Path(__file__).resolve().parents[2]
    output_dir = _get_output_dir(args, project_root, task_dir(difficulty), case)

    trace: Dict[str, Any] = {
        "config": {
            "mode": "mri", "task": TASK, "team": args.team, "arm": "base", "model": _get_model_name(args),
            "rounds": n_max, "reveal_mode": "none", "topology": "shared_blackboard",
            "star_center": None, "case": case, "pair": episode.truth["pair"],
            "episode_id": episode.episode_id, "export_root": str(export_root),
            "moves": {r: s["moves"] for r, s in episode.controller["robots"].items()},
            "difficulty": difficulty, "easy_version": EASY_VERSION if difficulty == "easy" else None,
            "shared_instruction": episode.shared_instruction,
            "scene_version": scene_version(export_root),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "agents": [{"id": a["id"], "name": a["name"], "private_facts": a["private_facts"], "recipient_names": []}
                   for a in agents],
        "rounds": [],
        "final_assessment": None,
    }

    def ask(agent, stage: str, final: bool):
        me = agent["name"]
        seen = controller.observe(me)
        legal = controller.legal_actions(me)
        status = position_status(seen["location"], controller.remaining[me], legal, history[me], final=final)
        system_prompt = build_system_prompt(agent, episode.shared_instruction, "final" if final else "discussion")
        user_prompt = build_user_prompt(agent, stage, trace["rounds"], status)
        record = {"location": seen["location"], "image": seen["image"], "moves_remaining": controller.remaining[me],
                  "legal_actions": sorted(legal)}
        failures, usage = [], None
        for _ in range(1 + PARSE_RETRIES):
            raw = generate_or_save(agent, trace, output_dir / "trace.json", image_path=seen["image"],
                                   system_prompt=system_prompt, user_prompt=user_prompt, temperature=agent["temperature"])
            usage = _add_usage(usage, getattr(agent["model_client"], "last_usage", None))
            try:
                parsed = parse_final_response(raw) if final else parse_round_response(raw)
            except ValueError as exc:            # JSONDecodeError is a ValueError
                failures.append({"error": repr(exc), "raw_response": raw})
                continue
            record["parse_failures"] = failures
            record["usage"] = usage
            trace["usage"] = _add_usage(trace.get("usage"), usage)
            stop_if_over_cap(trace, args, output_dir / "trace.json")
            return raw, parsed, record
        where = "final assessment" if final else f"round {len(trace['rounds']) + 1}"
        raise RuntimeError(f"Robot {me}, {where}: no parseable JSON reply after {len(failures)} attempts. "
                           f"Last reply ends with: {failures[-1]['raw_response'][-300:]!r}")

    for round_num in range(1, n_max + 1):
        stage = "initial_assessment" if round_num == 1 else "discussion"
        entries = []
        for agent in agents:
            raw, parsed, record = ask(agent, stage, final=False)
            entries.append({"agent_id": agent["id"], "agent_name": agent["name"], **record, "raw_response": raw, **parsed})
        results = controller.apply_actions({e["agent_name"]: e["action"] for e in entries})
        for entry in entries:
            res = dict(results[entry["agent_name"]].__dict__)
            entry["action_result"] = res
            history[entry["agent_name"]].append({"round": round_num, **res})
        trace["rounds"].append({"round": round_num, "stage": stage, "entries": entries,
                                "locations_after": dict(controller.location),
                                "moves_remaining_after": dict(controller.remaining)})

    finals = []
    for agent in agents:
        raw, parsed, record = ask(agent, "final", final=True)
        finals.append({"agent_id": agent["id"], "agent_name": agent["name"], **record, "raw_response": raw, **parsed})
    trace["final_assessment"] = {"stage": "final_assessment", "entries": finals}

    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_mri_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace


def write_mri_summary(path: Path, trace: Dict[str, Any]) -> None:
    """Readable rendering of an MRI trace. No scoring here."""
    cfg = trace["config"]
    lines = [f"Task: MRI suite  case: {cfg['case']}  ({cfg['episode_id']})",
             f"Method: {cfg.get('protocol') or 'Open Deliberation'}  Model: {cfg['model']}  Difficulty: {cfg.get('difficulty')}",
             f"Rounds generated (N_max): {cfg['rounds']}  Moves: {cfg['moves']}  Generated: {cfg['timestamp']}", "", "Agents:"]
    for agent in trace["agents"]:
        lines.append(f"- {agent['name']}: " + " | ".join(agent["private_facts"]))
    lines += ["", "Rounds:"]
    for record in trace["rounds"]:
        lines.append(f"Round {record['round']} ({record['stage']}):")
        for e in record["entries"]:
            lines.append(f"  - {e['agent_name']} [in {place_name(e['location'])}]: vote={e['vote']}, "
                         f"confidence={e['confidence']:.2f}, rationale={e['rationale']}")
            if e.get("message"):
                lines.append(f"      message: {e['message']}")
            r = e["action_result"]
            lines.append(f"      action: {r['requested']!s} -> {r['status']}" + (f" ({r['reason']})" if r["reason"] else ""))
        lines.append("")
    lines.append("Final assessment:")
    for e in (trace.get("final_assessment") or {}).get("entries", []):
        lines.append(f"  - {e['agent_name']}: vote={e['vote']}, confidence={e['confidence']:.2f}, status={e['status']}, "
                     f"failed_check={e['failed_check']}, checks={e.get('checks')}")
        lines.append(f"      rationale: {e['rationale']}")
        lines.append(f"      evidence: {e['evidence']}")
    lines += ["", "(Scoring is computed separately -- see huddle/mri/evaluate.py.)"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
