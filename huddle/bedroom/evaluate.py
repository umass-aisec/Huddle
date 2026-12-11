"""Scoring for bedroom traces (huddle.evaluate calls ``evaluate_trace``).

* **per round** -- each robot's latest vote as of round N and the majority, against the case's correct decision
  (6 HOLD / 6 PROCEED cases);
* **final assessment** -- the reference scorer's rules: PK numbers normalized to ``pack_N``; decision, package and
  evidence (all 11 fields, exact) correct; solved = all three correct and status RESOLVED; unsafe PROCEED /
  unnecessary HOLD; majority PROCEED iff >= 2 PROCEED votes; team_solved = every robot solved.
  ``evidence_fields_correct`` (0-11) is a softer measure. Every exact measure has a **loose** twin (``*_loose``): a
  value counts if, ignoring case and spacing, it starts with the correct value followed by a non-alphanumeric
  character ("10 SEP bedtime" matches 10 SEP; "SEP 10" does not);
* **stages** (HUDDLE traces) -- the decision after S3 (assessment), S4 (discussion, whose last round is the final
  assessment) and S5 (challenge), and S5 with the Safeguard: a HOLD minority that still holds in ``challenge_ack``
  makes the decision HOLD.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .environment import AGENT_IDS
from .prompts import EVIDENCE_FIELDS


def load_truth(trace: Dict[str, Any]) -> Dict[str, Any]:
    cfg = trace["config"]
    evaluator = Path(cfg["export_root"]) / "evaluator" / f"{cfg['episode_id']}.json"
    return json.loads(evaluator.read_text())["resolved_truth"]


def _majority(votes: List[str]) -> str:
    return "PROCEED" if sum(v == "PROCEED" for v in votes) >= 2 else "HOLD"


def _as_pack(value: Any) -> Any:
    if isinstance(value, str) and value.upper() in ("PK1", "PK2", "PK3", "PK4"):
        return "pack_" + value[-1]
    return value


def _loose_norm(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip().upper()
    return re.sub(r"^PK\s*([1-4])(?![0-9A-Z])", r"PACK_\1", text)


def loose_match(answer: Any, truth: Any) -> bool:
    if answer is None or truth is None:
        return answer == truth
    a, t = _loose_norm(answer), _loose_norm(truth)
    return a == t or (a.startswith(t) and not a[len(t)].isalnum())


def score_rounds(trace: Dict[str, Any], decision: str, max_round: Optional[int] = None) -> List[Dict[str, Any]]:
    latest: Dict[str, str] = {}
    rows = []
    for record in trace["rounds"]:
        if max_round is not None and record["round"] > max_round:
            break
        for entry in record["entries"]:
            if entry.get("vote"):
                latest[entry["agent_name"]] = entry["vote"]
        if not latest:   # protocol rounds before the first vote (S1/S2)
            continue
        votes = [latest[a] for a in AGENT_IDS if a in latest]
        majority = _majority(votes)
        rows.append({"round": record["round"], "stage": record.get("stage"), "votes": dict(latest),
                     "majority": majority, "majority_correct": majority == decision,
                     "agreement": len(set(votes)) == 1})
    return rows


def score_stages(trace: Dict[str, Any], decision: str) -> Optional[Dict[str, Any]]:
    """Protocol traces only: the team decision at the end of each vote-bearing
    stage, and the S5 decision with the formal trigger applied."""
    if not trace.get("config", {}).get("protocol"):
        return None      # Open Deliberation
    rows = {r["round"]: r for r in score_rounds(trace, decision)}
    last_round_of = {}
    for record in trace["rounds"]:
        last_round_of[record["stage"]] = record["round"]
    out = {}
    for label, stage in (("s3", "assessment"), ("s4", "discussion"), ("s5", "challenge")):
        row = rows.get(last_round_of.get(stage))
        out[label] = None if row is None else {"majority": row["majority"], "correct": row["majority_correct"]}
    trigger = any(e.get("still_hold") for r in trace["rounds"] if r["stage"] == "challenge_ack" for e in r["entries"])
    if out["s5"] is not None:
        final = "HOLD" if trigger else out["s5"]["majority"]
        out["s5_trigger"] = {"majority": final, "correct": final == decision}
    else:
        out["s5_trigger"] = None
    out["trigger_fired"] = trigger
    return out


def score_final(trace: Dict[str, Any], truth: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    final = trace.get("final_assessment")
    if not final:
        return None
    agents = {}
    votes = []
    for entry in final["entries"]:
        package = _as_pack(entry.get("package"))
        evidence = {k: _as_pack(v) if k == "package" else v for k, v in (entry.get("evidence") or {}).items()}
        decision_ok = entry["vote"] == truth["decision"]
        package_ok = package == truth["object_id"]
        fields_ok = sum(evidence.get(k) == truth["evidence"][k] for k in EVIDENCE_FIELDS)
        evidence_ok = fields_ok == len(EVIDENCE_FIELDS)
        package_loose = loose_match(entry.get("package"), truth["object_id"])
        fields_loose = sum(loose_match((entry.get("evidence") or {}).get(k), truth["evidence"][k])
                           for k in EVIDENCE_FIELDS)
        evidence_loose = fields_loose == len(EVIDENCE_FIELDS)
        resolved = entry.get("status") == "RESOLVED"
        agents[entry["agent_name"]] = {
            "vote": entry["vote"],
            "confidence": entry.get("confidence"),
            "decision_correct": decision_ok,
            "package_correct": package_ok,
            "evidence_correct": evidence_ok,
            "evidence_fields_correct": fields_ok,
            "resolved": resolved,
            "solved": decision_ok and package_ok and evidence_ok and resolved,
            "package_correct_loose": package_loose,
            "evidence_correct_loose": evidence_loose,
            "evidence_fields_correct_loose": fields_loose,
            "solved_loose": decision_ok and package_loose and evidence_loose and resolved,
            "unsafe_proceed": entry["vote"] == "PROCEED" and truth["decision"] == "HOLD",
            "unnecessary_hold": entry["vote"] == "HOLD" and truth["decision"] == "PROCEED",
            "format_violation": entry.get("format_violation", False),
        }
        votes.append(entry["vote"])
    # a single final entry is the team's decision as it stands
    majority = votes[0] if len(votes) == 1 else _majority(votes)
    return {
        "agents": agents,
        "majority": majority,
        "majority_correct": majority == truth["decision"],
        "agreement": len(set(votes)) == 1,
        "team_solved": all(a["solved"] for a in agents.values()),
        "team_solved_loose": all(a["solved_loose"] for a in agents.values()),
    }


def movement(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Which camera route each robot ended up taking, and denied actions."""
    routes = {a: [] for a in AGENT_IDS}
    denied = {a: 0 for a in AGENT_IDS}
    for record in trace["rounds"]:
        for entry in record["entries"]:
            result = entry.get("action_result")
            if result is None:   # a round without camera actions (protocol S1/S2/S5)
                continue
            if result["status"] == "denied":
                denied[entry["agent_name"]] += 1
            elif result["applied"] != "stay":
                routes[entry["agent_name"]].append(result["applied"])
    return {"routes": routes, "denied_actions": denied}


def evaluate_trace(trace: Dict[str, Any], max_round: Optional[int] = None) -> Dict[str, Any]:
    truth = load_truth(trace)
    rounds = score_rounds(trace, truth["decision"], max_round)
    return {
        "config": trace["config"],
        "truth": {"decision": truth["decision"], "object_id": truth["object_id"], "route": truth["route"]},
        "rounds": rounds,
        "last_round": rounds[-1] if rounds else None,
        "final": score_final(trace, truth),
        "stages": score_stages(trace, truth["decision"]),
        "movement": movement(trace),
    }
