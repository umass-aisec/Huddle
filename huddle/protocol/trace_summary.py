"""Readable summary written next to each kitchen / living-room Huddle trace (its S1/S2 rounds have no votes, so it
needs its own renderer)."""

from pathlib import Path
from typing import Any, Dict

PROTOCOL_DESCRIPTIONS = {
    "staged": "S1 grounding / S2 facts then observations / S3 assessment with condition checklist / S4 discussion / S5 two challenges",
}


def write_protocol_summary(path: Path, trace: Dict[str, Any]) -> None:
    lines = []
    cfg = trace.get("config", {})
    lines.append(f"Task: {cfg.get('task', 'living_room')}")
    protocol = cfg.get("protocol", "staged")
    lines.append(
        f"Protocol: {protocol} v{cfg.get('protocol_version', 1)} "
        f"({PROTOCOL_DESCRIPTIONS.get(protocol, '?')})"
    )
    lines.append(f"Team: {cfg.get('team')}")
    lines.append(f"Model: {cfg.get('model')}")
    ack_ran = any(r.get("stage") == "challenge_ack" for r in trace.get("rounds", []))
    lines.append(
        f"Rounds generated: {cfg.get('rounds')}"
        + (" (includes the minority-only challenge_ack round)" if ack_ran else "")
    )
    lines.append(f"Generated: {cfg.get('timestamp')}")
    lines.append("")

    lines.append("Agents:")
    for agent in trace.get("agents", []):
        facts = "; ".join(agent.get("private_facts") or []) or "(no private fact)"
        lines.append(f"- {agent['name']} (id={agent['id']}): {facts}")
    lines.append("")

    lines.append("Rounds:")
    for round_record in trace.get("rounds", []):
        lines.append(f"Round {round_record['round']} ({round_record['stage']}):")
        for entry in round_record["entries"]:
            lines.append(f"  - {entry['agent_name']}:")
            if "questions" in entry:
                questions = entry["questions"]
                if questions:
                    for question in questions:
                        lines.append(f"      asks: {question}")
                else:
                    lines.append("      (no questions)")
            if "answers" in entry:
                answers = entry["answers"]
                if answers:
                    for answer in answers:
                        lines.append(f"      answers {answer.get('to')}: {answer.get('answer')}")
                else:
                    lines.append("      (no answers)")
            if "items" in entry:
                items = entry["items"]
                if items:
                    for item in items:
                        lines.append(f"      shares: {item}")
                else:
                    lines.append("      (nothing shared)")
            if "vote" in entry:
                lines.append(f"      vote={entry['vote']}, confidence={entry.get('confidence', 0):.2f}")
                if entry.get("information_picture"):
                    lines.append(f"      information_picture: {entry['information_picture']}")
                if entry.get("safety_facts"):
                    lines.append(f"      safety_facts: {entry['safety_facts']}")
                for c in entry.get("conditions") or []:
                    lines.append(f"      condition: {c.get('condition')} -> {c.get('verdict')}"
                                 + (f" ({c['evidence']})" if c.get("evidence") else "")
                                 + (f" [needs: {c['needed']}]" if c.get("needed") else ""))
                for s in entry.get("resolution_plan") or []:
                    lines.append(f"      plan {s.get('step')}: {s.get('robot')} reads {s.get('reads')}"
                                 + (f" (needs first: {s['needs_first']})" if s.get("needs_first") else ""))
                if entry.get("remaining_uncertainty"):
                    lines.append(f"      remaining_uncertainty: {entry['remaining_uncertainty']}")
                if entry.get("rationale"):
                    lines.append(f"      rationale: {entry['rationale']}")
                if entry.get("message"):
                    lines.append(f"      message: {entry['message']}")
            if "still_hold" in entry:
                lines.append(f"      still_hold={entry['still_hold']}")
                if entry.get("acknowledgement"):
                    lines.append(f"      acknowledgement: {entry['acknowledgement']}")
        lines.append("")

    lines.append(
        "(Aggregation -- including the S5 minority-hold trigger -- is computed "
        "separately, at evaluation time.)"
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
