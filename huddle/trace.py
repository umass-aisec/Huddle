"""Trace I/O and the readable summary written next to each kitchen / living-room Open Deliberation trace.

Generation writes one complete trace per run (every robot, every round, raw and parsed responses); scoring happens
afterwards (huddle/evaluate.py), never during generation.
"""

import json
from pathlib import Path
from typing import Any, Dict


def write_trace(path: Path, trace: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)


def read_trace(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_summary(path: Path, trace: Dict[str, Any]) -> None:
    """Human-readable rendering of a trace: run config, agent roster, and
    every round's entries -- the same content as trace.json, readable
    without a JSON viewer (mirrors the old prototype's summary.txt).

    Deliberately has no final decision or vote tally in it: aggregation is
    an evaluation-time concern (see evaluate.py), never baked into
    generation, so there is nothing to summarize on that front here.
    """
    lines = []
    cfg = trace.get("config", {})
    lines.append(f"Task: {cfg.get('task', 'living_room')}")
    lines.append(f"Team: {cfg.get('team')}")
    lines.append(f"Model: {cfg.get('model')}")
    lines.append(f"Rounds generated: {cfg.get('rounds')}")
    lines.append(f"Generated: {cfg.get('timestamp')}")
    lines.append("")

    lines.append("Agents:")
    for agent in trace.get("agents", []):
        facts = "; ".join(agent.get("private_facts") or []) or "(no private fact)"
        lines.append(f"- {agent['name']} (id={agent['id']}, az={agent['azimuth']}, dist={agent['distance']}m): {facts}")
    lines.append("")

    lines.append("Rounds:")
    for round_record in trace.get("rounds", []):
        lines.append(f"Round {round_record['round']} ({round_record['stage']}):")
        for entry in round_record["entries"]:
            lines.append(
                f"  - {entry['agent_name']}: vote={entry['vote']}, "
                f"confidence={entry['confidence']:.2f}, rationale={entry['rationale']}"
            )
            if entry.get("message"):
                lines.append(f"      message: {entry['message']}")
        lines.append("")

    lines.append(
        "(Scoring is computed separately -- see huddle/evaluate.py.)"
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
