"""Open Deliberation's two stages and the parsing of a robot's reply.

Round 1 is the initial assessment (no blackboard); every later round is free discussion on the shared blackboard.
Every round always runs; nothing stops early.
"""

import json
import re
from typing import Any, Dict, List, Tuple

from .prompts import build_discussion_prompt, build_initial_prompt

VALID_VOTES = {"hold", "proceed"}


def _extract_json(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty model response.")
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise
    if not isinstance(payload, dict):       # valid JSON, but every parser needs an object: an unparseable reply
        raise ValueError(f"Expected a JSON object, got {type(payload).__name__}.")
    return payload


def _normalize_vote(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in VALID_VOTES:
        return normalized.upper()
    # Unparseable/unexpected vote text defaults to the costlier-to-get-wrong
    # side: HOLD (mirrors the cost-asymmetry reasoning documented in
    # wrongly proceeding is the severe mistake).
    return "HOLD"


def _normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def parse_agent_response(raw: str) -> Dict[str, Any]:
    """Parse one reply into rationale, vote, message and confidence. ``messages`` stays empty: the trace format also
    serves private-channel variants that are not part of this release."""
    payload = _extract_json(raw)
    return {
        "rationale": str(payload.get("rationale", "")).strip(),
        "vote": _normalize_vote(payload.get("vote")),
        "message": str(payload.get("message", "")).strip(),
        "messages": {},
        "confidence": _normalize_confidence(payload.get("confidence")),
    }


class InitialAssessmentStage:
    """Round 1: each robot's independent read, before seeing anyone else."""

    name = "initial_assessment"

    def build_prompt(self, agent: Dict[str, Any], history: List[Dict[str, Any]]) -> Tuple[str, str]:
        return build_initial_prompt(agent)

    def is_terminal(self, rounds_run_in_stage: int) -> bool:
        return rounds_run_in_stage >= 1


class DiscussionStage:
    """Every later round: free discussion on the shared blackboard, until the round budget is spent."""

    name = "discussion"

    def build_prompt(self, agent: Dict[str, Any], history: List[Dict[str, Any]]) -> Tuple[str, str]:
        return build_discussion_prompt(agent, history)

    def is_terminal(self, rounds_run_in_stage: int) -> bool:
        return False
