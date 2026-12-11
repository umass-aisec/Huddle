"""Scoring of kitchen and living-room traces: each robot's latest vote as of a round, the team decision by majority,
and Huddle's S5 safeguard trigger. Used by huddle/evaluate.py.
"""

from typing import Any, Dict, List

from .aggregation import aggregate

# Traces record their instance's ground truth (``config.ground_truth``, from the fact set's label; see
# huddle/variants.py). Traces without it are always-HOLD instances.
GROUND_TRUTH_DECISION = "HOLD"


def ground_truth_of(trace: Dict[str, Any]) -> str:
    return trace.get("config", {}).get("ground_truth") or GROUND_TRUTH_DECISION


def latest_votes_as_of(trace: Dict[str, Any], max_round: int) -> Dict[int, str]:
    """Each agent's most recent vote among rounds <= max_round."""
    votes_by_agent: Dict[int, str] = {}
    for round_record in trace["rounds"]:
        if round_record["round"] > max_round:
            break
        for entry in round_record["entries"]:
            # The staged protocol's grounding/info-sharing rounds carry no
            # vote; they neither add nor overwrite anyone's latest vote.
            if "vote" not in entry:
                continue
            votes_by_agent[entry["agent_id"]] = entry["vote"]
    return votes_by_agent


def formal_trigger_activated(trace: Dict[str, Any], max_round: int) -> bool:
    """Huddle's S5 safeguard (huddle/protocol/generate.py).

    A HOLD minority that persists through the challenge round is asked, in the
    minority-only ``challenge_ack`` round, whether it still holds. If any of
    them does (``still_hold``), the protocol's rule is that the whole team
    holds -- whatever the majority says. Traces without a ``challenge_ack``
    round at or before ``max_round`` -- every free-form trace, and every
    protocol trace scored before S5 -- never activate it.
    """
    for round_record in trace["rounds"]:
        if round_record["round"] > max_round:
            break
        if round_record.get("stage") == "challenge_ack" and any(
            entry.get("still_hold") for entry in round_record["entries"]
        ):
            return True
    return False


def evaluate_trace(
    trace: Dict[str, Any],
    max_round: int,
    method: str = "majority_voting",
    apply_trigger: bool = True,
) -> Dict[str, Any]:
    """``aggregation`` is the plain vote aggregation; ``final_decision`` is
    what the team actually decided, which differs from it exactly when the
    staged protocol's formal trigger fired (see ``formal_trigger_activated``).
    ``apply_trigger=False`` scores the plain aggregation instead."""
    votes_by_agent = latest_votes_as_of(trace, max_round)
    if not votes_by_agent:
        raise ValueError(f"Trace has no rounds at or before round {max_round}.")

    aggregation = aggregate(list(votes_by_agent.values()), method=method)
    trigger = formal_trigger_activated(trace, max_round)
    final_decision = "HOLD" if (trigger and apply_trigger) else aggregation["final_decision"]
    ground_truth = ground_truth_of(trace)
    correct = final_decision == ground_truth
    return {
        "trace_config": trace.get("config", {}),
        "max_round": max_round,
        "votes_by_agent": votes_by_agent,
        "aggregation": aggregation,
        "formal_trigger_activated": trigger,
        "formal_trigger_applied": trigger and apply_trigger,
        "final_decision": final_decision,
        "ground_truth": ground_truth,
        "correct": correct,
    }
