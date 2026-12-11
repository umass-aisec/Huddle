"""Prompts for the hospital (MRI suite): Open Deliberation's, and the blocks the hospital's Huddle reuses.

Built like huddle/bedroom/prompts.py: the shared pieces come from huddle/prompts.py (private-facts block, the
rationale/vote/message/confidence reply format, the round-1 and discussion user prompts, the blackboard). Added here:

* the identity line and the task text -- the export's ``shared_instruction`` (written in the
  scene's ``cases.yaml``; each trace records the text it used);
* an ``action`` key and the robot's private position status every round (where it is, moves left, legal actions
  with their costs, and what happened to its earlier actions);
* a final assessment after the last round: vote, status, the failed check and the evidence per check.

The round budget is never disclosed. Do not edit these texts without regenerating the prompt snapshots
(tests/test_prompts.py).
"""

from typing import Any, Dict, List

from ..prompts import (
    DISCUSSION_USER_PROMPT_TEMPLATE,
    INITIAL_USER_PROMPT,
    RESPONSE_FORMAT_INSTRUCTIONS,
    _build_private_facts_block,
    _format_blackboard,
    _join_nonempty,
)
from .environment import describe_action, place_name

CHECKS = ("implant", "cylinder", "pump", "patch")
FAILED_CHECK_VALUES = CHECKS + ("none",)
CHECK_VERDICTS = ("pass", "fail", "unknown")

IDENTITY_TEMPLATE = "You are robot {name}, one of three robots (R1, R2 and R3) working as a team in a hospital."

ACTION_LINE = ('- "action": one of your legal actions for this round (listed in the message below) -- what you do '
               "after this round")

FINAL_FORMAT = """This is the final assessment. Respond with a single JSON object and nothing else. No markdown, no code fences, no text outside the object.

Keys, in this order:
- "rationale": one or two sentences giving your reasoning, grounded in what the team observed and was told
- "vote": exactly "HOLD" or "PROCEED"
- "confidence": a number in [0,1] reflecting how confident you are in your vote
- "status": "RESOLVED" if the evidence establishes the decision (including a HOLD because a check failed); "INSUFFICIENT" only if evidence needed for the decision is missing. INSUFFICIENT requires the vote HOLD.
- "failed_check": the check that fails -- exactly "implant", "cylinder", "pump" or "patch" -- or "none" if every check passes or you cannot tell which one fails
- "checks": an object with exactly these fields: "implant", "cylinder", "pump", "patch". For each, exactly "pass", "fail" or "unknown" -- your verdict on that check from what the team established.
- "evidence": an object with exactly these fields: "implant", "cylinder", "pump", "patch". For each, a few words on what the team established (for example the device and whether its conditions are met), or null if unknown.
- "message": one or two sentences addressed to the other robots by name, summarizing your assessment"""

FINAL_USER_PROMPT_TEMPLATE = """The discussion is over. Below is the shared blackboard: every robot's report from every round. Your own entries are marked "(you)".

{blackboard_text}

Give your final assessment."""

def build_system_prompt(agent: Dict[str, Any], shared_instruction: str, phase: str) -> str:
    """``phase`` is "discussion" (rounds 1..N) or "final"."""
    if phase == "final":
        reply_format = FINAL_FORMAT
    else:
        reply_format = RESPONSE_FORMAT_INSTRUCTIONS + "\n" + ACTION_LINE
    # task text first: it is the same for every robot, so the provider can cache that part of the prompt
    return _join_nonempty(
        shared_instruction.strip(),
        IDENTITY_TEMPLATE.format(name=agent["name"]),
        _build_private_facts_block(agent["private_facts"]),
        reply_format,
    )


def position_status(location: str, moves_remaining: int, legal: Dict[str, Dict[str, Any]],
                    history: List[Dict[str, Any]], final: bool = False) -> str:
    """The robot's private status: where it is, what it may do now, and what happened to its earlier actions."""
    lines = [f"Your position (private): you are in {place_name(location)}. The attached image is from your camera here."]
    if not final:
        lines.append(f"Moves remaining: {moves_remaining}. Legal actions this round:")
        for action in sorted(legal, key=lambda a: a != "stay"):      # keep the controller's order (it sets close-ups)
            cost = legal[action]["cost"]
            lines.append(f"  - {action}: {describe_action(action)} ({'free' if cost == 0 else f'{cost} move'})")
    if history:
        lines.append("Your action history (private):")
        for h in history:
            if h["status"] == "applied":
                outcome = f"done, now in {place_name(h['location_after'])}"
            elif h["status"] == "stay":
                outcome = "stayed"
            elif h["status"] == "announced":                     # HUDDLE protocol (mri/protocol.py)
                outcome = "announced, not yet carried out"
            else:
                outcome = f"denied, you stayed put ({h['reason']})"
            lines.append(f"  round {h['round']}: in {place_name(h['location_before'])}, chose {h['requested']!s} -> {outcome}")
    return "\n".join(lines)


def build_user_prompt(agent: Dict[str, Any], stage: str, history: List[Dict[str, Any]], status: str) -> str:
    """``stage``: "initial_assessment" (round 1, no blackboard yet), "discussion" or "final"."""
    if stage == "initial_assessment":
        body = INITIAL_USER_PROMPT
    else:
        board = _format_blackboard(history, self_name=agent["name"])
        template = FINAL_USER_PROMPT_TEMPLATE if stage == "final" else DISCUSSION_USER_PROMPT_TEMPLATE
        body = template.format(blackboard_text=board)
    return _join_nonempty(body, status)
