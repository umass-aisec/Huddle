"""Huddle's S4 Discuss and S5 Challenge stages for the kitchen and the living room.

S1-S3 are defined in huddle/protocol/prompts.py. S4 and S5 open with a recap of every earlier step
(``_protocol_recap``), so the robots see how the team got here, not only a list of votes.
"""

from typing import Any, Dict, List, Tuple

from ..prompts import _build_system_prompt, _join_nonempty
from ..stage import parse_agent_response
from .prompts import (
    CHALLENGE_ACK_FORMAT,
    CHALLENGE_ACK_USER_PROMPT,
    CHALLENGE_NOW_PROMPT,
    DISCUSSION_CLOSING,
    DISCUSSION_EARLIER_ROUNDS,
    DISCUSSION_FIRST_ROUND,
    DISCUSSION_FORMAT,
    DISCUSSION_NOW_PROMPT,
    FORCEFUL_CHALLENGE_TEXT,
    NEUTRAL_REAFFIRM_TEXT,
    OWN_UNCERTAINTY_NOTE,
    _format_protocol_blackboard,
    _own_last_uncertainty,
    _protocol_recap,
    _task_and_facts,
    parse_challenge_ack,
    parse_discussion,
)


class DiscussionAdapterStage:
    """S4: the free-form reply plus ``remaining_uncertainty`` (which conditions are still unknown and what would
    resolve them). It goes on the blackboard and is echoed privately to its author at the top of its next round.

    ``pre_vote_rounds`` are the S1/S2 rounds, fixed by the time S4 starts."""

    name = "discussion"

    def __init__(self, pre_vote_rounds: List[Dict[str, Any]]):
        self.pre_vote_rounds = pre_vote_rounds

    def build_prompt(self, agent, history) -> Tuple[str, str]:
        recap, step, earlier = _protocol_recap(self.pre_vote_rounds, history, agent["name"],
                                               current_stages=("discussion",))
        progress = (DISCUSSION_EARLIER_ROUNDS.format(rounds=_format_protocol_blackboard(earlier, agent["name"]))
                    if earlier else DISCUSSION_FIRST_ROUND)
        own = _own_last_uncertainty(history, agent["name"])
        user_prompt = DISCUSSION_NOW_PROMPT.format(
            recap=recap, step=step, progress=progress,
            own_uncertainty=OWN_UNCERTAINTY_NOTE.format(text=own) if own else "", closing=DISCUSSION_CLOSING)
        return _join_nonempty(_task_and_facts(agent), DISCUSSION_FORMAT), user_prompt

    def parse(self, raw) -> Dict[str, Any]:
        return parse_discussion(raw)


class ChallengeStage:
    """S5 round 1: everyone reaffirms or revises; framed forcefully if HOLD is a strict minority going in."""

    name = "challenge"

    def __init__(self, hold_minority_exists: bool, pre_vote_rounds: List[Dict[str, Any]]):
        self.hold_minority_exists = hold_minority_exists
        self.pre_vote_rounds = pre_vote_rounds

    def build_prompt(self, agent, history) -> Tuple[str, str]:
        recap, step, _ = _protocol_recap(self.pre_vote_rounds, history, agent["name"], current_stages=("challenge",))
        framing = FORCEFUL_CHALLENGE_TEXT if self.hold_minority_exists else NEUTRAL_REAFFIRM_TEXT
        return _build_system_prompt(agent), CHALLENGE_NOW_PROMPT.format(recap=recap, step=step, framing=framing)

    def parse(self, raw) -> Dict[str, Any]:
        return parse_agent_response(raw)


class ChallengeAckStage:
    """S5 round 2: only when a HOLD minority persists after round 1, and only that minority takes part. If any of
    them still holds, the team decision is HOLD (the safeguard)."""

    name = "challenge_ack"

    def __init__(self, pre_vote_rounds: List[Dict[str, Any]]):
        self.pre_vote_rounds = pre_vote_rounds

    def build_prompt(self, agent, history) -> Tuple[str, str]:
        recap, step, _ = _protocol_recap(self.pre_vote_rounds, history, agent["name"],
                                         current_stages=("challenge_ack",))
        return (_join_nonempty(_task_and_facts(agent), CHALLENGE_ACK_FORMAT),
                CHALLENGE_ACK_USER_PROMPT.format(recap=recap, step=step))

    def parse(self, raw) -> Dict[str, Any]:
        return parse_challenge_ack(raw)
