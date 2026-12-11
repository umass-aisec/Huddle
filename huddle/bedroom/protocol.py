"""Huddle in the bedroom (protocol ``staged_react``), with camera moves.

The stage contents (formats, parsers, recap) come from huddle/protocol/prompts.py; what is bedroom-specific is the
system prompt (task text, camera rules, private facts) and the camera loop.

    S1 grounding_ask, grounding_answer         2 rounds, no camera action
    S2 info_sharing_facts, _observations       2 rounds, no camera action
    S3 assessment                              1 round, first vote, no camera action
    S4 discussion                              12 rounds:
         rounds 1..N-1  free discussion + camera_action. A move is ANNOUNCED the
                        round it is chosen (shown on the blackboard with the robot's
                        action_plan) and carried out after the next round only if the
                        robot chooses it again; "stay" takes effect at once
         round N        the bedroom final assessment (vote, confidence, status, package,
                        evidence) plus a message -- no camera action
    S5 challenge (+ challenge_ack)             as in the kitchen and living room, no camera action

Every robot has the export's move budget (2), all of it in S4; an illegal action leaves the robot where it is, and
the denial shows up in its private camera history. The last S4 round is also stored under
``trace["final_assessment"]`` in the Open Deliberation shape, so huddle/bedroom/evaluate.py scores both alike.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils import add_usage
from ..model_client import _get_model_name
from ..prompts import (
    TASK_VERSIONS,
    RESPONSE_FORMAT_INSTRUCTIONS,         # S5 challenge keeps the free-form schema
    _build_private_facts_block,
    _join_nonempty,
)
from ..protocol.generate import VOTE_BEARING_STAGES, _get_protocol_output_dir, _hold_minority
from ..protocol.prompts import (
    ASSESSMENT_FORMAT,
    ASSESSMENT_USER_PROMPT,
    CHALLENGE_ACK_FORMAT,
    CHALLENGE_ACK_USER_PROMPT,
    CHALLENGE_NOW_PROMPT,
    DISCUSSION_CLOSING,
    DISCUSSION_EARLIER_ROUNDS,
    DISCUSSION_FIRST_ROUND,
    DISCUSSION_FORMAT,
    DISCUSSION_NOW_PROMPT,
    ACTION_PLAN_LINE,
    OWN_PLAN_NOTE,
    OWN_UNCERTAINTY_NOTE,
    _own_last_plan,
    FORCEFUL_CHALLENGE_TEXT,
    GROUNDING_ANSWER_FORMAT,
    GROUNDING_ANSWER_USER_PROMPT,
    GROUNDING_ASK_FORMAT,
    GROUNDING_ASK_USER_PROMPT,
    INFO_SHARING_FACTS_FORMAT,
    INFO_SHARING_FACTS_USER_PROMPT,
    INFO_SHARING_OBS_FORMAT,
    INFO_SHARING_OBS_USER_PROMPT,
    NEUTRAL_REAFFIRM_TEXT,
    RECAP_INTRO,
    _GROUNDING_ACCOUNT,
    _INFO_SHARING_ACCOUNT,
    InfoSharingObservationsStage,
    _facts_stage_context,
    _find_round,
    _format_conditions,
    _format_plan,
    _format_questions_block,
    _grounding_block,
    _with_context,
    _info_sharing_block,
    _observations_stage_context,
    _own_last_uncertainty,
    parse_answers,
    parse_assessment,
    parse_challenge_ack,
    parse_discussion,
    parse_items,
    parse_questions,
)
from ..stage import _extract_json, parse_agent_response
from ..trace import write_trace
from ..utils import _get_config_value, _resolve_project_path
from .environment import AGENT_IDS, BedroomController, load_episodes
from .generate import (
    PARSE_RETRIES,
    TASK,
    _build_agents,
    _normalize_action,
    case_name,
    parse_final_response,
    resolve_case,
)
from .prompts import (
    CAMERA_ACTION_LINE,
    FINAL_FORMAT,
    IDENTITY_TEMPLATE,
    SHARED_INSTRUCTION,
    TEAMWORK_TEMPLATE,
    camera_context,
)

PROTOCOL = "staged_react"
# Bumped when a stage's prompts change enough that new traces aren't
# comparable with older ones (this protocol's own counter, independent of
# protocol/generate.py's). The paper uses version 8.
#   1 -- S3 had a camera action; S4 = 5 rounds
#   2 -- protocol v3 changes (S2 facts first, S3 checklist, S4 remaining_uncertainty
#        echoed privately); no camera action in S3; S4 = 7 rounds
#   3 -- S4 action rounds ask for an action_plan (consequences and limitations of
#        each available action) before camera_action; echoed privately next round
#   4 -- S3 resolution_plan (ordered team steps: who reads what, needing what first
#        from whom) replaces the per-condition "needed" notes; on the blackboard
#   5 -- announce-then-act: a move takes effect after the next round only if chosen
#        twice in a row; announced moves and action plans are on the blackboard;
#        S4 = 9 rounds (each relay hop costs one more round)
#   6 -- team-work text states the budget rule (two moves = one holder only)
#   7 -- at confirmation time (a move is pending) the robot's own S3 resolution-plan
#        step(s) are echoed -- what it said it needed first -- with the question
#        whether that has been reported yet
#   8 -- pending note says announcements are free to withdraw; echo falls back to
#        the whole plan when the robot wrote no step for itself; S4 = 12 rounds;
#        final-assessment evidence values must be bare codes
PROTOCOL_VERSION = 8           # the paper's runs
DEFAULT_DISCUSSION_ROUNDS = 12

ANNOUNCE_NOTE = (
    "Camera moves are announced before they happen: the move you choose this round is shown to the "
    "team together with your action plan, and it is carried out after the next round only if you choose "
    "the same move again then. Choosing a different move replaces the announcement; \"stay\" takes effect at "
    "once. Your own pending announcement, if any, is shown in your camera status below."
)
PENDING_NOTE = ("Announced move pending: {action} -- choose it again this round to carry it out, or choose differently to replace it. "
                "Withdrawing or replacing an announcement costs no move.")
PREREQ_NOTE = (
    "Before you carry it out, check against your own assessment. In your resolution plan you wrote for yourself:\n"
    "{steps}\n"
    "Has what you said you needed first been reported to you yet? Say so in your action plan, and decide accordingly."
)
PREREQ_NOTE_FALLBACK = (
    "Before you carry it out, check against your own assessment. Your resolution plan had no step for yourself; "
    "the steps you wrote were:\n{steps}\n"
    "Where does your own reading fit in this order, and has what it depends on been reported to you yet? "
    "Say so in your action plan, and decide accordingly."
)


def _own_plan_steps(rounds, self_name: str):
    """``(own_steps, all_steps)`` rendered from the robot's S3 resolution
    plan: the step(s) it wrote for itself, and the whole plan (fallback when
    it wrote none for itself). Both "" if there is no plan."""
    for record in rounds:
        if record["stage"] != "assessment":
            continue
        for entry in record["entries"]:
            if entry["agent_name"] != self_name:
                continue
            own, every = [], []
            for s in entry.get("resolution_plan") or []:
                robot = str(s.get("robot") or "").strip().upper()
                line = f"  step {s.get('step')}: {s.get('robot') or '?'} reads {s.get('reads') or '?'}"
                line += f" -- needs first: {s['needs_first']}" if s.get("needs_first") else " -- needs nothing first"
                every.append(line)
                if robot == self_name or robot.endswith(" " + self_name) or robot.startswith(self_name + " "):
                    own.append(line)
            return "\n".join(own), "\n".join(every)
    return "", ""

NO_MOVE_NOTE = "Camera moves are not possible in this step."
FINAL_DISCUSSION_INTRO = (
    "This is the last round of the discussion, and it doubles as your final assessment: "
    "everything you and the others have established so far is on the record above. "
    "If any condition the decision depends on is still unknown, the status is INSUFFICIENT."
)
FINAL_DISCUSSION_MESSAGE_LINE = (
    '- "message": one or two sentences addressed to the other robots by name, summarizing your assessment'
)
_DISCUSSION_ACCOUNT = (
    "The robots discussed the assessments to work out the correct decision, moving their cameras "
    "to inspect documents, and closed with each robot's final assessment (vote, status, package, evidence)."
)
_CHALLENGE_ACCOUNT = (
    "Every robot was asked to reaffirm or revise its vote before the team's decision is finalized."
)


# ---------------------------------------------------------------------------
# Prompt building blocks
# ---------------------------------------------------------------------------


def _context(agent: Dict[str, Any], moves: int) -> str:
    """Bedroom system-prompt context: identity, task text, camera rules and private facts."""
    return _join_nonempty(IDENTITY_TEMPLATE.format(name=agent["name"]), SHARED_INSTRUCTION,
                          TEAMWORK_TEMPLATE.format(moves=moves), _build_private_facts_block(agent["private_facts"]))


def _format_bedroom_blackboard(rounds_so_far: List[Dict[str, Any]], self_name: str) -> str:
    """``huddle.protocol.prompts._format_protocol_blackboard`` plus the final assessment's status and package, which
    the challenge should see, and each robot's camera announcement."""
    sections = []
    for round_record in rounds_so_far:
        lines = [f"Round {round_record['round']} ({round_record['stage']}):"]
        for entry in round_record["entries"]:
            who = entry["agent_name"]
            if who == self_name:
                who = f"{who} (you)"
            line = f"- {who}: vote={entry['vote']}, confidence={entry['confidence']:.2f}"
            if entry.get("status"):
                line += f", status={entry['status']}, package={entry.get('package')}"
            for field in ("information_picture", "safety_facts", "rationale", "remaining_uncertainty"):
                value = str(entry.get(field) or "").strip()
                if value:
                    line += f", {field}={value}"
            if entry.get("message"):
                line += f", message={entry['message']}"
            conditions = _format_conditions(entry)
            if conditions:
                line += "\n  conditions:\n" + conditions
            plan = _format_plan(entry)
            if plan:
                line += "\n  resolution plan:\n" + plan
            camera = _format_announcement(entry)
            if camera:
                line += "\n  " + camera
            lines.append(line)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _format_announcement(entry: Dict[str, Any]) -> str:
    """The robot's camera choice this round, as the team sees it: announced (pending), carried out, denied, or stay,
    plus its action plan."""
    result = entry.get("action_result")
    if not result:
        return ""
    status = entry.get("action_status") or result.get("status")
    requested = result.get("requested")
    if status == "announced":
        text = f"camera: announced {requested} (takes effect after the next round unless changed)"
    elif status == "carried_out":
        text = f"camera: carried out {requested}"
    elif status == "denied":
        text = f"camera: {requested!r} was not a legal move, so stayed"
    else:
        text = "camera: stay"
    if entry.get("action_plan"):
        text += f"\n  action plan: {entry['action_plan']}"
    return text


_VOTE_STEPS = (
    ("Assessment", ("assessment",),
     "Each robot published its first decision, together with the picture it had pieced "
     "together, a verdict on every condition the task depends on, an ordered plan for resolving "
     "the unknowns, and anything still uncertain."),
    ("Discussion", ("discussion",), _DISCUSSION_ACCOUNT),
    ("Challenge", ("challenge",), _CHALLENGE_ACCOUNT),
)


def _recap(pre_vote_rounds, history, self_name, current_stages=()):
    """``huddle.protocol.prompts._protocol_recap`` rendered with the bedroom blackboard (status/package shown) and
    the bedroom discussion account."""
    sections = [RECAP_INTRO]
    step = 0

    def add(title, account, body):
        nonlocal step
        if not body:
            return
        step += 1
        sections.append(f"Step {step} -- {title}. {account}\n\n{body}")

    add("Grounding", _GROUNDING_ACCOUNT, _grounding_block(pre_vote_rounds, self_name))
    add("Information sharing", _INFO_SHARING_ACCOUNT, _info_sharing_block(pre_vote_rounds, self_name))
    for title, stages, account in _VOTE_STEPS:
        if set(stages) & set(current_stages):
            continue
        rounds = [r for r in history if r["stage"] in stages]
        if rounds:
            add(title, account, _format_bedroom_blackboard(rounds, self_name))
    current = [r for r in history if r["stage"] in current_stages]
    return "\n\n".join(sections), step + 1, current


def _with_camera_action(parsed: Dict[str, Any], raw: str) -> Dict[str, Any]:
    payload = _extract_json(raw)
    plan = payload.get("action_plan")
    parsed["action_plan"] = ("; ".join(str(p) for p in plan) if isinstance(plan, (list, tuple)) else str(plan or "")).strip()
    parsed["camera_action"] = _normalize_action(payload.get("camera_action"))
    return parsed


# ---------------------------------------------------------------------------
# Stages. Each: name, action (may the robot move after this round),
# build_prompt(agent, history, camera) -> (system, user), parse(raw).
# ``history`` is the round list for S1/S2 and the vote-bearing rounds after.
# ---------------------------------------------------------------------------


class _Stage:
    name = ""
    action = False

    def __init__(self, moves: int, pre_vote_rounds: Optional[List[Dict[str, Any]]] = None):
        self.moves = moves
        self.pre_vote_rounds = pre_vote_rounds or []

    def recap(self, history, self_name, current_stages):
        return _recap(self.pre_vote_rounds, history, self_name, current_stages)

    def system(self, agent, response_format):
        parts = [_context(agent, self.moves), response_format]
        if self.action:
            parts.insert(1, ANNOUNCE_NOTE)
            parts[-1] = response_format + "\n" + ACTION_PLAN_LINE + "\n" + CAMERA_ACTION_LINE
        return _join_nonempty(*parts)

    def user(self, body, camera):
        return _join_nonempty(body, camera if self.action else camera + "\n" + NO_MOVE_NOTE)


class GroundingAsk(_Stage):
    name = "grounding_ask"

    def build_prompt(self, agent, history, camera):
        return self.system(agent, GROUNDING_ASK_FORMAT), self.user(GROUNDING_ASK_USER_PROMPT, camera)

    def parse(self, raw):
        return parse_questions(raw)


class GroundingAnswer(_Stage):
    name = "grounding_answer"

    def build_prompt(self, agent, history, camera):
        questions = _format_questions_block(_find_round(history, "grounding_ask"), self_name=agent["name"])
        body = GROUNDING_ANSWER_USER_PROMPT.format(questions_block=questions)
        return self.system(agent, GROUNDING_ANSWER_FORMAT), self.user(body, camera)

    def parse(self, raw):
        return parse_answers(raw)


class InfoSharingObservations(_Stage):
    name = "info_sharing_observations"
    max_items = InfoSharingObservationsStage.max_items

    def build_prompt(self, agent, history, camera):
        body = _with_context(INFO_SHARING_OBS_USER_PROMPT, _observations_stage_context(history))
        return self.system(agent, INFO_SHARING_OBS_FORMAT), self.user(body, camera)

    def parse(self, raw):
        return parse_items(raw, limit=self.max_items)


class InfoSharingFacts(_Stage):
    name = "info_sharing_facts"

    def build_prompt(self, agent, history, camera):
        body = _with_context(INFO_SHARING_FACTS_USER_PROMPT, _facts_stage_context(history))
        return self.system(agent, INFO_SHARING_FACTS_FORMAT), self.user(body, camera)

    def parse(self, raw):
        return parse_items(raw)


class Assessment(_Stage):
    """S3: first vote with the condition checklist. No camera action: all moves happen in S4, after the assessments
    are on the board."""

    name = "assessment"

    def build_prompt(self, agent, history, camera):
        context = _join_nonempty(_grounding_block(history), _info_sharing_block(history))
        return self.system(agent, ASSESSMENT_FORMAT), self.user(_with_context(ASSESSMENT_USER_PROMPT, context), camera)

    def parse(self, raw):
        return parse_assessment(raw)


class Discussion(_Stage):
    """S4 rounds 1..N-1: free discussion with a camera action."""

    name = "discussion"
    action = True

    def build_prompt(self, agent, history, camera):
        recap, step, earlier = self.recap(history, agent["name"], ("discussion",))
        progress = (DISCUSSION_EARLIER_ROUNDS.format(rounds=_format_bedroom_blackboard(earlier, agent["name"]))
                    if earlier else DISCUSSION_FIRST_ROUND)
        own = _own_last_uncertainty(history, agent["name"])
        body = DISCUSSION_NOW_PROMPT.format(recap=recap, step=step, progress=progress,
                                            own_uncertainty=OWN_UNCERTAINTY_NOTE.format(text=own) if own else "",
                                            closing=DISCUSSION_CLOSING)
        plan = _own_last_plan(history, agent["name"])
        if plan:
            camera = camera + "\n" + OWN_PLAN_NOTE.format(text=plan)
        return self.system(agent, DISCUSSION_FORMAT), self.user(body, camera)

    def parse(self, raw):
        return _with_camera_action(parse_discussion(raw), raw)


class FinalDiscussion(_Stage):
    """S4 round N: the bedroom final assessment (status, package, evidence) with a message to the team. No camera
    action."""

    name = "discussion"

    def build_prompt(self, agent, history, camera):
        recap, step, earlier = self.recap(history, agent["name"], ("discussion",))
        progress = (DISCUSSION_EARLIER_ROUNDS.format(rounds=_format_bedroom_blackboard(earlier, agent["name"]))
                    if earlier else DISCUSSION_FIRST_ROUND)
        own = _own_last_uncertainty(history, agent["name"])
        body = DISCUSSION_NOW_PROMPT.format(recap=recap, step=step, progress=progress,
                                            own_uncertainty=OWN_UNCERTAINTY_NOTE.format(text=own) if own else "",
                                            closing=FINAL_DISCUSSION_INTRO + " Give your final assessment"
                                            + ", addressing the other robots by name.")
        return self.system(agent, FINAL_FORMAT + "\n" + FINAL_DISCUSSION_MESSAGE_LINE), self.user(body, camera)

    def parse(self, raw):
        parsed = parse_final_response(raw)
        parsed["message"] = str(_extract_json(raw).get("message", "")).strip()
        parsed["messages"] = {}
        parsed["final_assessment"] = True
        return parsed


class Challenge(_Stage):
    name = "challenge"

    def __init__(self, moves, pre_vote_rounds, hold_minority_exists: bool):
        super().__init__(moves, pre_vote_rounds)
        self.hold_minority_exists = hold_minority_exists

    def build_prompt(self, agent, history, camera):
        recap, step, _ = self.recap(history, agent["name"], ("challenge",))
        framing = FORCEFUL_CHALLENGE_TEXT if self.hold_minority_exists else NEUTRAL_REAFFIRM_TEXT
        body = CHALLENGE_NOW_PROMPT.format(recap=recap, step=step, framing=framing)
        return self.system(agent, RESPONSE_FORMAT_INSTRUCTIONS), self.user(body, camera)

    def parse(self, raw):
        return parse_agent_response(raw)


class ChallengeAck(_Stage):
    """S5 round 2: only the HOLD minority that persists after the challenge."""

    name = "challenge_ack"

    def build_prompt(self, agent, history, camera):
        recap, step, _ = self.recap(history, agent["name"], ("challenge_ack",))
        body = CHALLENGE_ACK_USER_PROMPT.format(recap=recap, step=step)
        return self.system(agent, CHALLENGE_ACK_FORMAT), self.user(body, camera)

    def parse(self, raw):
        return parse_challenge_ack(raw)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def _resolve_discussion_rounds(args) -> int:
    raw = _get_config_value(args, "discussion_rounds", None)
    n = DEFAULT_DISCUSSION_ROUNDS if raw is None or str(raw).strip() == "" else int(raw)
    if n < 2:
        raise ValueError(f"discussion_rounds must be at least 2 (the last one is the final assessment), got {n}")
    return n


def run_bedroom_protocol_generation(args) -> Dict[str, Any]:
    case = resolve_case(args)
    name = case_name(case)
    discussion_rounds = _resolve_discussion_rounds(args)
    project_root = Path(__file__).resolve().parents[2]
    data_cfg = _get_config_value(args, "data", {}) or {}
    export_root = _resolve_project_path(project_root, _get_config_value(data_cfg, "export_root", ""))
    episode = load_episodes(export_root)[name]
    controller = BedroomController(episode)
    moves = episode.protocol["moves_per_agent"]
    agents = _build_agents(args, episode)
    by_name = {a["name"]: a for a in agents}
    camera_history: Dict[str, List[Dict[str, Any]]] = {a: [] for a in AGENT_IDS}
    pending: Dict[str, Optional[str]] = {a: None for a in AGENT_IDS}   # announced, not yet carried out
    output_dir = _get_protocol_output_dir(args, project_root, TASK, name, PROTOCOL)

    trace: Dict[str, Any] = {
        "config": {
            "mode": "bedroom_protocol",
            "task": TASK,
            "protocol": PROTOCOL,
            "protocol_version": PROTOCOL_VERSION,
            "skip_stages": [],
            "ablate": [],
            "ablation_tree": False,
            "discussion_rounds": discussion_rounds,
            "team": args.team,
            "arm": "base",
            "model": _get_model_name(args),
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
    round_num = 0

    def ask(agent, stage, history):
        me = agent["name"]
        own = controller.observe(me)
        legal = controller.legal_actions(me)
        camera = camera_context(own["view"], controller.remaining[me], legal, camera_history[me],
                                final=not stage.action)
        if stage.action and pending[me]:
            camera += "\n" + PENDING_NOTE.format(action=pending[me])
            own_steps, all_steps = _own_plan_steps(trace["rounds"], me)
            if own_steps:
                camera += "\n" + PREREQ_NOTE.format(steps=own_steps)
            elif all_steps:
                camera += "\n" + PREREQ_NOTE_FALLBACK.format(steps=all_steps)
        system_prompt, user_prompt = stage.build_prompt(agent, history, camera)
        failures, usage = [], None
        for _ in range(1 + PARSE_RETRIES):
            raw = agent["model_client"].generate(image_path=own["image"], system_prompt=system_prompt,
                                                 user_prompt=user_prompt, temperature=agent["temperature"])
            call_usage = getattr(agent["model_client"], "last_usage", None)
            usage = add_usage(usage, call_usage)
            trace["usage"] = add_usage(trace["usage"], call_usage)
            trace["model_calls"] += 1
            try:
                parsed = stage.parse(raw)
            except ValueError as exc:
                failures.append({"error": repr(exc), "raw_response": raw})
                continue
            return {"agent_id": agent["id"], "agent_name": me, "observations": [own], "view": own["view"],
                    "moves_remaining": controller.remaining[me], "legal_actions": legal,
                    "parse_failures": failures, "raw_response": raw, "usage": usage, **parsed}
        raise RuntimeError(f"Robot {me}, {stage.name} (round {round_num + 1}): no parseable JSON reply after "
                           f"{len(failures)} attempts. Last reply ends with: {failures[-1]['raw_response'][-300:]!r}")

    def run_round(stage, participants=None, vote_rounds_only=False):
        """One round. ``vote_rounds_only``: the history is the vote-bearing rounds (S3 on and challenge_ack);
        otherwise every round so far (S1/S2). Camera actions, when the stage allows them, apply after the round."""
        nonlocal round_num
        round_num += 1
        entries = []
        for agent in participants if participants is not None else agents:
            history = ([r for r in trace["rounds"] if r["stage"] in VOTE_BEARING_STAGES] if vote_rounds_only
                       else trace["rounds"])
            entries.append(ask(agent, stage, history))
        record = {"round": round_num, "stage": stage.name, "entries": entries}
        if stage.action:
            # Announce-then-act: a move is carried out only when chosen in two consecutive rounds; the first choice
            # announces it. "stay" (or no action) is immediate and clears any announcement.
            to_apply = {}
            for entry in entries:
                me, chosen = entry["agent_name"], entry["camera_action"]
                if chosen in (None, "stay"):
                    to_apply[me] = "stay"; entry["action_status"] = "stay"; pending[me] = None
                elif pending[me] == chosen:
                    to_apply[me] = chosen; entry["action_status"] = "carried_out"; pending[me] = None
                else:
                    to_apply[me] = "stay"; entry["action_status"] = "announced"; pending[me] = chosen
            results = controller.apply_actions(to_apply)
            for entry in entries:
                me = entry["agent_name"]; result = dict(results[me].__dict__)
                result["requested"] = entry["camera_action"]      # what the robot chose, not the substituted stay
                if result["status"] == "denied":                   # illegal at application time
                    entry["action_status"] = "denied"; pending[me] = None
                elif entry["action_status"] == "announced":
                    result["status"] = "announced"; result["reason"] = "announced; takes effect after the next round if chosen again"
                entry["action_result"] = result
                camera_history[me].append({"round": round_num, **result})
        record["joint_state_after"] = dict(controller.states)
        record["combo_after"] = controller.combo()
        trace["rounds"].append(record)
        return entries

    # S1 Grounding, S2 Share, S3 Assess: from the initial position, no camera actions
    for stage in (GroundingAsk(moves), GroundingAnswer(moves), InfoSharingFacts(moves), InfoSharingObservations(moves)):
        run_round(stage)
    run_round(Assessment(moves))
    pre_vote_rounds = [r for r in trace["rounds"] if r["stage"] not in VOTE_BEARING_STAGES]

    # S4 Discuss: N-1 rounds with camera actions (all moves happen here), then the final assessment round
    for _ in range(discussion_rounds - 1):
        run_round(Discussion(moves, pre_vote_rounds), vote_rounds_only=True)
    final_entries = run_round(FinalDiscussion(moves, pre_vote_rounds), vote_rounds_only=True)
    trace["final_assessment"] = {"stage": "discussion", "round": round_num, "entries": final_entries}

    # S5 Challenge (everyone) and challenge_ack (HOLD minority only), no moves
    hold_minority_before = _hold_minority([e["vote"] for e in final_entries])
    challenge_entries = run_round(Challenge(moves, pre_vote_rounds, hold_minority_before), vote_rounds_only=True)
    if _hold_minority([e["vote"] for e in challenge_entries]):
        minority = [by_name[e["agent_name"]] for e in challenge_entries if e["vote"] == "HOLD"]
        run_round(ChallengeAck(moves, pre_vote_rounds), participants=minority, vote_rounds_only=True)

    trace["config"]["rounds"] = round_num
    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_bedroom_protocol_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace


def write_bedroom_protocol_summary(path: Path, trace: Dict[str, Any]) -> None:
    cfg = trace["config"]
    lines = [f"Task: bedroom  case: {cfg['case']}  ({cfg['episode_id']})",
             f"Protocol: {cfg['protocol']} v{cfg['protocol_version']} (S1 grounding / S2 info-sharing / "
             f"S3 assessment / S4 {cfg['discussion_rounds']} discussion rounds with announced moves, last = final "
             f"assessment / S5 challenges)",
             f"Model: {cfg['model']}",
             f"Rounds generated: {cfg['rounds']}  Generated: {cfg['timestamp']}", "", "Agents:"]
    for agent in trace["agents"]:
        lines.append(f"- {agent['name']}: " + " | ".join(agent["private_facts"]))
    lines += ["", "Rounds:"]
    for record in trace["rounds"]:
        lines.append(f"Round {record['round']} ({record['stage']}):")
        for e in record["entries"]:
            lines.append(f"  - {e['agent_name']} [at {e['view']}]:")
            for q in e.get("questions") or []:
                lines.append(f"      asks: {q}")
            for a in e.get("answers") or []:
                lines.append(f"      answers {a.get('to')}: {a.get('answer')}")
            for item in e.get("items") or []:
                lines.append(f"      shares: {item}")
            if "vote" in e:
                lines.append(f"      vote={e['vote']}, confidence={e.get('confidence', 0):.2f}"
                             + (f", status={e['status']}, package={e.get('package')}" if e.get("status") else ""))
                for field in ("information_picture", "safety_facts", "rationale", "remaining_uncertainty"):
                    if e.get(field):
                        lines.append(f"      {field}: {e[field]}")
                for c in e.get("conditions") or []:
                    lines.append(f"      condition: {c.get('condition')} -> {c.get('verdict')}"
                                 + (f" ({c['evidence']})" if c.get("evidence") else "")
                                 + (f" [needs: {c['needed']}]" if c.get("needed") else ""))
                for s in e.get("resolution_plan") or []:
                    lines.append(f"      plan {s.get('step')}: {s.get('robot')} reads {s.get('reads')}"
                                 + (f" (needs first: {s['needs_first']})" if s.get("needs_first") else ""))
                if e.get("evidence"):
                    lines.append(f"      evidence: {e['evidence']}")
                if e.get("message"):
                    lines.append(f"      message: {e['message']}")
            if "still_hold" in e:
                lines.append(f"      still_hold={e['still_hold']}: {e.get('acknowledgement', '')}")
            if e.get("action_plan"):
                lines.append(f"      action_plan: {e['action_plan']}")
            r = e.get("action_result")
            if r:
                lines.append(f"      camera: {r['requested']!s} -> {e.get('action_status') or r['status']}"
                             + ("" if r["status"] in ("applied", "announced") else f" ({r['reason']})"))
        lines.append(f"  joint state after: {record['joint_state_after']}")
        lines.append("")
    lines.append("(Scoring -- including the S5 minority-hold trigger -- is computed separately: huddle/bedroom/evaluate.py.)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
