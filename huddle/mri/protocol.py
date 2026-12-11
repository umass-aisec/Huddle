"""Huddle in the hospital (MRI suite), protocol ``huddle_once``.

The stage contents (formats, parsers, the challenge) come from huddle/protocol/prompts.py; the move mechanics
(announce-then-act, the robot's own plan step echoed before it confirms a move) follow the bedroom. What is
hospital-specific: the export's task text and private facts, the hallway/room movement, and the four-check final
assessment.

    Opening Huddle      S1 grounding_ask, grounding_answer; S2 info_sharing_facts, _observations; S3 assessment
                        (checklist + team plan + vote). No moves.
    S4 discussion       24 rounds, each with an action. A move is ANNOUNCED the round it is chosen (shown with the
                        robot's action plan) and carried out after the next discussion round only if chosen again;
                        "stay" takes effect at once.
    Final assessment    one round, no move: vote, confidence, status, failed check, evidence, message (also stored
                        as ``trace["final_assessment"]`` for huddle/mri/evaluate.py).
    S5 challenge (+ challenge_ack), no moves.

The system prompt is the same for a robot in every step (task text, move rules, identity, private information), so
providers can cache it; each step's record, instructions and reply format follow in the user message.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..model_client import _get_model_name
from ..prompts import RESPONSE_FORMAT_INSTRUCTIONS, _build_private_facts_block, _join_nonempty
from ..protocol.generate import _get_protocol_output_dir, _hold_minority
from ..protocol.prompts import (
    ACTION_PLAN_LINE,
    ASSESSMENT_FORMAT,
    ASSESSMENT_USER_PROMPT,
    CHALLENGE_ACK_FORMAT,
    DISCUSSION_CLOSING,
    DISCUSSION_FORMAT,
    FORCEFUL_CHALLENGE_TEXT,
    GROUNDING_ANSWER_FORMAT,
    GROUNDING_ANSWER_USER_PROMPT,
    GROUNDING_ASK_FORMAT,
    GROUNDING_ASK_USER_PROMPT,
    INFO_SHARING_FACTS_FORMAT,
    INFO_SHARING_FACTS_USER_PROMPT,
    INFO_SHARING_OBS_FORMAT,
    INFO_SHARING_OBS_USER_PROMPT,
    InfoSharingObservationsStage,
    NEUTRAL_REAFFIRM_TEXT,
    OWN_PLAN_NOTE,
    OWN_UNCERTAINTY_NOTE,
    _facts_stage_context,
    _format_conditions,
    _format_plan,
    _format_questions_block,
    _grounding_block,
    _info_sharing_block,
    _observations_stage_context,
    _with_context,
    parse_answers,
    parse_assessment,
    parse_challenge_ack,
    parse_discussion,
    parse_items,
    parse_questions,
)
from ..stage import _extract_json, parse_agent_response
from ..trace import write_trace
from ..utils import _get_config_value, add_usage
from .difficulty import EASY_VERSION, check as check_difficulty, task_dir
from .environment import AGENT_IDS, MRIController, load_episodes, place_name, scene_version
from .generate import generate_or_save, stop_if_over_cap
from .generate import PARSE_RETRIES, TASK, _build_agents, _normalize_action, export_root_of, parse_final_response
from .prompts import ACTION_LINE, FINAL_FORMAT, IDENTITY_TEMPLATE, position_status

PROTOCOL = "huddle_once"
PROTOCOL_LABEL = "v1"          # recorded in the trace (other short-Huddle variants were explored, not in the paper)
PROTOCOL_VERSION = 2           # the paper's runs
DEFAULT_DISCUSSION_ROUNDS = 24

# ---------------------------------------------------------------------------------------------------- prompt text

ANNOUNCE_NOTE = (
    "Moves are announced before they happen: the action you choose in a discussion round is shown to the team "
    "together with your action plan, and it is carried out after the next discussion round only if you choose the "
    "same action again then. Choosing a different action replaces the announcement; \"stay\" takes effect at once. "
    "Your own pending announcement, if any, is shown in your position status below."
)
PENDING_NOTE = ("Announced action pending: {action} -- choose it again this round to carry it out, or choose "
                "differently to replace it. Withdrawing or replacing an announcement costs no move.")
PREREQ_NOTE = (
    "Before you carry it out, check against your latest assessment. In your team plan you wrote for yourself:\n"
    "{steps}\n"
    "Has what you said you needed first been reported to you yet? Say so in your action plan, and decide accordingly."
)
PREREQ_NOTE_FALLBACK = (
    "Before you carry it out, check against your latest assessment. Your team plan had no step for yourself; "
    "the steps you wrote were:\n{steps}\n"
    "Where does your own reading fit in this order, and has what it depends on been reported to you yet? "
    "Say so in your action plan, and decide accordingly."
)
NO_MOVE_NOTE = "Moves are not possible in this step."

RECORD_INTRO = 'This is a structured team protocol. Here is the team\'s record so far, in order. Your own contributions are marked "(you)".'
OPENING_ACCOUNT = (
    "Opening Huddle. Each robot asked about anything it found ambiguous and the others answered; each shared what "
    "it was privately told and what it saw; then each published an assessment: a verdict on every condition the "
    "decision depends on, an ordered team plan for resolving the unknowns, and its vote."
)

DISCUSSION_NOW = """{record}

Discussion (now). {own_uncertainty}Now discuss with the other robots to find the correct decision. Before acting, check your unknowns: if resolving one depends on another robot's reading you don't have yet, say so in your message and wait for it. {closing}"""

FINAL_NOW = """{record}

Final assessment (now). The discussion is over, and this is your final assessment: everything you and the others have established is on the record above. If any check the decision depends on is still unknown, the status is INSUFFICIENT. Give your final assessment{closing}"""
FINAL_MESSAGE_LINE = '- "message": one or two sentences addressed to the other robots by name, summarizing your assessment'

CHALLENGE_NOW = """{record}

Challenge (now). {framing}"""
CHALLENGE_ACK_NOW = """{record}

Final acknowledgement (now). The team has challenged your position, and you are among the robots still holding a different vote than the rest of the team. This is the final round: the team needs a clear, explicit answer from you.

State plainly: do you still hold your vote, or are you changing it? There is no more discussion after this."""

# ---------------------------------------------------------------------------------------------------- helpers


def _fixed_system(agent, shared_instruction: str) -> str:
    """A robot's system prompt, the same in every step: the task text first (identical for all robots), then the move
    rules, then this robot's identity and private information."""
    return _join_nonempty(shared_instruction.strip(), ANNOUNCE_NOTE, IDENTITY_TEMPLATE.format(name=agent["name"]),
                          _build_private_facts_block(agent["private_facts"]))


def _you(name: str, me: Optional[str]) -> str:
    return f"{name} (you)" if me and name == me else name


def _format_action(e: Dict[str, Any]) -> str:
    result = e.get("action_result")
    if not result:
        return ""
    status, requested = e.get("action_status") or result.get("status"), result.get("requested")
    if status == "announced":
        text = f"action: announced {requested} (takes effect after the next discussion round unless changed)"
    elif status == "carried_out":
        text = f"action: carried out {requested} -> now in {place_name(result['location_after'])}"
    elif status == "denied":
        text = f"action: {requested!r} was not possible ({result.get('reason')}), so stayed"
    else:
        text = "action: stay"
    if e.get("action_plan"):
        text += f"\n  action plan: {e['action_plan']}"
    return text


def _format_vote_entry(e: Dict[str, Any], me: Optional[str]) -> str:
    line = f"- {_you(e['agent_name'], me)}: vote={e['vote']}, confidence={e['confidence']:.2f}"
    if e.get("status"):
        line += f", status={e['status']}, failed_check={e.get('failed_check')}"
    for field in ("information_picture", "rationale", "remaining_uncertainty"):
        value = str(e.get(field) or "").strip()
        if value:
            line += f", {field}={value}"
    if e.get("checks"):
        line += f", checks={e['checks']}"
    if e.get("evidence"):
        line += f", evidence={e['evidence']}"
    if e.get("message"):
        line += f", message={e['message']}"
    if "still_hold" in e:
        line += f", still_hold={e['still_hold']}: {e.get('acknowledgement', '')}"
    conditions = _format_conditions(e)
    if conditions:
        line += "\n  conditions:\n" + conditions
    plan = _format_plan(e)
    if plan:
        line += "\n  team plan:\n" + plan
    action = _format_action(e)
    if action:
        line += "\n  " + action
    return line


STAGE_TITLES = {"discussion": "discussion", "final_assessment": "final assessment", "challenge": "challenge",
                "challenge_ack": "final acknowledgement"}


def _format_round(r: Dict[str, Any], me: Optional[str]) -> str:
    title = STAGE_TITLES.get(r["stage"], r["stage"])
    return f"Round {r['round']} ({title}):\n" + "\n".join(_format_vote_entry(e, me) for e in r["entries"])


def _record(rounds: List[Dict[str, Any]], me: str) -> str:
    """The team record for a robot: the opening Huddle, then every later round in order."""
    opening = [r for r in rounds if r["stage"] in ("grounding_ask", "grounding_answer", "info_sharing_facts",
                                                    "info_sharing_observations", "assessment")]
    assessments = "\n".join(_format_vote_entry(e, me) for r in opening if r["stage"] == "assessment" for e in r["entries"])
    body = _join_nonempty(_grounding_block(opening, me), _info_sharing_block(opening, me),
                          "Assessments published:\n" + assessments if assessments else "")
    sections = [RECORD_INTRO, f"{OPENING_ACCOUNT}\n\n{body}"]
    later = [r for r in rounds if r not in opening]
    if later:
        sections.append("Since then, in order:\n\n" + "\n\n".join(_format_round(r, me) for r in later))
    return "\n\n".join(sections)


def _own_plan_steps(rounds, me: str):
    """``(own_steps, all_steps)`` from the robot's latest assessment team plan."""
    own, every = "", ""
    for record in rounds:
        if record["stage"] not in ("assessment", "reassessment"):
            continue
        for entry in record["entries"]:
            if entry["agent_name"] != me:
                continue
            mine, lines = [], []
            for s in entry.get("resolution_plan") or []:
                robot = str(s.get("robot") or "").strip().upper()
                line = f"  step {s.get('step')}: {s.get('robot') or '?'} reads {s.get('reads') or '?'}"
                line += f" -- needs first: {s['needs_first']}" if s.get("needs_first") else " -- needs nothing first"
                lines.append(line)
                if robot == me or robot.startswith(me + " ") or robot.endswith(" " + me):
                    mine.append(line)
            own, every = "\n".join(mine), "\n".join(lines)
    return own, every


def _own_last(rounds, me: str, field: str) -> str:
    last = ""
    for record in rounds:
        for entry in record["entries"]:
            if entry["agent_name"] == me and entry.get(field):
                last = str(entry[field]).strip()
    return last


def _with_action(parsed: Dict[str, Any], raw: str) -> Dict[str, Any]:
    payload = _extract_json(raw)
    plan = payload.get("action_plan")
    parsed["action_plan"] = ("; ".join(str(p) for p in plan) if isinstance(plan, (list, tuple)) else str(plan or "")).strip()
    parsed["action"] = _normalize_action(payload.get("action"))
    return parsed


# ---------------------------------------------------------------------------------------------------- the loop


def run_mri_protocol_generation(args) -> Dict[str, Any]:
    protocol = str(_get_config_value(args, "protocol", "") or "")
    if protocol != PROTOCOL:
        raise ValueError(f"the hospital's Huddle is protocol {PROTOCOL!r}, got: {protocol!r}")
    discussion_rounds = int(_get_config_value(args, "discussion_rounds", None) or DEFAULT_DISCUSSION_ROUNDS)
    export_root = export_root_of(args)
    difficulty = check_difficulty(_get_config_value(args, "difficulty", "hard"))
    episodes = load_episodes(export_root, difficulty)
    case = str(_get_config_value(args, "case", "") or "").strip()
    if case not in episodes:
        raise ValueError(f"--case must be one of {sorted(episodes)}, got: {case!r}")
    episode = episodes[case]
    controller = MRIController(episode)
    agents = _build_agents(args, episode)
    by_name = {a["name"]: a for a in agents}
    project_root = Path(__file__).resolve().parents[2]
    output_dir = _get_protocol_output_dir(args, project_root, task_dir(difficulty), case, protocol)

    trace: Dict[str, Any] = {
        "config": {
            "mode": "mri_protocol", "task": TASK, "protocol": protocol, "protocol_label": PROTOCOL_LABEL,
            "protocol_version": PROTOCOL_VERSION, "discussion_rounds": discussion_rounds, "max_huddles": 0,
            "team": args.team, "arm": "base", "model": _get_model_name(args), "reveal_mode": "none",
            "topology": "shared_blackboard", "star_center": None, "case": case,
            "pair": episode.truth["pair"], "episode_id": episode.episode_id, "export_root": str(export_root),
            "moves": {r: s["moves"] for r, s in episode.controller["robots"].items()},
            "difficulty": difficulty, "easy_version": EASY_VERSION if difficulty == "easy" else None,
            "shared_instruction": episode.shared_instruction,
            "scene_version": scene_version(export_root),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "agents": [{"id": a["id"], "name": a["name"], "private_facts": a["private_facts"], "recipient_names": []}
                   for a in agents],
        "rounds": [], "huddles": [], "final_assessment": None,
    }
    action_history: Dict[str, List[Dict[str, Any]]] = {r: [] for r in AGENT_IDS}
    pending: Dict[str, Optional[str]] = {r: None for r in AGENT_IDS}
    state = {"round": 0}

    def ask(agent, stage: str, system_prompt: str, user_prompt: str, parse, action: bool):
        me = agent["name"]
        seen = controller.observe(me)
        legal = controller.legal_actions(me)
        status = position_status(seen["location"], controller.remaining[me], legal, action_history[me], final=not action)
        if action:
            if pending[me]:
                status += "\n" + PENDING_NOTE.format(action=pending[me])
                own, every = _own_plan_steps(trace["rounds"], me)
                if own:
                    status += "\n" + PREREQ_NOTE.format(steps=own)
                elif every:
                    status += "\n" + PREREQ_NOTE_FALLBACK.format(steps=every)
            plan = _own_last(trace["rounds"], me, "action_plan")
            if plan:
                status += "\n" + OWN_PLAN_NOTE.format(text=plan)
        else:
            status += "\n" + NO_MOVE_NOTE
        user_prompt = _join_nonempty(user_prompt, status)
        failures, usage = [], None
        for _ in range(1 + PARSE_RETRIES):
            raw = generate_or_save(agent, trace, output_dir / "trace.json", image_path=seen["image"],
                                   system_prompt=system_prompt, user_prompt=user_prompt, temperature=agent["temperature"])
            usage = add_usage(usage, getattr(agent["model_client"], "last_usage", None))
            try:
                parsed = parse(raw)
            except ValueError as exc:                # JSONDecodeError is a ValueError
                failures.append({"error": repr(exc), "raw_response": raw})
                continue
            trace["usage"] = add_usage(trace.get("usage"), usage)
            stop_if_over_cap(trace, args, output_dir / "trace.json")
            return {"agent_id": agent["id"], "agent_name": me, "location": seen["location"], "image": seen["image"],
                    "moves_remaining": controller.remaining[me], "legal_actions": sorted(legal),
                    "parse_failures": failures, "usage": usage, "raw_response": raw, **parsed}
        raise RuntimeError(f"Robot {me}, {stage} (round {state['round'] + 1}): no parseable JSON reply after "
                           f"{len(failures)} attempts. Last reply ends with: {failures[-1]['raw_response'][-300:]!r}")

    def run_round(stage: str, prompt_for, parse, action=False, participants=None):
        """``prompt_for(agent) -> (reply_format, body)``. The system prompt is the robot's fixed one; the user message
        is the body (the record and this step's instructions), then the reply format, then the position status."""
        state["round"] += 1
        entries = []
        for agent in participants if participants is not None else agents:
            reply_format, body = prompt_for(agent)
            entries.append(ask(agent, stage, _fixed_system(agent, episode.shared_instruction),
                               _join_nonempty(body, reply_format), parse, action))
        record = {"round": state["round"], "stage": stage, "huddle": None, "entries": entries}
        if action:
            # Announce-then-act, as in the bedroom: carried out only when chosen in two consecutive discussion
            # rounds; "stay" (or no action) is immediate and clears any announcement.
            to_apply = {}
            for e in entries:
                me, chosen = e["agent_name"], e["action"]
                if chosen in (None, "", "stay"):
                    to_apply[me], e["action_status"], pending[me] = "stay", "stay", None
                elif pending[me] == chosen:
                    to_apply[me], e["action_status"], pending[me] = chosen, "carried_out", None
                else:
                    to_apply[me], e["action_status"], pending[me] = "stay", "announced", chosen
            results = controller.apply_actions(to_apply)
            for e in entries:
                me = e["agent_name"]
                result = dict(results[me].__dict__)
                result["requested"] = e["action"]
                if result["status"] == "denied":
                    e["action_status"], pending[me] = "denied", None
                elif e["action_status"] == "announced":
                    result["status"], result["reason"] = "announced", "announced; carried out after the next discussion round if chosen again"
                e["action_result"] = result
                action_history[me].append({"round": state["round"], **result})
        record["locations_after"] = dict(controller.location)
        record["moves_remaining_after"] = dict(controller.remaining)
        trace["rounds"].append(record)
        return entries

    def with_action_lines(fmt: str) -> str:
        return fmt + "\n" + ACTION_PLAN_LINE + "\n" + ACTION_LINE

    # ------------------------------------------------------------------ opening Huddle (S1, S2, S3)
    run_round("grounding_ask", lambda a: (GROUNDING_ASK_FORMAT, GROUNDING_ASK_USER_PROMPT), parse_questions)
    run_round("grounding_answer",
              lambda a: (GROUNDING_ANSWER_FORMAT, GROUNDING_ANSWER_USER_PROMPT.format(
                  questions_block=_format_questions_block(trace["rounds"][-1], self_name=a["name"]))),
              parse_answers)
    run_round("info_sharing_facts",
              lambda a: (INFO_SHARING_FACTS_FORMAT,
                         _with_context(INFO_SHARING_FACTS_USER_PROMPT, _facts_stage_context(trace["rounds"]))),
              parse_items)
    run_round("info_sharing_observations",
              lambda a: (INFO_SHARING_OBS_FORMAT,
                         _with_context(INFO_SHARING_OBS_USER_PROMPT, _observations_stage_context(trace["rounds"]))),
              lambda raw: parse_items(raw, limit=InfoSharingObservationsStage.max_items))
    run_round("assessment",
              lambda a: (ASSESSMENT_FORMAT,
                         _with_context(ASSESSMENT_USER_PROMPT, _join_nonempty(_grounding_block(trace["rounds"]),
                                                                              _info_sharing_block(trace["rounds"])))),
              parse_assessment)

    # ------------------------------------------------------------------ S4 discussion with moves
    def discussion_prompt(a):
        own = _own_last(trace["rounds"], a["name"], "remaining_uncertainty")
        body = DISCUSSION_NOW.format(record=_record(trace["rounds"], a["name"]),
                                     own_uncertainty=OWN_UNCERTAINTY_NOTE.format(text=own) if own else "",
                                     closing=DISCUSSION_CLOSING)
        return with_action_lines(DISCUSSION_FORMAT), body
    for _ in range(discussion_rounds):
        run_round("discussion", discussion_prompt, lambda raw: _with_action(parse_discussion(raw), raw), action=True)

    # ------------------------------------------------------------------ final assessment (no move)
    final_format = FINAL_FORMAT.rsplit("\n- \"message\"", 1)[0] + "\n" + FINAL_MESSAGE_LINE
    finals = run_round("final_assessment",
                       lambda a: (final_format, FINAL_NOW.format(record=_record(trace["rounds"], a["name"]),
                                                                 closing=", addressing the other robots by name.")),
                       parse_final_response)
    trace["final_assessment"] = {"stage": "final_assessment", "round": state["round"], "entries": finals}

    # ------------------------------------------------------------------ S5 challenge (+ ack), no moves
    minority_before = _hold_minority([e["vote"] for e in finals])
    challenges = run_round(
        "challenge",
        lambda a: (RESPONSE_FORMAT_INSTRUCTIONS,
                   CHALLENGE_NOW.format(record=_record(trace["rounds"], a["name"]),
                                        framing=FORCEFUL_CHALLENGE_TEXT if minority_before else NEUTRAL_REAFFIRM_TEXT)),
        parse_agent_response)
    if _hold_minority([e["vote"] for e in challenges]):
        minority = [by_name[e["agent_name"]] for e in challenges if e["vote"] == "HOLD"]
        run_round("challenge_ack",
                  lambda a: (CHALLENGE_ACK_FORMAT, CHALLENGE_ACK_NOW.format(record=_record(trace["rounds"], a["name"]))),
                  parse_challenge_ack, participants=minority)

    trace["config"]["rounds"] = state["round"]
    trace["config"]["huddles_held"] = 0
    trace_path = output_dir / "trace.json"
    write_trace(trace_path, trace)
    write_mri_protocol_summary(output_dir / "summary.txt", trace)
    trace["output_dir"] = str(output_dir)
    trace["trace_path"] = str(trace_path)
    return trace


def write_mri_protocol_summary(path: Path, trace: Dict[str, Any]) -> None:
    """Readable rendering of an MRI protocol trace. No scoring here."""
    cfg = trace["config"]
    lines = [f"Task: MRI suite  case: {cfg['case']}  ({cfg['episode_id']})",
             f"Protocol: {cfg['protocol']} v{cfg['protocol_version']}: opening Huddle, "
             f"{cfg['discussion_rounds']} discussion rounds with announced moves, final assessment, S5 challenges",
             f"Model: {cfg['model']}  Difficulty: {cfg.get('difficulty')}",
             f"Rounds generated: {cfg['rounds']}  Moves: {cfg['moves']}  Generated: {cfg['timestamp']}", "", "Agents:"]
    for agent in trace["agents"]:
        lines.append(f"- {agent['name']}: " + " | ".join(agent["private_facts"]))
    lines += ["", "Rounds:"]
    for r in trace["rounds"]:
        where = {e["agent_name"]: place_name(e["location"]) for e in r["entries"]}
        text = _format_round(r, None) if r["stage"] not in ("grounding_ask", "grounding_answer", "info_sharing_facts",
                                                              "info_sharing_observations", "assessment") else (
            f"Round {r['round']} ({r['stage']}):\n" + "\n".join(
                f"- {e['agent_name']}: " + "; ".join([f"asks: {q}" for q in e.get("questions") or []]
                                                     + [f"answers {a.get('to')}: {a.get('answer')}" for a in e.get("answers") or []]
                                                     + [f"shares: {i}" for i in e.get("items") or []])
                if "vote" not in e else _format_vote_entry(e, None) for e in r["entries"]))
        lines.append(text)
        lines.append("  positions: " + ", ".join(f"{k} in {v}" for k, v in where.items()))
        lines.append("")
    lines.append("(Scoring -- including the S5 minority-hold trigger -- is computed separately: huddle/mri/evaluate.py.)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
