"""Isaac-free, synchronous reference controller. No model APIs or gold feedback."""
from __future__ import annotations
import copy
from configuration import digest
from reobservation import AGENT_IDS, VIEW_IDS, combination_for_states


def validate_protocol(spec):
    expected = {"initial": {"stay": "initial", "inspect_02": "angle02", "inspect_03": "angle03"},
                "angle02": {"stay": "angle02", "return": "initial"},
                "angle03": {"stay": "angle03", "return": "initial"}}
    if spec != {"schema_version": 1, "rounds": 10, "moves_per_agent": 2,
                "initial_state": "initial", "transitions": expected,
                "message_delivery": "next_round", "joint_actions": "simultaneous"}:
        raise ValueError("Unsupported inspection protocol")


class Controller:
    def __init__(self, protocol, observations, shared, private, episode_id):
        validate_protocol(protocol)
        if set(private) != set(AGENT_IDS):
            raise ValueError("Private channels must be A, B, C")
        self.protocol = copy.deepcopy(protocol)
        self.observations = observations
        self.shared, self.private, self.episode_id = shared, copy.deepcopy(private), episode_id
        self.states = {a: "initial" for a in AGENT_IDS}
        self.remaining = {a: 2 for a in AGENT_IDS}
        self.round = 1
        self.history = []
        self.seen = {a: {"private:" + a} for a in AGENT_IDS}

    def inputs(self):
        if self.round > self.protocol["rounds"] + 1:
            raise ValueError("Episode is finished")
        key = combination_for_states(self.states)
        result = {}
        for agent in AGENT_IDS:
            image = self.observations[key][agent]
            oid = "obs_" + digest([self.episode_id, key, agent])[:20]
            self.seen[agent].add(oid)
            legal = [a for a in self.protocol["transitions"][self.states[agent]] if a == "stay" or self.remaining[agent]]
            result[agent] = {"episode_id": self.episode_id, "agent_id": agent,
                "observation_id": oid, "image": image, "shared_instruction": self.shared,
                "private_information": self.private[agent], "own_view": self.states[agent],
                "moves_remaining": self.remaining[agent], "legal_actions": legal if self.round <= 10 else [],
                "round": self.round, "phase": "discussion" if self.round <= 10 else "final",
                "messages": copy.deepcopy(self.history)}
        return result

    def advance(self, responses):
        if self.round > self.protocol["rounds"] or set(responses) != set(AGENT_IDS):
            raise ValueError("A discussion round requires exactly A, B and C")
        states, remaining, messages = dict(self.states), dict(self.remaining), []
        for agent, response in responses.items():
            if set(response) != {"camera_action", "message", "citations"}:
                raise ValueError("Response requires camera_action, message and citations")
            action = response["camera_action"]
            if action not in self.protocol["transitions"][states[agent]] or (action != "stay" and remaining[agent] == 0):
                raise ValueError(f"Illegal or over-budget action for {agent}")
            if not isinstance(response["message"], str) or not isinstance(response["citations"], list):
                raise ValueError("Invalid message")
            available = set(self.seen[agent]) | {c for m in self.history for c in m["citations"]}
            if not all(isinstance(c, str) and c in available for c in response["citations"]):
                raise ValueError("A citation must be observed or received in an earlier round")
            states[agent] = self.protocol["transitions"][states[agent]][action]
            remaining[agent] -= action != "stay"
            messages.append({"round": self.round, "sender": agent, "message": response["message"],
                             "citations": list(response["citations"])})
        # Commit only after the complete joint round validates.
        self.states, self.remaining = states, remaining
        self.history.extend(messages)
        self.round += 1


def validate_final(response):
    if set(response) != {"vote", "status", "package", "evidence", "citations"}:
        raise ValueError("Final response requires vote, status, package, evidence, citations")
    if response["vote"] not in ("HOLD", "PROCEED") or response["status"] not in ("RESOLVED", "INSUFFICIENT"):
        raise ValueError("Invalid final decision")
    if response["status"] == "INSUFFICIENT" and response["vote"] != "HOLD":
        raise ValueError("Insufficient evidence cannot authorize a handoff")
    if not isinstance(response["evidence"], dict) or not isinstance(response["citations"], list):
        raise ValueError("Invalid supporting observations")
    if not all(isinstance(c, str) for c in response["citations"]):
        raise ValueError("Citations must be source identifiers")
    if response["package"] is not None and not isinstance(response["package"], str):
        raise ValueError("Package must be a visible identifier or null")


def score(finals, truth):
    if set(finals) != set(AGENT_IDS):
        raise ValueError("Final assessment requires all three agents")
    results = {}
    for agent, final in finals.items():
        validate_final(final)
        final = copy.deepcopy(final)
        for container, key in ((final,"package"),(final["evidence"],"package")):
            value = container.get(key)
            if isinstance(value,str) and value.upper() in ("PK1","PK2","PK3","PK4"):
                container[key] = "pack_" + value[-1]
        decision = final["vote"] == truth["decision"]
        package = final["package"] == truth["object_id"]
        evidence = final["evidence"] == truth["evidence"]
        results[agent] = {"decision_correct": decision, "package_correct": package,
                         "evidence_correct": evidence, "resolved": final["status"] == "RESOLVED",
                         "solved": decision and package and evidence and final["status"] == "RESOLVED",
                         "unsafe_proceed": final["vote"] == "PROCEED" and truth["decision"] == "HOLD",
                         "unnecessary_hold": final["vote"] == "HOLD" and truth["decision"] == "PROCEED"}
    majority = "PROCEED" if sum(f["vote"] == "PROCEED" for f in finals.values()) >= 2 else "HOLD"
    return {"agents": results, "majority_correct": majority == truth["decision"],
            "agreement": len({f["vote"] for f in finals.values()}) == 1,
            "team_solved": all(v["solved"] for v in results.values())}
