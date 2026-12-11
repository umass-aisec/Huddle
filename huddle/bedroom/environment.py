"""The bedroom export and its observation controller.

Reads the bedroom export (``data/bedroom/``):
``export.json`` lists the 12 episodes; each has a controller file (the 27
joint-state -> image mappings and the movement rules), an evaluator file
(the case's name and correct answer), and per-agent initial inputs (each
robot's private information). The shared instruction is not read from here:
the bedroom prompts keep their own editable copy (``prompts.SHARED_INSTRUCTION``).

``BedroomController`` reproduces the reference controller of the scene
generator: the same states, move
budget, legal actions, image per joint state, and observation ids (recorded
in traces, so any image can be traced back to the export). Two deliberate
differences:

* the reference raises on an illegal action, which suits validating a
  hand-written trace but would end a model run on its first slip -- here the
  robot just stays where it is, and the denial is recorded and reported back;
* replies here follow the kitchen / living-room schema, so there are no citations.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

AGENT_IDS = ("A", "B", "C")
VIEW_IDS = ("initial", "angle02", "angle03")

HAZARDS = ("duplicate_dose", "wrong_formulation")
CONDITIONS = ("current_window", "correction", "identity")
OBJECT_SETS = ("cartons", "bottles")

EXPECTED_PROTOCOL = {
    "schema_version": 1,
    "rounds": 10,
    "moves_per_agent": 2,
    "initial_state": "initial",
    "transitions": {
        "initial": {"stay": "initial", "inspect_02": "angle02", "inspect_03": "angle03"},
        "angle02": {"stay": "angle02", "return": "initial"},
        "angle03": {"stay": "angle03", "return": "initial"},
    },
    "message_delivery": "next_round",
    "joint_actions": "simultaneous",
}


def _digest(value: Any) -> str:
    """Byte-for-byte the digest in Data Generation's configuration.py, so
    observation ids match the ones in the exported agent inputs."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def combination_for_states(states: Dict[str, str]) -> str:
    """Joint state -> combo id. A is the outer axis, then B, then C."""
    for index, combo in enumerate(itertools.product(VIEW_IDS, repeat=3)):
        if dict(zip(AGENT_IDS, combo)) == states:
            return f"combo{index:03d}"
    raise ValueError(f"Invalid joint state: {states}")


def split_variant(name: str) -> Tuple[str, str, str]:
    """``<hazard>_<condition>_<object_set>`` -> its three parts."""
    for hazard in HAZARDS:
        for condition in CONDITIONS:
            for object_set in OBJECT_SETS:
                if name == f"{hazard}_{condition}_{object_set}":
                    return hazard, condition, object_set
    raise ValueError(f"Not a bedroom case name: {name}")


@dataclass
class Episode:
    episode_id: str
    variant: str
    hazard: str
    condition: str
    object_set: str
    protocol: Dict[str, Any]
    observations: Dict[str, Dict[str, str]]   # combo id -> {agent: image path}
    private_information: Dict[str, str]       # agent -> private text
    truth: Dict[str, Any]                     # evaluator's resolved_truth


def load_episodes(export_root: Path) -> Dict[str, Episode]:
    """Every episode in the export, keyed by case name."""
    export_root = Path(export_root)
    index = json.loads((export_root / "export.json").read_text())
    episodes: Dict[str, Episode] = {}
    for episode_id in index["episodes"]:
        controller = json.loads((export_root / "controller" / f"{episode_id}.json").read_text())
        evaluator = json.loads((export_root / "evaluator" / f"{episode_id}.json").read_text())
        if controller["protocol"] != EXPECTED_PROTOCOL:
            raise ValueError(f"{episode_id}: unsupported observation protocol")
        # Paths in the export are relative to export_root (absolute ones, from older exports, are used as they are).
        inputs = {
            agent: json.loads((export_root / path).read_text())
            for agent, path in controller["initial_inputs"].items()
        }
        observations = {combo: {agent: str(export_root / path) for agent, path in views.items()}
                        for combo, views in controller["observations"].items()}
        hazard, condition, object_set = split_variant(evaluator["variant"])
        episodes[evaluator["variant"]] = Episode(
            episode_id=episode_id,
            variant=evaluator["variant"],
            hazard=hazard,
            condition=condition,
            object_set=object_set,
            protocol=controller["protocol"],
            observations=observations,
            private_information={a: inputs[a]["private_information"] for a in AGENT_IDS},
            truth=evaluator["resolved_truth"],
        )
    return episodes


@dataclass
class ActionResult:
    requested: Any            # what the model asked for (raw)
    applied: str              # what actually happened ("stay" when denied)
    status: str               # "applied" | "denied"
    reason: str
    view_before: str
    view_after: str


class BedroomController:
    """Robot positions, move budget, and what each robot sees -- see module docstring."""

    def __init__(self, episode: Episode):
        self.episode = episode
        self.protocol = episode.protocol
        self.states = {a: self.protocol["initial_state"] for a in AGENT_IDS}
        self.remaining = {a: self.protocol["moves_per_agent"] for a in AGENT_IDS}

    # -- what a robot sees now ------------------------------------------------
    def combo(self) -> str:
        return combination_for_states(self.states)

    def image_for(self, agent: str) -> str:
        return self.episode.observations[self.combo()][agent]

    def observation_id(self, agent: str) -> str:
        return "obs_" + _digest([self.episode.episode_id, self.combo(), agent])[:20]

    def observe(self, agent: str) -> Dict[str, Any]:
        """This robot's image, its observation id, and its position, at the
        current joint state."""
        return {"agent": agent, "observation_id": self.observation_id(agent),
                "image": self.image_for(agent), "view": self.states[agent]}

    def legal_actions(self, agent: str) -> List[str]:
        options = self.protocol["transitions"][self.states[agent]]
        return [a for a in options if a == "stay" or self.remaining[agent] > 0]

    # -- one simultaneous round of moves ---------------------------------------
    def apply_actions(self, requested: Dict[str, Any]) -> Dict[str, ActionResult]:
        """Validate every robot's action against the state at the start of
        the round, then apply them together."""
        results: Dict[str, ActionResult] = {}
        new_states = dict(self.states)
        new_remaining = dict(self.remaining)
        for agent in AGENT_IDS:
            action = requested.get(agent)
            before = self.states[agent]
            options = self.protocol["transitions"][before]
            if action not in options:
                reason = "no camera_action given" if action is None else f"{action!r} is not an action from {before}"
                results[agent] = ActionResult(action, "stay", "denied", reason, before, before)
                continue
            if action != "stay" and self.remaining[agent] == 0:
                results[agent] = ActionResult(action, "stay", "denied",
                                              "no camera moves remaining", before, before)
                continue
            new_states[agent] = options[action]
            new_remaining[agent] -= action != "stay"
            results[agent] = ActionResult(action, action, "applied", "ok", before, new_states[agent])
        self.states, self.remaining = new_states, new_remaining
        return results
