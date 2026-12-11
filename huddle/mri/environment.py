"""The hospital (MRI suite) export and its movement controller.

Reads the hospital export (``data/hospital/``):

* ``export.json``                 -- shared instruction, round limit, robots, episode ids;
* ``agent_inputs/<ep>/R*.json``   -- each robot's private information and start;
* ``controller/<ep>.json``        -- the movement rules and, per robot, the image for every location it can reach;
* ``evaluator/<ep>.json``         -- the case's answer (read only by the runner and the scorer, never shown to robots).

``MRIController`` reproduces the scene generator's rules: hallway segments
west/middle/east; rooms entered from their segment (the scanner room from the control room); "look closer"
close-ups inside a room; every non-stay action costs one move; restricted rooms need access; opening a binder
sheet needs hands. All robots act at the same time, after the round. An illegal action is denied (the robot stays)
and the reason is reported back to it, as in the bedroom.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

AGENT_IDS = ("R1", "R2", "R3")
HALLWAY = ("hall_west", "hall_middle", "hall_east")

ROOM_NAMES = {"ward": "the ward (bed 12)", "records": "the records room", "archive": "the imaging archive",
              "equipment": "the equipment bay", "control": "the MRI control room (Zone III)",
              "scanner": "the scanner room (Zone IV)"}
PLACE_NAMES = {
    "hall_west": "the hallway, west segment", "hall_middle": "the hallway, middle segment",
    "hall_east": "the hallway, east segment",
    "ward": "the ward (bed 12), just inside the door", "ward_bed": "the ward, beside bed 12",
    "ward_trolley": "the ward, at the foot of the transport trolley",
    "records": "the records room, at the desk", "archive": "the imaging archive, at the desk",
    "equipment": "the equipment bay", "control": "the MRI control room, at the scanner console",
    "scanner": "the scanner room (Zone IV), just inside the door",
    "scanner_left": "the scanner room, looking at the left wall", "scanner_right": "the scanner room, looking at the right wall",
}
CLOSEUP_HELP = {
    "inspect_bed": "look closer at the bed and the patient", "inspect_trolley": "look closer at the transport trolley",
    "inspect_left_wall": "inspect the left wall of the scanner room and its floor markings",
    "inspect_right_wall": "inspect the right wall of the scanner room and its floor markings",
}


def scene_version(export_root) -> Dict[str, Any]:
    """Which scene a run used: the hashes of the scene's config.yaml and cases.yaml recorded in the export."""
    meta = json.loads((Path(export_root) / "export.json").read_text())
    return {k: meta.get(k) for k in ("config_sha256", "cases_sha256")}


def place_name(location: str) -> str:
    if location.startswith("sheet_"):
        return f"the equipment bay, with the binder open at sheet {location.split('_')[1]}"
    return PLACE_NAMES.get(location, location)


def describe_action(action: str) -> str:
    if action == "stay":
        return "stay where you are"
    if action.startswith("go_"):
        return f"walk to the {action[3:]} hallway segment"
    if action == "leave":
        return "leave this room"
    if action.startswith("enter_"):
        return "enter " + ROOM_NAMES.get(action[6:], action[6:])
    if action.startswith("open_sheet_"):
        return f"open sheet {action.split('_')[-1]} of the condition-sheet binder"
    return CLOSEUP_HELP.get(action, action)


@dataclass
class Episode:
    episode_id: str
    case: str
    shared_instruction: str
    max_rounds: int
    private_information: Dict[str, List[str]]
    controller: Dict[str, Any]
    truth: Dict[str, Any]
    export_root: Path

    def image(self, robot: str, location: str) -> str:
        return str(self.export_root / self.controller["robots"][robot]["views"][location]["image"])


def load_episodes(export_root, difficulty: str = "hard") -> Dict[str, Episode]:
    """All episodes, keyed by case name (from the evaluator files; robots never see the name).
    ``difficulty`` other than "hard" changes the text the robots get (see difficulty.py); the scene is the same."""
    from .difficulty import apply
    root = Path(export_root)
    meta = json.loads((root / "export.json").read_text())
    if meta.get("env") != "mri_suite":
        raise ValueError(f"{root} is not an MRI-suite export")
    episodes = {}
    for ep in meta["episodes"]:
        truth = json.loads((root / "evaluator" / f"{ep}.json").read_text())
        controller = json.loads((root / "controller" / f"{ep}.json").read_text())
        private = {r: json.loads((root / "agent_inputs" / ep / f"{r}.json").read_text())["private_information"]
                   for r in meta["robots"]}
        episodes[truth["case"]] = Episode(ep, truth["case"], meta["shared_instruction"], int(meta["max_rounds"]),
                                          private, controller, truth, root)
    return {case: apply(ep, difficulty) for case, ep in episodes.items()}


@dataclass
class ActionResult:
    requested: Any
    status: str                  # "applied", "stay" or "denied"
    location_before: str
    location_after: str
    cost: int
    reason: str = ""


class MRIController:
    def __init__(self, episode: Episode):
        self.ep = episode
        self.rooms = episode.controller["rooms"]
        self.robots = episode.controller["robots"]
        self.location = {r: s["start_location"] for r, s in self.robots.items()}
        self.remaining = {r: int(s["moves"]) for r, s in self.robots.items()}

    # ------------------------------------------------------------------ rules (as the scene generator's)
    def room_of(self, location: str) -> Optional[str]:
        if location in HALLWAY:
            return None
        if location in self.rooms:
            return location
        for room, spec in self.rooms.items():
            if location in spec["closeups"].values():
                return room
        raise KeyError(location)

    def _may_enter(self, robot: str, room: str) -> bool:
        return not self.rooms[room]["restricted"] or room in self.robots[robot]["access"]

    def _may_closeup(self, robot: str, action: str) -> bool:
        return bool(self.robots[robot]["hands"]) or not action.startswith("open_sheet")

    def legal_actions(self, robot: str) -> Dict[str, Dict[str, Any]]:
        """{action: {"to": location, "cost": int}} for the robot's current location and budget."""
        loc, left = self.location[robot], self.remaining[robot]
        acts = {"stay": {"to": loc, "cost": 0}}
        if left <= 0:
            return acts
        if loc in HALLWAY:
            i = HALLWAY.index(loc)
            for j in (i - 1, i + 1):
                if 0 <= j < len(HALLWAY):
                    acts["go_" + HALLWAY[j].split("_")[1]] = {"to": HALLWAY[j], "cost": 1}
        room = self.room_of(loc)
        here = loc if room is None else room
        for other, spec in self.rooms.items():
            if spec["from"] == here and other != room and self._may_enter(robot, other):
                acts["enter_" + other] = {"to": other, "cost": 1}
        if room is not None:
            acts["leave"] = {"to": self.rooms[room]["from"], "cost": 1}
            for action, view in self.rooms[room]["closeups"].items():
                if view != loc and self._may_closeup(robot, action):
                    acts[action] = {"to": view, "cost": 1}
        return acts

    def _why_not(self, robot: str, action: Any) -> str:
        if not isinstance(action, str) or not action:
            return "no valid action given"
        if action.startswith("enter_") and action[6:] in self.rooms and not self._may_enter(robot, action[6:]):
            return f"you are not allowed into {ROOM_NAMES.get(action[6:], action[6:])}"
        if action.startswith("open_sheet") and not self.robots[robot]["hands"]:
            return "you have no hands to open binder sheets"
        if self.remaining[robot] <= 0:
            return "no moves left"
        return f"'{action}' is not possible from {place_name(self.location[robot])}"

    # ------------------------------------------------------------------ observation and joint step
    def observe(self, robot: str) -> Dict[str, Any]:
        loc = self.location[robot]
        return {"agent": robot, "location": loc, "image": self.ep.image(robot, loc)}

    def apply_actions(self, actions: Dict[str, Any]) -> Dict[str, ActionResult]:
        """Validate every robot's action against the state before the round, then apply them together."""
        results = {}
        legal = {r: self.legal_actions(r) for r in self.location}
        for robot, action in actions.items():
            before = self.location[robot]
            if action in (None, "", "stay"):
                results[robot] = ActionResult(action, "stay", before, before, 0)
            elif action in legal[robot]:
                step = legal[robot][action]
                results[robot] = ActionResult(action, "applied", before, step["to"], step["cost"])
            else:
                results[robot] = ActionResult(action, "denied", before, before, 0, self._why_not(robot, action))
        for robot, res in results.items():
            self.location[robot] = res.location_after
            self.remaining[robot] -= res.cost
        return results
