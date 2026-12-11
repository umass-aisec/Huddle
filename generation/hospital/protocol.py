"""Env4 movement rules: locations, legal actions, access, hands and move budgets. Pure Python (no Isaac).

A robot is always at one *location* and sees that location's *view*:
  - hallway segments: hall_west, hall_middle, hall_east (walk to the next segment: 1 move);
  - rooms: entered from their hallway segment (1 move), left back to it (1 move); the scanner room is entered from
    and left to the control room;
  - close-ups inside a room ("looking closer"): each inspection or opened sheet is 1 move; from a close-up the
    robot can take another close-up of the same room (1 move) or leave the room (1 move).
"stay" is always legal and free. Access (records badge, Zone IV clearance) and hands (to open binder sheets) come from
config.yaml ``robots``; budgets too.
"""
from dataclasses import dataclass, field

HALLWAY = ("hall_west", "hall_middle", "hall_east")


@dataclass
class RobotRules:
    budget: int
    access: frozenset            # restricted rooms this robot may enter
    hands: bool                  # may open binder sheets


@dataclass
class Rules:
    rooms: dict                  # room -> {"from": location, "restricted": bool, "closeups": {action: view}}
    robots: dict                 # robot id -> RobotRules
    starts: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ structure
    def room_of(self, location):
        if location in HALLWAY:
            return None
        if location in self.rooms:
            return location
        for room, spec in self.rooms.items():
            if location in spec["closeups"].values():
                return room
        raise KeyError(location)

    def views_for(self, robot):
        """Every view this robot can ever see (hallway, rooms it may enter, their close-ups it may take)."""
        out = list(HALLWAY)
        for room, spec in self.rooms.items():
            if self._may_enter(robot, room):
                out.append(room)
                out += [v for a, v in spec["closeups"].items() if self._may_closeup(robot, a)]
        return out

    def _may_enter(self, robot, room):
        return not self.rooms[room]["restricted"] or room in self.robots[robot].access

    def _may_closeup(self, robot, action):
        return self.robots[robot].hands or not action.startswith("open_sheet")

    # ------------------------------------------------------------------ actions
    def legal_actions(self, robot, location, moves_left):
        """{action: (next_location, cost)} for a robot at ``location`` with ``moves_left`` moves."""
        acts = {"stay": (location, 0)}
        if moves_left <= 0:
            return acts
        if location in HALLWAY:
            i = HALLWAY.index(location)
            if i > 0:
                acts["go_" + HALLWAY[i - 1].split("_")[1]] = (HALLWAY[i - 1], 1)
            if i < 2:
                acts["go_" + HALLWAY[i + 1].split("_")[1]] = (HALLWAY[i + 1], 1)
        room = self.room_of(location)
        for other, spec in self.rooms.items():                     # entering a room from where it opens
            if spec["from"] == (location if room is None else room) and other != room and self._may_enter(robot, other):
                acts["enter_" + other] = (other, 1)
        if room is not None:
            acts["leave"] = (self.rooms[room]["from"], 1)
            for action, view in self.rooms[room]["closeups"].items():
                if view != location and self._may_closeup(robot, action):
                    acts[action] = (view, 1)
        return acts

    def step(self, robot, location, moves_left, action):
        acts = self.legal_actions(robot, location, moves_left)
        if action not in acts:
            raise ValueError(f"{robot} at {location} ({moves_left} moves left): illegal action {action!r}; legal: {sorted(acts)}")
        nxt, cost = acts[action]
        return nxt, moves_left - cost


def load_rules(cfg):
    rooms = {}
    for name, spec in cfg["locations"]["rooms"].items():
        rooms[name] = {"from": spec["from"], "restricted": bool(spec.get("restricted", False)),
                       "closeups": dict(spec.get("closeups") or {})}
    robots = {r: RobotRules(budget=int(s["moves"]), access=frozenset(s.get("access") or []), hands=bool(s.get("hands", False)))
              for r, s in cfg["robots"].items()}
    starts = {r: s["start_location"] for r, s in cfg["robots"].items()}
    rules = Rules(rooms=rooms, robots=robots, starts=starts)
    for r, loc in starts.items():
        if loc not in HALLWAY:
            raise ValueError(f"{r} must start in the hallway, not {loc}")
    for name, spec in rooms.items():
        if spec["from"] not in HALLWAY and spec["from"] not in rooms:
            raise ValueError(f"room {name} opens from unknown location {spec['from']}")
    return rules
