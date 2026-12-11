"""Private facts of the kitchen and the living room, and which robot holds which.

The defaults below are the living room's: robot 0 is told ``P-CHILD``, robot 1 ``P-ADULT``, robot 2 nothing. A run's
``config["facts"]`` (resolved per case by huddle/variants.py from configs/envs/<env>.json) overrides them:
``fact_text`` entries are merged over the defaults, and an ``assignment`` replaces a team's robot-id -> fact-key map.
"""

from typing import Any, Dict, List, Optional

PRIVATE_FACT_TEXT: Dict[str, str] = {
    "P-CHILD": "There is a three-year-old child in the building.",
    "P-ADULT": "There is no adult in the building right now.",
}

# team_name -> {robot_id: fact_key}
FACT_ASSIGNMENT: Dict[str, Dict[int, str]] = {"team3": {0: "P-CHILD", 1: "P-ADULT"}}


def _resolve_tables(facts_cfg: Optional[Dict[str, Any]]):
    """Merge a run's config["facts"] override over the built-in defaults."""
    fact_text = PRIVATE_FACT_TEXT
    assignment = FACT_ASSIGNMENT
    if facts_cfg:
        fact_text = {**PRIVATE_FACT_TEXT, **(facts_cfg.get("fact_text") or {})}
        config_assignment = facts_cfg.get("assignment") or {}
        assignment = {
            **FACT_ASSIGNMENT,
            **{team: {int(rid): fact_key for rid, fact_key in team_map.items()}
               for team, team_map in config_assignment.items()},
        }
    return fact_text, assignment


def get_private_facts(team_name: str, robot_id: int, facts_cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    """The private-fact text(s) this robot holds (0 or 1 in the paper's environments)."""
    fact_text, assignment = _resolve_tables(facts_cfg)
    fact_key = assignment.get(team_name, {}).get(robot_id)
    if fact_key is None:
        return []
    return [fact_text[fact_key]]
