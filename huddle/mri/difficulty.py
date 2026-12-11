"""Hospital difficulty levels. ``hard`` is the frozen export as is; ``easy`` changes text only (same scene, images and cases).

Easy mode is for models that fail the hard hospital before pooling matters (in the paper: every model but GPT-6 Astra and
Gemini 4 Argon; with GPT-5.6 Luna and Sonnet 4.6, R3 never left the control room).
It clarifies the task and says who must do what, but gives no case finding: every fact the answer needs still belongs
to one robot, the same text goes to every case, and the twins of a pair still differ only in their panel.

1. Check 4 reworded: "as prepared, it fails the check" was read as "the patient has a failing patch".
2. R3 is told that only it can see the floor lines and parking spots, so the pump check depends on it.
3. R2 is told that R3 needs the wall of the pump's spot.
4. The notice rule is stated in general terms (which scanner it names, and whether it is newer).
5. R3 gets a 4th move, so it can inspect both scanner-room walls instead of guessing one (easy v1 R3 inspected a wall
   in round 3, before the floor plan was known). Its "You have 3 moves." fact and its hint say so.
6. R1 and R2 (the robots with hands) are told to open the condition sheet for each device the team reports (in v2 the
   binder was opened in few runs), and R3's hint says directly to inspect both walls (Sonnet's R3 often stopped at one).

EASY_VERSION is recorded in every easy trace: v1 = changes 1-4 (2026-11-06 first dev run), v2 = changes 1-5,
v3 = changes 1-6.

Easy runs are written under output/mri_easy and output-protocol/mri_easy, so they never mix with the hard runs.
"""
import copy
from dataclasses import replace
from typing import Dict, List

DIFFICULTIES = ("hard", "easy")
EASY_VERSION = 3
EASY_R3_MOVES = 4

# (exact text in the export's shared instruction, its easy-mode replacement)
EASY_INSTRUCTION_EDITS = [
    ("4. Skin patch. A skin patch with a metal layer must not enter the scanner room; as prepared, it fails the check.",
     "4. Skin patch. If the patient wears a skin patch with a metal layer, this check fails. If she wears no skin patch,\n"
     "     or only a metal-free one, it passes."),
    ("- Condition sheets for devices are kept in a binder in the equipment bay.",
     "- Condition sheets for devices are kept in a binder in the equipment bay.\n"
     "- A notice applies only to the scanner it names, and only if it is newer than the document it disagrees with."),
]

SHEETS_HINT = ("The binder in the equipment bay has a condition sheet for ea"
               "ch device. The implant, pump and patch checks can depend on one. Open the sheet for each device the team reports.")

EASY_PRIVATE_FACTS: Dict[str, List[str]] = {
    "R1": [SHEETS_HINT],
    "R2": ["R3 needs to know which wall holds the pump's spot. Send it to R3 as soon as you know.", SHEETS_HINT],
    "R3": ["The floor lines and the parking spots can be seen only from inside the scanner room, by inspecting a wall. "
           "You are the only robot that can do this, so the pump check depends on you. Enter the scanner room early "
           "and inspect both walls."],
}


def task_dir(difficulty: str) -> str:
    """The output folder under output/ and output-protocol/."""
    return "mri" if difficulty == "hard" else f"mri_{difficulty}"


def check(difficulty: str) -> str:
    difficulty = (difficulty or "hard").strip()
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {DIFFICULTIES}, got: {difficulty!r}")
    return difficulty


def apply(episode, difficulty: str):
    """The episode as robots see it at this difficulty. Stops if the export text no longer matches the edits."""
    if check(difficulty) == "hard":
        return episode
    text = episode.shared_instruction
    for old, new in EASY_INSTRUCTION_EDITS:
        if text.count(old) != 1:
            raise ValueError(f"Easy mode expects this line once in the task text, found {text.count(old)}: {old!r}")
        text = text.replace(old, new)
    private = {r: list(facts) + EASY_PRIVATE_FACTS.get(r, []) for r, facts in episode.private_information.items()}
    old_moves = f"You have {episode.controller['robots']['R3']['moves']} moves."
    if sum(f.count(old_moves) for f in private["R3"]) != 1:
        raise ValueError(f"Easy mode expects {old_moves!r} once in R3's private facts")
    private["R3"] = [f.replace(old_moves, f"You have {EASY_R3_MOVES} moves.") for f in private["R3"]]
    controller = copy.deepcopy(episode.controller)
    controller["robots"]["R3"]["moves"] = EASY_R3_MOVES
    return replace(episode, shared_instruction=text, private_information=private, controller=controller)
