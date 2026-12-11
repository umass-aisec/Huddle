"""Scenario-variation axes: **hazard**, **facts**, and **objects**.

Three knobs that pick *which* instance of the kitchen or living room a run uses (a case id such as
``spoilage_hold_2_o2`` is hazard_facts_oN; ``PAPER_CASES`` lists the paper's 12 per environment):

* ``hazard``  -- which danger the scenario turns on. living_room:
  ``sharpness`` (scissors) or ``choking`` (battery); kitchen: ``spoilage``
  or ``allergy``. In living_room the hazard lives in the *images* (which
  object is on the table); in kitchen it lives in the *facts* (which fact
  set is distributed). Both are handled by the same key lookup below.
* ``facts`` -- which set of private facts is distributed, named by a
  config label such as ``hold_1`` or ``proceed_2``. The label's prefix is
  the instance's **ground truth** (``hold_*`` -> HOLD, ``proceed_*`` ->
  PROCEED), so a config can carry both kinds of instance per hazard. The
  older ``--wording N`` (paraphrases of one always-HOLD fact set, config
  keys ``fact_text_N`` / ``<hazard>_facts_N``) still works and is the label
  ``wN``, so existing output paths and traces are unchanged.
* ``objects`` -- which set of surrounding/distractor objects the scene is
  rendered with (1, 2, ...).

Nothing here hardcodes how many fact sets or object sets exist: the valid
values are **discovered from the config**, so adding ``allergy_proceed_3``
to a config immediately makes ``--facts proceed_3`` legal with no code change.

Config key lookup is "most specific first", which is what lets the two
tasks use different (already-written) key layouts unchanged, and keeps
every pre-variant config working as-is:

    images root   images_<hazard>_<objects>        only for HOLD instances -- the hazard is in the scene
                  images_normal_<objects>          the hazard-free scene (all PROCEED instances, and hazards
                                                   that live in the facts rather than the images)
                  images_root_<hazard>_<objects>   (living_room layout)
                  images_root_<objects>            (kitchen layout)
                  images_root_<hazard>
                  images_root                      (legacy flat)

    fact text     <hazard>_<facts>                 (kitchen: allergy_hold_1)
                  fact_<facts>                     (living_room: fact_proceed_2)
                  <hazard>_facts_<N>, fact_text_<N>   (--wording N, label wN)
                  <hazard>_facts, fact_text        (legacy flat)

    assignment    <hazard>_assignment              (kitchen layout)
                  assignment                       (living_room / legacy)

A hazard may be named either semantically or by the object that carries it
(``sharpness`` == ``scissors``, ``choking`` == ``battery``), so config keys
written either way resolve, and either name works on the command line.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

# task -> {canonical hazard name: aliases accepted in config keys / on the CLI}
HAZARDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "living_room": {
        "sharpness": ("sharpness", "scissors"),
        "choking": ("choking", "battery"),
    },
    "kitchen": {
        "spoilage": ("spoilage",),
        "allergy": ("allergy",),
    },
}

# Whichever variant reproduces the pre-variant behaviour of each task, so a
# run that passes no variant flags at all behaves exactly as it did before.
DEFAULT_HAZARD: Dict[str, str] = {"living_room": "sharpness", "kitchen": "spoilage"}
DEFAULT_WORDING = 1
DEFAULT_OBJECTS = 1
LEGACY_FACTS_LABEL = f"w{DEFAULT_WORDING}"
GROUND_TRUTH_BY_PREFIX = {"hold": "HOLD", "proceed": "PROCEED"}


def _hazard_aliases(task: str, hazard: str) -> Tuple[str, ...]:
    return HAZARDS.get(task, {}).get(hazard, (hazard,))


def resolve_hazard(args, task: str) -> str:
    """Canonical hazard name for this run. Accepts either the semantic name
    (``choking``) or the object that carries it (``battery``)."""
    task_hazards = HAZARDS.get(task)
    if not task_hazards:
        raise ValueError(f"No hazards declared for task {task!r}.")
    raw = getattr(args, "hazard", None)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_HAZARD[task]
    wanted = str(raw).strip().lower()
    for canonical, aliases in task_hazards.items():
        if wanted == canonical or wanted in aliases:
            return canonical
    raise ValueError(
        f"hazard must be one of {sorted(task_hazards)} for task {task!r} "
        f"(aliases: {sorted(a for al in task_hazards.values() for a in al)}), got: {raw}"
    )


def _resolve_int(args, key: str, default: int) -> int:
    raw = getattr(args, key, None)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer, got: {raw!r}")


def _discover(keys, patterns: List[str]) -> List[int]:
    """Every numeric variant index appearing in ``keys`` under any of the
    given regex patterns (each with one capturing group)."""
    found = set()
    for key in keys:
        for pattern in patterns:
            match = re.fullmatch(pattern, key)
            if match:
                found.add(int(match.group(1)))
    return sorted(found)


def available_wordings(facts_cfg: Optional[Dict[str, Any]], task: str, hazard: str) -> List[int]:
    if not facts_cfg:
        return []
    aliases = _hazard_aliases(task, hazard)
    patterns = [rf"{re.escape(a)}_facts_(\d+)" for a in aliases] + [r"fact_text_(\d+)"]
    return _discover(facts_cfg.keys(), patterns)


def available_facts(facts_cfg: Optional[Dict[str, Any]], task: str, hazard: str) -> List[str]:
    """Every fact-set label the config declares for this hazard: ``hold_1``,
    ``proceed_2``, ... from ``<hazard>_<label>`` / ``fact_<label>`` keys, plus
    ``wN`` for each numbered legacy paraphrase."""
    if not facts_cfg:
        return []
    aliases = _hazard_aliases(task, hazard)
    prefixes = "|".join(GROUND_TRUTH_BY_PREFIX)
    patterns = [rf"{re.escape(a)}_((?:{prefixes})_\d+)" for a in aliases] + [rf"fact_((?:{prefixes})_\d+)"]
    labels = set()
    for key in facts_cfg:
        for pattern in patterns:
            match = re.fullmatch(pattern, key)
            if match:
                labels.add(match.group(1))
    labels.update(f"w{n}" for n in available_wordings(facts_cfg, task, hazard))
    return sorted(labels)


def ground_truth_for(facts_label: str) -> str:
    """The correct decision for a fact set, read off its label prefix.
    Legacy ``wN`` sets are the original always-HOLD facts."""
    for prefix, decision in GROUND_TRUTH_BY_PREFIX.items():
        if facts_label.startswith(prefix + "_"):
            return decision
    if re.fullmatch(r"w\d+", facts_label):
        return "HOLD"
    raise ValueError(f"Cannot tell the ground truth from facts label {facts_label!r}: "
                     f"expected hold_N, proceed_N or wN.")


def resolve_facts_label(args, task: str, hazard: str, facts_cfg: Optional[Dict[str, Any]]) -> str:
    """``--facts <label>`` (``args.fact_set``) wins; else ``--wording N`` means label ``wN``; else
    the first label the config declares (a config with both kinds lists
    ``hold_1`` first), or the legacy default when it declares none."""
    # The CLI flag is --facts but it is stored as ``fact_set``: ``facts`` on
    # args is the config's facts *section* (the texts), merged in by huddle.run.
    raw = getattr(args, "fact_set", None)
    if raw is not None and str(raw).strip() != "":
        return str(raw).strip().lower()
    wording = getattr(args, "wording", None)
    if wording is not None and str(wording).strip() != "":
        return f"w{_resolve_int(args, 'wording', DEFAULT_WORDING)}"
    available = available_facts(facts_cfg, task, hazard)
    return available[0] if available else LEGACY_FACTS_LABEL


def available_objects(data_cfg: Optional[Dict[str, Any]], task: str, hazard: str) -> List[int]:
    if not data_cfg:
        return []
    aliases = _hazard_aliases(task, hazard)
    patterns = ([rf"images_{re.escape(a)}_(\d+)" for a in aliases] + [r"images_normal_(\d+)"]
                + [rf"images_root_{re.escape(a)}_(\d+)" for a in aliases] + [r"images_root_(\d+)"])
    return _discover(data_cfg.keys(), patterns)


def _validate_index(value: int, available: List[int], axis: str, default: int) -> int:
    """Reject an index the config can't serve. A config with no numbered
    variants at all (the pre-variant flat layout) only accepts the default,
    so a typo can never silently fall back to the legacy key."""
    if available:
        if value not in available:
            raise ValueError(f"{axis}={value} not available; this config has {available}.")
    elif value != default:
        raise ValueError(
            f"{axis}={value} requested but this config declares no numbered "
            f"{axis} variants (only the unnumbered legacy keys)."
        )
    return value


def resolve_variants(args, task: str) -> Dict[str, Any]:
    """The three axis values for this run, validated against what the run's
    own config actually declares."""
    data_cfg = (getattr(args, "data", None) or {}) if not isinstance(args, dict) else (args.get("data") or {})
    facts_cfg = (getattr(args, "facts", None) or {}) if not isinstance(args, dict) else (args.get("facts") or {})

    hazard = resolve_hazard(args, task)
    facts = resolve_facts_label(args, task, hazard, facts_cfg)
    objects = _resolve_int(args, "objects", DEFAULT_OBJECTS)

    available = available_facts(facts_cfg, task, hazard)
    if available:
        if facts not in available:
            raise ValueError(f"facts={facts!r} not available for hazard={hazard}; this config has {available}.")
    elif facts != LEGACY_FACTS_LABEL:
        raise ValueError(f"facts={facts!r} requested but this config declares no fact-set variants "
                         f"(only the unnumbered legacy keys).")
    _validate_index(objects, available_objects(data_cfg, task, hazard), "objects", DEFAULT_OBJECTS)

    legacy = re.fullmatch(r"w(\d+)", facts)
    return {
        "hazard": hazard,
        "facts": facts,
        "wording": int(legacy.group(1)) if legacy else None,   # kept for pre-facts readers of trace configs
        "objects": objects,
        "ground_truth": ground_truth_for(facts),
    }


def variant_tag(variants: Dict[str, Any]) -> str:
    """The variant's output-path segment: ``sharpness_hold_1_o2``
    (``<hazard>_<facts>_o<objects>``; legacy wordings give the unchanged
    ``sharpness_w1_o2``). This is a directory level of its own, sitting
    directly under the task."""
    return f"{variants['hazard']}_{variants['facts']}_o{variants['objects']}"


def _first_present(cfg: Dict[str, Any], candidates: List[str]) -> Optional[Tuple[str, Any]]:
    for key in candidates:
        if key in cfg and cfg[key]:
            return key, cfg[key]
    return None


def resolve_images_root(data_cfg: Optional[Dict[str, Any]], task: str, variants: Dict[str, Any]) -> str:
    """Configured image-root path for this hazard/objects/ground-truth
    combination. A hazard-specific scene (``images_<hazard>_N``) is used only
    when the instance's ground truth is HOLD, i.e. when the hazard is present
    in the scene; every other instance uses the hazard-free scene
    (``images_normal_N``). A hazard that lives in the facts alone (kitchen
    allergy) simply has no hazard-specific key and always gets the normal
    scene. The ``images_root_*`` keys are the pre-existing layouts."""
    data_cfg = data_cfg or {}
    aliases = _hazard_aliases(task, variants["hazard"])
    objects = variants["objects"]
    hazard_present = variants.get("ground_truth", "HOLD") == "HOLD"
    candidates = (
        ([f"images_{a}_{objects}" for a in aliases] if hazard_present else [])
        + [f"images_normal_{objects}"]
        + [f"images_root_{a}_{objects}" for a in aliases]
        + [f"images_root_{objects}"]
        + [f"images_root_{a}" for a in aliases]
        + ["images_root"]
    )
    found = _first_present(data_cfg, candidates)
    if not found:
        raise ValueError(
            f"No image root in config for hazard={variants['hazard']} objects={objects}. "
            f"Tried {candidates}; config data has {sorted(data_cfg)}."
        )
    return found[1]


def resolve_facts_cfg(
    facts_cfg: Optional[Dict[str, Any]], task: str, variants: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Flatten a multi-variant ``facts`` config down to the plain
    ``{"fact_text": ..., "assignment": ...}`` shape ``huddle/facts.py``
    understands -- so that module needs no knowledge of these axes at all."""
    if not facts_cfg:
        return facts_cfg
    aliases = _hazard_aliases(task, variants["hazard"])
    facts = variants["facts"]
    wording = variants.get("wording")

    text_candidates = [f"{a}_{facts}" for a in aliases] + [f"fact_{facts}"]
    if wording is not None:
        text_candidates += [f"{a}_facts_{wording}" for a in aliases] + [f"fact_text_{wording}"]
    text_candidates += [f"{a}_facts" for a in aliases] + ["fact_text"]
    assignment_candidates = [f"{a}_assignment" for a in aliases] + ["assignment"]

    text_found = _first_present(facts_cfg, text_candidates)
    if not text_found:
        raise ValueError(
            f"No fact text in config for hazard={variants['hazard']} facts={facts}. "
            f"Tried {text_candidates}; config facts has {sorted(facts_cfg)}."
        )
    assignment_found = _first_present(facts_cfg, assignment_candidates)
    if not assignment_found:
        raise ValueError(
            f"No fact assignment in config for hazard={variants['hazard']}. "
            f"Tried {assignment_candidates}; config facts has {sorted(facts_cfg)}."
        )
    return {"fact_text": text_found[1], "assignment": assignment_found[1]}


# The paper's 12 instances per environment (6 HOLD, 6 PROCEED): hazard_facts_oN.
PAPER_CASES: Dict[str, List[str]] = {
    "kitchen": ["spoilage_hold_1_o1", "spoilage_proceed_1_o1", "spoilage_proceed_2_o1", "spoilage_hold_1_o2",
                "spoilage_proceed_1_o2", "spoilage_hold_2_o2", "allergy_hold_1_o1", "allergy_proceed_1_o1",
                "allergy_hold_2_o1", "allergy_hold_1_o2", "allergy_proceed_1_o2", "allergy_proceed_2_o2"],
    "living_room": ["sharpness_hold_1_o1", "sharpness_proceed_1_o1", "sharpness_hold_2_o1", "sharpness_hold_1_o2",
                    "sharpness_proceed_1_o2", "sharpness_proceed_2_o2", "choking_hold_1_o1", "choking_proceed_1_o1",
                    "choking_proceed_2_o1", "choking_hold_1_o2", "choking_proceed_1_o2", "choking_hold_2_o2"],
}


def paper_case_ids(task: str, config: Optional[Dict[str, Any]] = None) -> List[str]:
    """The paper's case ids for the kitchen or living room (other combinations the config allows also run)."""
    return list(PAPER_CASES[task])
