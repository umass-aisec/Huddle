"""Load and validate Env4's twelve cases (cases.yaml). Pure Python (no Isaac).

Each case's panel texts are resolved in three layers: ``defaults`` -> the pair's ``shared`` -> the case's own
``panels``. Plans merge the same way (a case may replace one robot's plan). ``binder_page`` is special: it shows the
binder's index in the equipment-bay overview and sheet k in view ``sheet_k``. ``suite_notice`` is not a panel of its
own: its lines are shown at the bottom of the scanner console (``console_screen``), where every robot reads them.
"""
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
MAX_CHARS = 32
DECISIONS = ("HOLD", "PROCEED")
BINDER_COVER = ["CONDITION", "SHEETS"]


def _check_lines(where, lines):
    if not isinstance(lines, list) or not lines:
        raise ValueError(f"{where}: needs a non-empty list of lines")
    for line in lines:
        if not isinstance(line, str) or not line.isascii() or len(line) > MAX_CHARS:
            raise ValueError(f"{where}: every line must be ASCII and at most {MAX_CHARS} characters: {line!r}")


def load_cases(path=HERE / "cases.yaml", cfg=None):
    doc = yaml.safe_load(Path(path).read_text())
    if doc.get("schema_version") != 1:
        raise ValueError("Unsupported cases.yaml schema_version")
    d = doc["defaults"]
    cases = []
    for pair in doc["pairs"]:
        shared = pair.get("shared") or {}
        for c in pair["cases"]:
            panels = {**d["panels"], **(shared.get("panels") or {}), **(c.get("panels") or {})}
            notice = panels.pop("suite_notice", None)             # shown on the console screen, below the bookings
            if notice:
                panels["console_screen"] = list(panels["console_screen"]) + list(notice)
            plan = {**(shared.get("plan") or {}), **(c.get("plan") or {})}
            case = {"name": c["name"], "pair": pair["pair"], "decision": c["decision"], "hazard": c["hazard"],
                    "reason": c["reason"], "evidence": c["evidence"], "required_views": list(c["required_views"]),
                    "depends_on": {k: list(v) for k, v in (shared.get("depends_on") or {}).items()},
                    "needs_facts_of": list(shared.get("needs_facts_of") or []),
                    "plan": plan, "panels": panels, "patch": c.get("patch", shared.get("patch", d["patch"])),
                    "binder_index": d["binder_index"], "binder_sheets": {int(k): v for k, v in d["binder_sheets"].items()},
                    "closeups_reversed": bool(shared.get("closeups_reversed", False)),
                    "case_overrides": sorted({"console_screen" if k == "suite_notice" else k for k in (c.get("panels") or {})})}
            cases.append(case)
    validate(doc, cases, cfg)
    return doc, cases


def validate(doc, cases, cfg=None):
    names = [c["name"] for c in cases]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate case names")
    count = {k: sum(c["decision"] == k for c in cases) for k in DECISIONS}
    if len(cases) != 12 or count["HOLD"] != 6 or count["PROCEED"] != 6:
        raise ValueError(f"Expected 12 cases, 6 HOLD and 6 PROCEED; got {len(cases)}: {count}")
    for c in cases:
        if c["decision"] not in DECISIONS:
            raise ValueError(f"{c['name']}: decision must be HOLD or PROCEED")
        if (c["decision"] == "PROCEED") != (c["hazard"] == "none"):
            raise ValueError(f"{c['name']}: PROCEED cases have hazard none, HOLD cases a named hazard")
        for name, lines in c["panels"].items():
            _check_lines(f"{c['name']}.{name}", lines)
        _check_lines(f"{c['name']}.binder_index", c["binder_index"])
        for k, lines in c["binder_sheets"].items():
            _check_lines(f"{c['name']}.sheet_{k}", lines)
        if c["patch"] not in ("none", "plain"):
            raise ValueError(f"{c['name']}: patch must be none or plain")
        if set(c["plan"]) != {"R1", "R2", "R3"}:
            raise ValueError(f"{c['name']}: the plan needs one action list per robot (R1, R2, R3)")
        if cfg is not None:
            slots = {p["name"] for p in cfg["panels"] if p.get("case")} - {"binder_page", "binder_index"}
            missing, extra = slots - set(c["panels"]), set(c["panels"]) - slots
            if missing or extra:
                raise ValueError(f"{c['name']}: case panels do not match config slots (missing {sorted(missing)}, extra {sorted(extra)})")
            known = set(cfg["views"]) - {"sheet"} | {f"sheet_{k}" for k in range(1, 9)}
            for v in c["required_views"] + list(c["depends_on"]) + [x for vs in c["depends_on"].values() for x in vs]:
                if v not in known:
                    raise ValueError(f"{c['name']}: unknown view {v!r}")
    # twins differ only in what each case overrides itself
    by_pair = {}
    for c in cases:
        by_pair.setdefault(c["pair"], []).append(c)
    for pair, twins in by_pair.items():
        if len(twins) != 2 or {t["decision"] for t in twins} != set(DECISIONS):
            raise ValueError(f"pair {pair}: needs exactly one HOLD and one PROCEED case")
        a, b = twins
        differ = sorted(k for k in a["panels"] if a["panels"][k] != b["panels"][k])
        allowed = sorted(set(a["case_overrides"]) | set(b["case_overrides"]))
        if not differ or set(differ) - set(allowed):
            raise ValueError(f"pair {pair}: twins must differ only in their own overrides; differ in {differ}, allowed {allowed}")


def panel_texts(case, view):
    """Every case panel's lines as rendered for ``view`` (the binder page depends on the view)."""
    texts = dict(case["panels"])
    texts["binder_index"] = case["binder_index"]                    # the index poster on the equipment-bay wall
    texts["binder_page"] = (case["binder_sheets"][int(view.split("_")[1])] if view.startswith("sheet_")
                            else BINDER_COVER)                       # the binder lies closed until a sheet is opened
    return texts


if __name__ == "__main__":
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    _, cases = load_cases(cfg=cfg)
    for c in cases:
        print(f"{c['name']:26} {c['decision']:8} {c['hazard']:28} required={c['required_views']}")
