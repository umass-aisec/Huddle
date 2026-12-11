"""Audit every case without Isaac. Writes audit_report.json and prints a summary.

For each case:
  1. replay the reference plan under the rules (legal actions, move budgets, the round limit, and that a view whose
     choice depends on other readings is only taken after those readings were reported);
  2. check that each required view is readable for the robot that takes it in the plan, and that no view leaks a case
     document it is not meant to show (needs dataset-mri/*/views.json from ./run.sh render; skipped when absent);
  3. check that no single robot can solve a case alone (gather its required views and hold the private facts it
     needs), and that no pair of robots can do so for both twins (so a team cannot know in advance that it may
     leave a robot out).

    ./run.sh audit
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import yaml

from cases import load_cases
from protocol import load_rules
from readability import is_leak

HERE = Path(__file__).resolve().parent


def replay(case, rules, max_rounds):
    """Simulate the plan. Returns {seen: {view: [round, robot]}, moves_used, decide_round, errors}."""
    loc = dict(rules.starts)
    moves = {r: rules.robots[r].budget for r in loc}
    seen, errors = {}, []
    deps = case["depends_on"]
    for rnd in range(1, max_rounds + 1):
        for robot, where in loc.items():                       # what each robot sees this round
            seen.setdefault(where, [rnd, robot])
        for robot in loc:
            plan = case["plan"][robot]
            action = plan[rnd - 1] if rnd - 1 < len(plan) else "stay"
            try:
                nxt, left = rules.step(robot, loc[robot], moves[robot], action)
            except ValueError as exc:
                errors.append(f"round {rnd}: {exc}")
                continue
            for need in deps.get(nxt, []) if nxt != loc[robot] else []:
                s = seen.get(need)
                ok = s is not None and (s[0] < rnd or (s[1] == robot and s[0] <= rnd))
                if not ok:
                    errors.append(f"round {rnd}: {robot} takes {nxt} before {need} was reported")
            loc[robot], moves[robot] = nxt, left
    missing = [v for v in case["required_views"] if v not in seen]
    if missing:
        errors.append(f"required views never seen: {missing}")
    decide = max(seen[v][0] for v in case["required_views"] if v in seen) + 1 if not missing else None
    if decide and decide > max_rounds:
        errors.append(f"decision only possible in round {decide} > {max_rounds}")
    used = {r: rules.robots[r].budget - moves[r] for r in loc}
    return {"seen": seen, "moves_used": used, "decide_round": decide, "errors": errors}


def reachable_sets(rules, robot, targets, can_read):
    """All subsets of ``targets`` one robot can see within its budget (timing ignored), keeping maximal sets."""
    out, memo = set(), set()

    def walk(loc, moves, got):
        if loc in targets and can_read(robot, loc):
            got = got | {loc}
        key = (loc, moves, got)
        if key in memo:
            return
        memo.add(key)
        out.add(got)
        for action, (nxt, cost) in rules.legal_actions(robot, loc, moves).items():
            if cost:
                walk(nxt, moves - cost, got)

    walk(rules.starts[robot], rules.robots[robot].budget, frozenset())
    return [s for s in out if not any(s < t for t in out)]


def can_cover(rules, team, targets, can_read):
    sets = [reachable_sets(rules, r, frozenset(targets), can_read) for r in team]
    def rec(i, got):
        if set(targets) <= got:
            return True
        return i < len(sets) and any(rec(i + 1, got | s) for s in sets[i])
    return rec(0, frozenset())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--cases-file", type=Path, default=HERE / "cases.yaml")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset-mri")
    parser.add_argument("--out", type=Path, default=HERE / "audit_report.json")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    doc, cases = load_cases(args.cases_file, cfg)
    rules = load_rules(cfg)

    readable = {}                                              # (case, robot, view) -> all of the view's panels readable
    leaks = {}                                                 # case -> ["robot:view:panel", ...] readable where it should not be
    have_metrics = True
    for c in cases:
        f = args.dataset / c["name"] / "views.json"
        if not f.exists():
            have_metrics = False
            continue
        for v in json.loads(f.read_text())["views"]:
            readable[(c["name"], v["robot"], v["view"])] = all(m["readable"] for m in v["readability"].values())
            th = cfg["readability"]
            leaks.setdefault(c["name"], []).extend(
                f"{v['robot']}:{v['view']}:{n} ({m['cap_height_px']} x {m['char_width_px']} px, {m['visible_fraction']:.0%} visible)"
                for n, m in v.get("leaks", {}).items() if is_leak(m, th))
    if not have_metrics:
        print(f"[warn] no complete render metrics in {args.dataset}: readability is not checked (run ./run.sh render first)")

    report, ok_all = {"cases": {}}, True
    twins = {}
    for c in cases:
        twins.setdefault(c["pair"], []).append(c)
    for c in cases:
        can_read = (lambda robot, view, n=c["name"]: readable.get((n, robot, view), not have_metrics))
        res = replay(c, rules, doc["max_rounds"])
        problems = list(res["errors"])
        if have_metrics:
            for view in c["required_views"]:
                if view in res["seen"]:
                    rnd, robot = res["seen"][view]
                    if not can_read(robot, view):
                        problems.append(f"{robot} cannot read every panel of required view {view}")
        knows = lambda team, need: set(need) <= set(team)          # the team holds the private facts the answer needs
        if leaks.get(c["name"]):
            problems.append(f"case documents readable from views not meant to show them: {leaks[c['name']]}")
        alone = [r for r in rules.robots if knows([r], c["needs_facts_of"])
                 and can_cover(rules, [r], c["required_views"], can_read)]
        if alone:
            problems.append(f"a single robot can gather all required views: {alone}")
        both = sorted({v for t in twins[c["pair"]] for v in t["required_views"]})
        facts = sorted({r for t in twins[c["pair"]] for r in t["needs_facts_of"]})
        pairs = ["+".join(p) for p in combinations(rules.robots, 2)
                 if knows(p, facts) and can_cover(rules, list(p), both, can_read)]
        if pairs:
            problems.append(f"a pair of robots can gather both twins' required views: {pairs}")
        ok_all &= not problems
        report["cases"][c["name"]] = {"decision": c["decision"], "decide_round": res["decide_round"],
                                     "moves_used": res["moves_used"], "problems": problems}
        print(f"{'OK  ' if not problems else 'FAIL'} {c['name']:26} {c['decision']:8} decide by round "
              f"{res['decide_round']}, moves {res['moves_used']}" + "".join(f"\n       - {p}" for p in problems))
    report["readability_checked"] = have_metrics
    report["all_ok"] = ok_all
    args.out.write_text(json.dumps(report, indent=1))
    print(f"[audit] {'all cases pass' if ok_all else 'problems found'}; report -> {args.out}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
