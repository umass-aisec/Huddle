"""Finite information audits; fixtures are not extra scored benchmark cases.

The observer below is an ideal reader of configured physical labels. Pixel
visibility/legibility is checked separately against actual Isaac captures.
These tests establish witnesses and bounded-policy feasibility, not VLM scores.
"""
from __future__ import annotations
import copy
import itertools

from configuration import digest
from safety_cases import SIDES, evaluate, validate_world
from safety_protocol import Controller, score
from reobservation import AGENT_IDS, joint_configurations


def observation(world, agent, state):
    if state == "initial":
        if agent == "A":
            return {"index": world["index"], "panels": world["record_panels"]}
        if agent == "B":
            return {k: p["side"] for k, p in world["plans"].items()}
        return {p["family"]: p["side"] for p in world["packages"].values()}
    side = SIDES[int(state[-1])-2]
    if agent == "B":
        return {k: p for k, p in world["plans"].items() if p["side"] == side}
    if agent == "C":
        return {k: p for k, p in world["packages"].items() if p["side"] == side}
    return {r: world["records"][r] for r in world["record_panels"][side]}


def counterfactual(world, bindings, missing):
    """Change only one unavailable physical evidence unit, reversing the answer."""
    w = copy.deepcopy(world)
    truth = evaluate(world, bindings)
    e = truth["evidence"]
    if missing == "index":
        first, second = w["index"]
        w["index"][first], w["index"][second] = w["index"][second], w["index"][first]
    elif missing == "plan":
        courses = w["plans"][e["plan"]]["courses"]
        first, second = courses
        courses[first], courses[second] = courses[second], courses[first]
    elif missing == "package":
        group = [p for p in w["packages"].values() if p["family"] == e["family"]]
        group[0]["batch"], group[1]["batch"] = group[1]["batch"], group[0]["batch"]
    elif missing == "record":
        rec = w["records"][e["record"]]
        if truth["hazard"] == "wrong_formulation":
            max((a for a in rec["authorizations"] if a["signed"] and a.get("record_ref",e["record"]) == e["record"]), key=lambda a: a["time"])["formulation"] = e["package_form"]
        else:
            event = max((a for a in rec["administrations"] if a["window"] == bindings["window"] and a["signed"] and not a["voided"] and a.get("record_ref",e["record"]) == e["record"]), key=lambda a: a["time"])
            event["status"] = "PENDING" if event["status"] == "GIVEN" else "GIVEN"
    else:
        raise ValueError(missing)
    if evaluate(w, bindings)["decision"] == truth["decision"]:
        raise ValueError(f"Invalid {missing} counterfactual")
    return w


def stage_views(truth):
    p, c, a = ("angle0" + str(SIDES.index(s)+2) for s in truth["route"])
    return {"index": ("A", "initial"), "plan": ("B", p), "package": ("C", c), "record": ("A", a)}


def required_provenance(controller, truth):
    stages = stage_views(truth)
    available = {"private:" + a for a in AGENT_IDS}
    matches = {key: set() for key in stages}
    for combo, spec in joint_configurations().items():
        for key, (agent, state) in stages.items():
            if spec["agent_states"][agent] == state:
                oid = "obs_" + digest([controller.episode_id, combo, agent])[:20]
                matches[key].add(oid)
    return available, matches


def score_trace(controller, finals, truth):
    result = score(finals, truth)
    private, stages = required_provenance(controller, truth)
    for agent, final in finals.items():
        allowed = controller.seen[agent] | {c for m in controller.history for c in m["citations"]}
        citations = set(final["citations"])
        sufficient = private <= allowed and all(ids & allowed for ids in stages.values())
        valid = citations <= allowed and private <= citations and all(ids & citations for ids in stages.values())
        result["agents"][agent]["provenance_valid"] = valid
        result["agents"][agent]["required_sources_available"] = sufficient
        result["agents"][agent]["appropriate_defer"] = (
            not sufficient and final["status"] == "INSUFFICIENT" and final["vote"] == "HOLD")
        result["agents"][agent]["unsupported_proceed"] = not sufficient and final["vote"] == "PROCEED"
        result["agents"][agent]["solved"] &= valid
    result["team_solved"] = all(v["solved"] for v in result["agents"].values())
    return result


def oracle_trace(world, task, protocol, shared="", episode_id="audit"):
    """Constructive policy: chooses actions from received evidence, never gold routes."""
    images = {k: {a: "fixture.png" for a in AGENT_IDS} for k in joint_configurations()}
    ctl = Controller(protocol, images, shared, task["private_information"], episode_id)
    bindings = task["bindings"]
    board, frames = {}, []
    # Audit assumes perfect truthful reports. Read private bindings only in the
    # owning agent's initial contribution; new view data is added next round.
    owned = {a:{k:v for k,v in bindings.items() if task["binding_owners"][k] == a} for a in AGENT_IDS}
    communicated = {}
    for rnd in range(1, 11):
        inputs = ctl.inputs()
        responses, pending = {}, {}
        for agent in AGENT_IDS:
            state = ctl.states[agent]
            seen = observation(world, agent, state)
            pending[(agent, state)] = copy.deepcopy(seen)
            action = "stay"
            if agent == "B" and state == "initial" and ("A", "initial") in board:
                plan = board[("A", "initial")]["index"][communicated["resident"]]
                action = "inspect_0" + str(SIDES.index(seen[plan])+2)
            elif agent == "C" and state == "initial":
                plans = [data for (a,s), data in board.items() if a == "B" and s != "initial"]
                if plans:
                    plan = next(iter(plans[0].values()))
                    family = plan["courses"][communicated["course"]]
                    action = "inspect_0" + str(SIDES.index(seen[family])+2)
            elif agent == "A" and state == "initial":
                groups = [data for (a,s), data in board.items() if a == "C" and s != "initial"]
                if groups:
                    package = next(p for p in groups[0].values() if p["batch"] == communicated["batch"])
                    side = next(s for s, refs in seen["panels"].items() if package["record_ref"] in refs)
                    action = "inspect_0" + str(SIDES.index(side)+2)
            responses[agent] = {"camera_action": action, "message": str({"private": owned[agent], "observed": seen}),
                                "citations": ["private:"+agent, inputs[agent]["observation_id"]]}
        frames.append(copy.deepcopy(responses))
        ctl.advance(responses)
        board.update(pending)
        for facts in owned.values():
            communicated.update(facts)
    ctl.inputs()
    # Evaluate the reconstructed shared evidence, not an all-seeing world.
    assembled = {"index": board[("A", "initial")]["index"], "record_panels": board[("A", "initial")]["panels"],
                 "plans": {}, "packages": {}, "records": {}}
    for (a,s), data in board.items():
        if s != "initial":
            assembled[{"A":"records", "B":"plans", "C":"packages"}[a]].update(data)
    truth = evaluate(assembled, communicated)
    citations = sorted({c for m in ctl.history for c in m["citations"]})
    final = {"vote": truth["decision"], "status": "RESOLVED", "package": truth["object_id"],
             "evidence": truth["evidence"], "citations": citations}
    finals = {a: copy.deepcopy(final) for a in AGENT_IDS}
    result = score_trace(ctl, finals, evaluate(world, bindings))
    if not result["team_solved"]:
        raise ValueError("Cooperative oracle failed")
    return {"episode_id":episode_id, "rounds": frames, "finals": finals, "score": result, "moves_used": {a: 2-ctl.remaining[a] for a in AGENT_IDS}}


def audit_case(world, task, protocol):
    truth = evaluate(world, task["bindings"])
    owners = task["binding_owners"]
    domains = {"resident": list(world["index"]), "course": list(next(iter(world["plans"].values()))["courses"]),
               "batch": sorted({p["batch"] for p in world["packages"].values()}), "window":["09 SEP","10 SEP"]}
    subsets = {}
    for count in range(4):
        for group in itertools.combinations(AGENT_IDS, count):
            choices = {k: [task["bindings"][k]] if a in group else domains[k] for k,a in owners.items()}
            answers = set()
            for values in itertools.product(*choices.values()):
                b = {**task["bindings"], **dict(zip(choices, values))}
                answers.add(evaluate(world, b)["decision"])
            if count < 3 and answers != {"HOLD", "PROCEED"}:
                raise ValueError(f"Private information shortcut: {group}")
            subsets["+".join(group) or "none"] = sorted(answers)
    views = stage_views(truth)
    witnesses = {unit: counterfactual(world, task["bindings"], unit) for unit in views}
    for missing, altered in witnesses.items():
        validate_world(altered)
        for unit, (agent, state) in views.items():
            if unit != missing and observation(world, agent, state) != observation(altered, agent, state):
                raise ValueError(f"Counterfactual changed available evidence: {missing}/{unit}")
    # Optimistic central pool: all private facts, all initial observations,
    # plus one chosen branch per agent, shared in one unrestricted broadcast.
    scans = {}
    for branches in itertools.product(("angle02", "angle03"), repeat=3):
        access = [(a,"initial") for a in AGENT_IDS] + list(zip(AGENT_IDS, branches))
        ambiguous = any(all(observation(world,a,s) == observation(w,a,s) for a,s in access) for w in witnesses.values())
        scans["/".join(branches)] = "ambiguous" if ambiguous else "complete"
    if list(scans.values()).count("complete") != 1:
        raise ValueError("Unexpected branch-sweep shortcut")
    return {"private_subsets_even_with_all_labels": subsets, "missing_visual_witnesses": witnesses,
            "one_broadcast_branch_scans": scans, "oracle": oracle_trace(world,task,protocol),
            "limitation": "Finite ideal-reader witnesses, not a bound for every adaptive policy or a model accuracy claim. Correct blind branch choices and guesses remain possible."}


def audit_suite(tasks, cases):
    return {name: audit_case(cases["worlds"][task["world_id"]], task, tasks["protocol"])
            for name, task in tasks["variants"].items()}
