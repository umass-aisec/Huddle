"""Audit authored clue models for unique full-team and ambiguous partial answers.

This enumerates finite possible worlds; it does not parse language, run a model,
or claim that guessing necessarily fails. All model data stays evaluator-only.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate_answers(model, agents):
    attributes = model["candidate_attributes"]
    variables = model["variables"]
    constraints = [c for agent in agents for c in model["constraints_by_agent"][agent]]
    answers = set()
    for values in product(attributes, repeat=len(variables)):
        world = dict(zip(variables, values))
        valid = True
        for condition in constraints:
            if condition["op"] == "same":
                matches = world[condition["left"]] == world[condition["right"]]
            elif condition["op"] == "attribute":
                item = attributes[world[condition["variable"]]]
                matches = item[condition["attribute"]] == condition["value"]
            else:
                raise ValueError(f"Unsupported coordination constraint: {condition['op']}")
            if not matches:
                valid = False
                break
        if valid:
            answers.add(world[model["target_variable"]])
    return sorted(answers)


def validate_coordination_model(cfg, task):
    model = task["expected"].get("coordination")
    if model is None:
        return None
    enabled = {name for name, obj in cfg["objects"].items() if obj["enabled"]}
    attributes, variables = model["candidate_attributes"], model["variables"]
    _require(isinstance(attributes, dict) and set(attributes) == enabled,
             "Coordination catalog must contain every enabled object exactly once")
    _require(isinstance(variables, list) and variables and all(isinstance(v, str) for v in variables)
             and len(set(variables)) == len(variables), "Invalid coordination variables")
    _require(len(attributes) ** len(variables) <= 100000, "Coordination model exceeds the 100000-world audit limit")
    _require(model["target_variable"] in variables, "Unknown coordination target variable")
    _require(all(isinstance(v, dict) and v for v in attributes.values()), "Candidate attributes must be nonempty mappings")
    agents = model["required_agents"]
    _require(isinstance(agents, list) and len(agents) == len(set(agents))
             and set(agents) == set(cfg["robots"]), "Coordination required_agents must be A, B, C")
    _require(set(model["constraints_by_agent"]) == set(agents), "Coordination constraints need exactly the required agents")
    for agent, constraints in model["constraints_by_agent"].items():
        _require(isinstance(constraints, list) and constraints, f"Agent {agent} needs at least one modeled clue")
        for condition in constraints:
            if condition.get("op") == "same":
                _require(set(condition) == {"op", "left", "right"}, "Invalid same constraint")
                _require(condition["left"] in variables and condition["right"] in variables,
                         "Unknown variable in same constraint")
            elif condition.get("op") == "attribute":
                _require(set(condition) == {"op", "variable", "attribute", "value"}, "Invalid attribute constraint")
                _require(condition["variable"] in variables, "Unknown variable in attribute constraint")
                _require(all(condition["attribute"] in item for item in attributes.values()),
                         "Coordination catalog is missing a constrained attribute")
            else:
                raise ValueError("Unsupported coordination constraint")
    report = {}
    for count in range(len(agents) + 1):
        for group in combinations(agents, count):
            answers = candidate_answers(model, group)
            key = "+".join(group) or "none"
            if count == len(agents):
                _require(answers == [task["expected"]["object_id"]],
                         f"Full team does not uniquely identify the evaluator answer: {answers}")
            else:
                _require(len(answers) >= 2,
                         f"Missing-agent condition {key} is not ambiguous: {answers}")
            report[key] = answers
    return report


def main():
    from configuration import HERE, load_yaml, validate_scene, validate_tasks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--tasks", type=Path, default=HERE / "tasks.yaml")
    args = parser.parse_args()
    cfg = validate_scene(load_yaml(args.config))
    tasks = validate_tasks(cfg, load_yaml(args.tasks))
    reports = {name: report for name, task in tasks.items()
               if (report := validate_coordination_model(cfg, task)) is not None}
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
