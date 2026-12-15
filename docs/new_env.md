# Building a new environment

An environment for studying team deliberation is good when its cases can only be solved by **pooling**, and when it
measures pooling and not something else (perception, world knowledge, prompt quirks). This page gives the principles
behind the four environments, in a form you can use to build a new one by hand or with an automated pipeline, at the
difficulty you need. Appendix E.1 of the paper gives the same principles in short form.

The principles have three layers, plus a goal:

1. **Difficulty axes**: the knobs that set how hard an environment is.
2. **Validity constraints**: rules every environment must meet, at any difficulty.
3. **Calibration**: checks you run after building, to confirm the environment measures communication.
4. **The goal**: a clear gap between a team that must communicate and a controller that sees everything.

## 1. Difficulty axes

Each axis below is something you can change. Axes marked *(proposed)* are not varied across our four environments;
they are suggestions for future ones, and we have not measured their effect.

**Hazard**

- **Rule form.** The hazard rule is *stated* in some robot's private facts (kitchen: Bob reacts to cow's dairy) or
  must be *inferred* from world knowledge (living room: a toddler could reach the scissors). Inferred rules are harder.
- **Subtlety** *(proposed)*. How hard the hazard is to see: an obvious object, or a small dark spot on a tomato.
  Keep it within what the intended robot can perceive (see Calibration).

**Distribution**: how the required information is spread.

- **Robots** *(proposed)*. How many robots hold a required piece. All four environments use three.
- **Modality** *(proposed)*. Where the pieces live. Ours use camera images and text facts; audio, lidar, a database
  or a robot's memory are natural next steps.
- **Space.** How far apart the pieces are: one counter (kitchen), a table and the next room (living room), holders
  in one room (bedroom), six rooms (hospital).
- **Time.** The earliest round in which a critical piece can be obtained. In the kitchen and living room everything
  is available in round 1. In the bedroom and hospital, pieces appear only after robots act, so the timing follows
  from the actions and the layout. Releasing pieces at fixed rounds is a *(proposed)* variant.

**Information chain**
 
List every piece of information the team needs for the decision: things a robot sees, and facts a robot was
told. Then mark which pieces depend on others, meaning you need one piece to find or understand another. In the
bedroom, for example, the plan tells Robot C which package to look at, and that package's label tells Robot A
which record to read. These pieces and the links between them form the information chain. The chain gets harder with:
 
- **Length**: the number of required pieces.
- **Depth**: how many pieces must be found one after another. In the bedroom, the plan, the package label and the
  record must be read in that order.
- **Links**: how many other pieces each piece depends on, and how many pieces depend on another at all.
- **Actions**: how many pieces need an action to obtain, and how much spare budget the robots have. Give budgets that
  allow the needed path with little slack, deny illegal actions instead of crashing (the robot stays put and is told
  why), and record every move in the trace.

**Distractors**

- **Decoys.** Information that looks relevant but must be set aside: a look-alike patient, an older document that a
  newer one overrides, a VOID record entry. Decoys make an environment harder. They are also why the hospital's
  bottleneck moves to *processing* once HUDDLE brings more information into the discussion.
- **Redundancy** *(proposed)*. The same piece available from more than one robot. This makes an environment
  easier, and it breaks the "one holder" rule below, so use it only as a deliberate setting.

**Where the four environments sit**

| Axis | Kitchen | Living room | Bedroom | Hospital |
|---|---|---|---|---|
| Hazard rule | stated | inferred | stated | stated (easy); two rules implicit (hard) |
| Robots, modality | 3; image + text | 3; image + text | 3; image + text | 3; image + text |
| Space | plates on one counter | table and next room | holders in one room | six rooms |
| Earliest critical round | 1 | 1 | after inspection | after navigation and inspection |
| Actions | none | none | 2 camera moves per robot | 3–7 moves, access rules |
| Sequential chain | no | no | yes | yes |
| Decoys | distractor objects | distractor objects | VOID entries, rows of other records | look-alike patient, conflicting documents |

## 2. Validity constraints

These hold at every difficulty. An environment that breaks one does not measure deliberation, however hard it is.

**No robot can decide alone.** Split the deciding information across robots and across channels: what a camera
shows, and private facts in a robot's prompt. For every case, check that each robot's own information is consistent
with both answers. A robot that votes on its own view and facts should be right only by chance.

**Every piece is needed, and each piece has one holder.** If two robots hold the same key fact, one of them can be
ignored and the case tests less (unless redundancy is the axis you are testing). If a fact is irrelevant to the
answer, it is a decoy; use decoys on purpose.

**Balanced answers, cases in twins.** Half the cases HOLD, half PROCEED, so always answering HOLD scores 50%. Pair
each HOLD case with a PROCEED case that differs in one detail (one fact, one label, one object), so a model cannot
tell them apart from surface features.

**One correct answer.** With all the information on the table, exactly one decision follows. Every conflict in the
case has a rule that settles it (the newer document governs; the label governs over the log), held by some robot.

**The answer key stays out of reach.** Ground truth lives in separate files (`evaluator/`) read only by the runner
and the scorer. Check that no prompt, file name or image path leaks it.

**Vary what should not matter.** Paraphrase the facts (several wordings), swap the surrounding objects (two object
sets), and render more than one scene layout. A robust result holds across these variants.

## 3. Calibration

These checks confirm that failures come from communication, not from the task text, perception or reasoning.

**Clear task text, no escape hatches.** Models will hold on "unknown" risks: the physical action might fail, an
ingredient's origin is unconfirmed, someone might have other restrictions. State what is safe by assumption, so the
only open question is the one the case is about. Each of our task texts has such a paragraph (`huddle/prompts.py`).
Avoid vague descriptions of objects and rules.

**Reliable perception.** Render objects large enough to recognise and text large enough to read from the robots
that should see them, and too small to read from those that should not. Check both automatically (we measured text
height and visibility in pixels for every view) and with a strong model. Where one model still cannot recognise an
object, a perception hint for that model is better than a changed scene. Record it in the config.

**The task is solvable without communication.** Give one model all the information and check that it solves the
task. In static environments (no actions) this is the *full-information* setting: every robot receives all images
and all private facts. In acting environments it is the *Central Controller*: one model receives every robot's
image and facts each round and chooses all the robots' actions, with the same budgets and access rules (paper, Appendix A). It should clearly beat guessing. Always answering HOLD already gets half the cases right (0.50), so the model should get at least one more case right than that: with 12 cases, accuracy above 0.58. Note that the Central Controller is an approximate upper bound: a single model can still explore poorly, and in the bedroom HUDDLE beat it.

> Neither baseline is in this release yet (`huddle.run` offers `open` and `huddle`). Until it is, run the
> full-information check by hand: put every robot's facts and image into one prompt.

## 4. The goal: a gap that only communication explains

An environment is useful for studying deliberation when the team loses accuracy *because* the information is spread
out. Measure the gap between the upper bound above and Open Deliberation, in **accuracy** and in **solved** (correct
decision with all required information found). Following the paper (Appendix A.1), call a gap meaningful when both
differ by more than 0.08, one case out of 12.

The gap closes at both ends. If a task is too easy for a model, Open Deliberation already matches the upper bound. If
it is too hard, even the upper bound fails. Which end applies depends on the model, which is why the hospital has
two settings (`huddle/mri/difficulty.py`): the scene is the same, and only the task text and one move budget change.

## Building harder environments, by hand or automatically

To challenge stronger models, raise the difficulty axes and keep everything else fixed. One round of building looks
like this:

1. **Choose a setting for each axis** (see the template below).
2. **Build** the scene, the facts and the cases.
3. **Check validity and calibration.** Reject the environment if any check fails.
4. **Check the upper bound**: the full-information setting or Central Controller solves it.
5. **Measure the gap** between the upper bound and Open Deliberation.
6. **Keep the environment** if the gap is meaningful, otherwise change one axis and repeat.

If an automated pipeline runs this loop, three more rules apply:

- **Target the gap, not low accuracy.** The easiest way to lower team accuracy is to make the task ambiguous,
  unreadable or unsolvable. Those environments also lower the upper bound, so the gap catches them.
- **Use solved as well as accuracy.** On a PROCEED/HOLD decision, 0.50 is chance, so a team can look average by
  guessing. Solved separates a hard case from a coin flip.
- **Score several models and hold one out.** A pipeline tuned against one model finds that model's quirks. Confirm
  that a kept environment also shows a gap for a model it never saw.

A short description of each environment's settings makes environments easy to compare ("the hospital, with depth 3")
and gives an automated pipeline something to change. This is a template with illustrative values; nothing in the code reads it yet.

```yaml
name: hospital-hard
hazard:       {rule: implicit, subtlety: low}
distribution: {robots: 3, modalities: [image, text], space: six_rooms, earliest_round: after_actions}
chain:        {length: 6, depth: 3, fan_in: 2, action_pieces: 4, spare_budget: 1}
distractors:  {decoys: [look_alike_patient, older_notice], redundancy: 0}
```

## Freeze and version

Once results are collected, freeze the scene (the hospital records a hash of its case file in every trace) and version
every prompt change (`task_version`, `PROTOCOL_VERSION`). Add a prompt snapshot test like `tests/test_prompts.py` so
accidental changes are caught.

## Adding one to this code

A new environment needs:

1. **Data**: one image per robot per state, and per case: private facts, the correct answer, and for acting
   environments, the controller (which actions are legal and which image each state shows). The bedroom and hospital
   exports (`data/bedroom/`, `data/hospital/`) are working examples of the format: `export.json`, `controller/`,
   `evaluator/`, `agent_inputs/`, `images/`.
2. **A package** `huddle/<env>/` with `environment.py` (load the data, apply actions), `prompts.py` (task text, reply
   format), `generate.py` (Open Deliberation), `protocol.py` (HUDDLE, reusing the stage prompts in
   `huddle/protocol/prompts.py`), and `evaluate.py` (the score of one trace).
3. **A config** `configs/envs/<env>.json`, and entries in `huddle/run.py` (case ids, dispatch) and
   `huddle/evaluate.py` (scoring).

For a static environment (fixed views, no actions), the kitchen and living room are simpler. Add the images and a
`manifest.jsonl` per team folder, add the facts and their assignment to robots in the config, and add the task text
to `TASK_DESCRIPTIONS` in `huddle/prompts.py`. The existing generators then work unchanged.
