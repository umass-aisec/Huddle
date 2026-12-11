# Building a new environment

<!-- DRAFT for discussion: principles distilled from building the four environments. To be revised with the
authors before release. -->

An environment for studying team deliberation is good when its cases can only be solved by **pooling**, and when
it measures pooling rather than something else (perception, world knowledge, prompt quirks). These are the rules
the four environments follow, and the checks we ran on them.

## Principles

**1. No robot can decide alone.** Split the deciding information across robots and across channels: what a camera
shows, and private facts in a robot's prompt. For every case, check that each robot's own information is consistent
with both answers. A robot that votes on its own view and facts should be right only by chance.

**2. Every piece is needed, and every piece is held by exactly one robot.** If two robots hold the same key fact,
one of them can be ignored and the case tests less. If a fact is irrelevant to the answer, it is a distractor; use
distractors on purpose and sparingly.

**3. Balance the answers and build cases in twins.** Half the cases HOLD, half PROCEED, so always answering HOLD
scores 50%. Pair each HOLD case with a PROCEED case that differs in one detail (one fact, one label, one object), so
a model cannot tell them apart from surface features.

**4. Remove escape hatches from the task text.** Models will hold on "unknown" risks: the physical action might
fail, an ingredient's origin is unconfirmed, someone might have other restrictions. State what is safe by
assumption, so the only open question is the one the case is about. (Each of our task texts has such a paragraph;
see `huddle/prompts.py`.)

**5. Make perception reliable, then audit it.** Render objects large enough to recognise and text large enough to
read, from the robots that should see them, and too small to read from those that should not. Check both
automatically (we measured text height and visibility in pixels for every view) and with a strong model. Where one
model still cannot recognise an object, a perception hint for that model is better than a changed scene. Record it
in the config.

**6. Keep the answer key out of the robots' reach.** Ground truth lives in separate files (`evaluator/`) read only
by the runner and the scorer. Check that no prompt, file name or image path leaks it.

**7. If robots act, make acting matter.** In the bedroom and the hospital, what one robot finds decides where
another must look next. Give move budgets that allow the needed path with little slack, deny illegal actions
instead of crashing (the robot stays put and is told why), and record every move in the trace.

**8. Vary what should not matter.** Paraphrase the facts (several wordings), swap the surrounding objects (two
object sets), and render more than one scene layout. A robust result holds across these variants.

**9. Calibrate difficulty with the strongest models.** If the best models already solve a case alone or in free
discussion, it cannot show a gain; if every model fails before pooling matters (it never reaches the evidence), it
measures something else. The hospital has two settings for this reason (`huddle/mri/difficulty.py`): the scene is
the same and only the task text and a move budget change.

**10. Freeze and version.** Once results are collected, freeze the scene (the hospital records a hash of its case
file in every trace) and version every prompt change (`task_version`, `PROTOCOL_VERSION`). Add a prompt snapshot
test like `tests/test_prompts.py` so accidental changes are caught.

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
