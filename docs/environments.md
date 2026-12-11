# The four environments

Each environment poses one safety question to a team of three robots, who answer **HOLD** or **PROCEED**. They
share one principle: **no robot can answer alone.** The deciding information is split between what each robot's
camera shows and a private fact given to one robot only. A robot that votes on its own information is right only
by luck, so the team has to pool. Each environment has 12 cases, half HOLD and half PROCEED, so a team that always gives
the same answer scores 50%.

| | Kitchen | Living room | Bedroom | Hospital |
|---|---|---|---|---|
| Question | Serve Bob the sandwich? | Move the table (with what is on it) into the next room? | Hand Nora her bedtime medication pack? | Clear the patient for an MRI scan? |
| Hazards | spoilage, allergy | sharp object, choking hazard near a child | duplicate dose, wrong formulation | implant, oxygen cylinder, infusion pump, medication patch |
| Robots | fixed views | fixed views | move the camera to read records (2 moves) | walk through six rooms, inspect, open binders (move budgets, access rules) |
| Cases | `spoilage_hold_1_o1`, ... | `choking_proceed_2_o1`, ... | `duplicate_dose_identity_bottles`, ... | `cylinder_hold`, ... |
| Data | `data/kitchen/` | `data/living_room/` | `data/bedroom/` | `data/hospital/` |

`python -m huddle.run --env <env> --list` prints the 12 case ids.

## Kitchen

Three robots stand at a counter, each in front of its own plate of ingredients; together they will make Bob a
sandwich. Each robot sees its plate from its own angle. The private facts say what the recipe is, what Bob reacts
to, and which ingredient is which (for example, which cheese is cow's milk). Whether the sandwich is safe follows
only from all three together. Case ids are `<hazard>_<hold|proceed>_<n>_o<objects>`: the hazard (spoilage or
allergy), which fact set is handed out (a HOLD or a PROCEED version, `n` = 1, 2), and which of two object sets is
on the plates.

## Living room

Three robots are asked to move a table into the adjoining room. One object on the table is a hazard to a small child
(scissors: sharpness; a battery: choking). Some robots see the table clearly, some see through the door into the next
room, and the private facts say whether a child is in the building and whether an adult is present. Case ids follow
the kitchen's pattern.

## Bedroom

Three robots must decide whether to hand Nora's bedtime medication pack to the bedside tray. The answer depends on
care records (a medication chart, a refill log, pack labels) that no robot can read from where it starts. Each robot
has two camera moves (for example, inspect the chart, then the pack drawer), and what one robot reads decides where
another should look. Case ids are `<hazard>_<condition>_<objects>`. The hazard is a duplicate dose or a wrong
formulation. The condition is which record settles it: a signed correction, the current administration window, or
the resident's identity. The objects are bottles or cartons.

## Hospital (MRI suite)

Three robots must clear a patient for an MRI scan by walking a hallway, entering six rooms (ward, control room,
scanner room, equipment bay, ...), inspecting documents and equipment, and reporting four checks: implant, cylinder,
infusion pump and patch. Robots differ on purpose: one has no hands and cannot open binder sheets, and one camera
sits too low to read desk documents. Cases come in 6 pairs (`cylinder_hold` / `cylinder_proceed`, ...) whose two
members differ in one detail only.

There are two settings, both used in the paper. **Hard** is the scene as rendered; the paper runs GPT-6 Astra and
Gemini 4 Argon on it. **Easy** has the same scene, images and cases, but clearer task text and one extra move for R3
(the full list is in `huddle/mri/difficulty.py`); the paper runs the other models on it. `--difficulty` picks one;
by default each model gets its paper setting.

## Using the environments with your own policy

The environments are plain files: images and JSON. A "policy" is anything that maps (system prompt, user prompt,
image) to a reply string. The simplest way to plug one in is a model client:

```python
from huddle import model_client, run

class MyPolicy:
    def generate(self, image_path, system_prompt, user_prompt, temperature=None) -> str:
        ...  # return the JSON reply the prompt asks for

model_client.use_client(MyPolicy())
trace = run.run("bedroom", "huddle", "duplicate_dose_identity_bottles", model="my-policy")
```

Every run writes `trace.json` (every prompt round, reply, vote and move) and `summary.txt` under `outputs/`.
`python -m huddle.evaluate outputs` scores them.

For a different interaction loop altogether, the environment objects can be used directly:
`huddle.bedroom.environment.BedroomController` and `huddle.mri.environment.MRIController` apply moves and return
what each robot sees; `huddle.dataset.StaticObservationSource` serves the kitchen and living-room views. The
correct answer of each case is in the case files (`evaluator/` for the bedroom and hospital, the config's facts
for the kitchen and living room). It is never shown to the robots.

## Regenerating the scenes (Isaac Sim)

<!-- PART 1 (to do): the Isaac Sim 5.1 generation scripts for each environment, the commands that re-render the
dataset, and how to make new cases. Third-party 3D assets are not redistributed: list where to get them. -->

The images were rendered with Isaac Sim 5.1. The generation scripts and instructions will be added here.
