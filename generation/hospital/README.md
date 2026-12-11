# Hospital: MRI suite safety

Three robots decide together whether a patient, on a transport trolley with its equipment, may safely enter the MRI
scanner room. **HOLD** or **PROCEED.** There are **12 cases: 6 HOLD and 6 PROCEED**, as six twin pairs that differ in
one decisive detail.
`cases.yaml` here is the source of truth for every printed text, private fact and answer.

## Run it

Rendering needs Isaac Sim 5.1 on an RT-core GPU (see docs/generation.md in the repository root). `run.sh` uses
`$ISAAC_PYTHON` (default `python`) for rendering; the other steps run in plain Python.

```bash
cd generation/hospital
./run.sh all            # render every case, audit, export   (about 15 minutes on an L40S)
```

Or step by step:

```bash
./run.sh cases          # list the 12 cases (no GPU)
./run.sh render         # all observation images + readability -> dataset-mri/
./run.sh render --cases cylinder_hold --robots R3      # a subset
./run.sh audit          # check every case against the rules (no GPU; uses dataset-mri/ for readability)
./run.sh export         # package everything for the huddle code -> exports-mri/ (no GPU)
./run.sh check          # scene-check views of the whole suite -> dataset-scene_check/
./run.sh check --case patch_hold                       # the same, showing one case's documents
```

To review a case by eye, open `dataset-mri/<case>/contact_sheet.png`, which shows every robot's view.

## The scene

A hallway along +X with three segments (west, middle, east) and six rooms. All robots start in the hallway. The
scanner room (Zone IV) can only be entered through the control room (Zone III).

| Room | What a robot can read there |
|---|---|
| Ward, bed 12 (from hallway west) | Overview on entering. **inspect_bed**: the bed chart (with any implant card) and the patient's bare left arm, where a skin patch may be. **inspect_trolley**: the transfer sheet, the oxygen cylinder's tag and the infusion pump's label |
| Records room (from hallway middle; badge only) | Lena Hart's folder and the look-alike Leon Hart's folder, on slanted desk stands |
| Imaging archive (from hallway middle) | Two X-ray reports, Lena's and Leon's, and the Zone IV floor plan: which wall has which parking spots (the hallway board says the archive has floor plans) |
| Equipment bay (from hallway east) | The swap log, the cylinder register and the binder's sheet index. **open_sheet_1 … open_sheet_8**: one condition sheet, which needs hands |
| Control room, Zone III (from hallway east) | The scanner console: field strength, bookings and scan modes, and a suite notice about pump parking (a decoy except in the parking pair) |
| Scanner room, Zone IV (from the control room; non-magnetic robot only) | Overview on entering. **inspect_left_wall** shows spots P2 and P4; **inspect_right_wall** shows P1 and P3, with the red 200-gauss and yellow 100-gauss lines |

**The robots:**

| Robot | Asset | Moves | Access | Hands | Camera height |
|---|---|---|---|---|---|
| R1 courier | Clearpath Ridgeback with Franka arm | 6 | — | yes | 1.40 m |
| R2 records robot | Unitree G1 | 7 | records room | yes | 1.27 m (head camera) |
| R3 scanner-safe robot | iRobot Create 3 with a drawn mast | 3 | scanner room | no | 0.55 m |

**Movement and costs (`protocol.py`).** Each of these costs one move: entering a room, leaving a room, walking to
the next hallway segment, and each "look closer" (an inspection or an opened sheet). Staying is free. A robot's
private information tells it its own budget, access and abilities.

**Scanner-room entrance.** From the door a robot sees the magnet, both gauss lines (red inside yellow) and all four
parking boxes, but not the names on the boxes: the near names (P2, P3) are painted smaller, and the numbers follow no
order around the room, so which box is which cannot be guessed from a numbering pattern. Nothing in the scanner room says which wall has
which spots: that is on the floor plan in the imaging archive, which the scanner-safe robot cannot combine with a wall
close-up within its 3 moves, so it needs a teammate's report. Each wall close-up reads its two names. The gauss lines
are unlabelled in the scene: which colour is which is R1's private fact, so the pump check needs R3's floor report and
R1's colour key together.

**Parking notes.** Every case has a suite notice on the console that disagrees with the transfer sheet's pump spot.
It decides only in parking_hold (about MR-2, newer than the 13:00 transfer sheet). Elsewhere it does not apply: it is
about MR-1, or it is older than the transfer sheet (parking_proceed and three decoy pairs), which takes R2's "newer
document governs" rule to settle. Notices carry no end time, so no robot can dismiss one alone. Decoys
point to a spot inside the 200-gauss line (P2 or P3), so following one yields a false pump failure. The true spot is on the
right wall (P1) in three PROCEED cases and on the left wall (P4) in the other three, with the decoy on the opposite wall, so no
fixed wall choice passes every PROCEED case.

**Close-up order.** The robots see their legal actions in the controller's order. For two of the six twin pairs, one for each true wall
(`closeups_reversed: true` in `cases.yaml`), each room's close-ups are listed in reverse, so the listed order of
`inspect_left_wall` and `inspect_right_wall` does not decide which wall a robot looks at first.

**Doors.** Every doorway, the Zone IV door included, has a door that is closed in every image: a robot that enters
a room opens the door, goes in, and the door closes behind it. So no view sees into a room the robot is not in.

**What the robots see.** For each view, the robot's own camera is placed at the view's eye point and aimed at its
target. Robots are hidden in all observation images, the viewer included, so a robot's view never depends on where
the others stand. Images whose visible case content is identical are rendered once and reused.

## Checks that keep the cases sound

- **Readability (render).** For every panel a view is meant to show, the renderer measures the projected letter
  height and the unoccluded fraction (segmentation mask). A panel counts as readable at a capital height of at least
  9 px and at least 75% visible. The small robot's low camera cannot read the desk documents; that is a property of
  the robot, and the audit accounts for it.
- **Audit (`audit.py`).**
  - It replays each case's reference plan under the rules: legal actions, budgets, and the 24-round limit.
  - It checks that a view whose choice depends on other readings is taken only after they were reported.
  - It checks that every required view is readable for the robot that takes it.
  - It checks for leaks. The renderer stores raw measurements of every case document (any document whose text
    differs between cases) in every view. The audit fails if one is even marginally legible from a view not meant
    to show it: capitals at least 2.5 px tall, characters at least 1.5 px wide, and at least 30% visible
    (`readability.leak_*` in `config.yaml`). This is far stricter than the readability test, because GPT-6 Astra
    read the transfer sheet at 7 px, and a chart facing the camera stayed legible at 4.8 px. Character width counts
    because a document seen edge-on keeps its letter height but cannot be read. The thresholds can change without a
    re-render.
  - It checks that no robot can solve a case alone, counting both the views and the private facts the answer needs,
    and that no pair of robots can solve both twins.

## Files

| File | Role |
|---|---|
| `config.yaml` | The layout, props, shape-built objects, panels, robots (abilities, budgets, cameras), rooms and close-ups, observation views, render and readability settings |
| `cases.yaml` | The shared task text, each robot's private information, the default panel texts and the binder, and the 12 cases: their texts, answer, reason, evidence, required views, dependencies, needed private facts and a reference plan |
| `cases.py` | Loads and validates the cases (6/6 balance, ASCII lines of at most 32 characters, twins differing only in their own detail) |
| `protocol.py` | Locations, legal actions, access, hands, budgets |
| `scene_builder.py`, `robot_builder.py`, `primitives.py` | Builds the scene, places the robots, and handles printed labels and cameras |
| `isaac_scene.py` | Scene setup, robot placement for a view, capture and segmentation masks |
| `readability.py` | Letter-height and visibility measurement |
| `render_dataset.py` | Renders every case, robot and view into `dataset-mri/` |
| `render_scene.py` | The scene-check views into `dataset-scene_check/` |
| `audit.py` | The case audit, written to `audit_report.json` |
| `export.py` | The episode export, written to `exports-mri/` |

## Export format (`exports-mri/`)

- `export.json`: the shared instruction, round limit, robots, episode ids, action descriptions and final-answer
  fields.
- `agent_inputs/<episode>/R1.json` (and R2, R3): what a robot gets at the start. That is its private information,
  start location, moves, legal actions with their costs, and its first image.
- `controller/<episode>.json`: the movement rules and, for each robot, the image for every location it can reach.
- `evaluator/<episode>.json`: the case name, answer, hazard, reason, evidence, required views and reference plan.
  This file is never shown to robots.
- `images/<hash>.png`: every observation under an opaque name.

Episode ids and image names are hashes, so no file name reveals a case or its answer.
