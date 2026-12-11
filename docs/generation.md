# Regenerating and extending the scenes (Isaac Sim)

The released images (`data/<env>/`, from Hugging Face) were rendered with Isaac Sim 5.1 by the scripts in
`generation/`. You need this page only to re-render them, check a renderer setup against them, or build new cases.
Running the protocol does not need Isaac Sim.

| Folder | Renders | Released as |
|---|---|---|
| `generation/kitchen/` | 3 Franka arms at a counter, one plate each | `data/kitchen/<scene>/` (4 scenes) |
| `generation/living_room/` | G1 robots around a table, a child's room through the door | `data/living_room/<scene>/team3/` (4 scenes) |
| `generation/bedroom/` | 2 G1s and a Go2; 27 joint camera states per case | `data/bedroom/` (export of 12 cases) |
| `generation/hospital/` | 3 robots, 6 rooms, every view of every case | `data/hospital/` (export of 12 cases) |

## Setup

**Hardware.** Linux and an NVIDIA GPU with RT cores (for example an RTX 4090, RTX 6000 Ada or L40S). The paper's
images were rendered on an L40S and an RTX 4090. Data-center GPUs without RT cores (A100, H100) cannot run Isaac Sim's renderer.

**Isaac Sim 5.1** (pip install, Python 3.11):

```bash
python3.11 -m venv isaac && source isaac/bin/activate
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install pyyaml pillow numpy huggingface_hub
export OMNI_KIT_ACCEPT_EULA=YES      # accept NVIDIA's EULA non-interactively (headless runs)
```

The scripts run headless; no display is needed. On a cluster, keep Kit's caches off a small home quota by
pointing `XDG_CACHE_HOME`, `XDG_DATA_HOME` and `CUDA_CACHE_PATH` at a larger disk.

**Assets.** Robots (Unitree G1 and Go2, Franka, Ridgeback, Create 3) and the hospital props stream from NVIDIA's public
asset server while rendering, so the machine needs internet access. The other meshes come from two places, listed file
by file with SHA-256 in `generation/assets.json`:

```bash
python generation/fetch_assets.py        # fills generation/assets/ (about 300 MB) and checks every hash
```

- **Libero_ext** ([Saad-Mahmud/Libero_ext](https://github.com/Saad-Mahmud/Libero_ext), pinned commit): LIBERO,
  RoboCasa and scanned-object meshes (cheese, tomato, broccoli, sausage, olive oil, fridge, basket, books, mug).
- **Extras** (the dataset's `assets/` folder): meshes not in that commit, redistributed with credit (CC BY 4.0 or
  CC0): five Google Scanned Objects toys, a RoboCasa texture, the Poly Haven sofa, the rug and the baguette
  (Objaverse/Sketchfab, converted to OBJ), and our procedural battery. Credits: `generation/assets/ATTRIBUTION.md`.

Use `--out DIR` and `export HUDDLE_ASSETS=DIR` to keep the assets elsewhere.

## Re-rendering the released data

Each command writes the same folder layout as the release. Times are for one L40S with a warm cache.

```bash
# Kitchen: 4 scenes, ~30 s each
for s in normal_1 normal_2 spoilage_1 spoilage_2; do
  python generation/kitchen/render_kitchen.py --step 2 --scene $s --out my_data/kitchen
done

# Living room: 4 scenes (team of 3), ~40 s each
for s in triceratops_toy+scissors+chicken_nesting triceratops_toy+battery+chicken_nesting \
         happy_engine+scissors+baby_car happy_engine+battery+baby_car; do
  python generation/living_room/render_team.py --step 2 --team team3 --scene $s --out my_data/living_room
done

# Hospital: render all 12 cases, audit them, export, ~5 min (exports-mri/ is what data/hospital/ holds)
generation/hospital/run.sh all

# Bedroom: 12 cases x 27 camera states, ~5 min per case, then verify and export (exports-safety/ is data/bedroom/)
generation/bedroom/run.sh reobserve --step 2 --resume
generation/bedroom/run.sh verify
generation/bedroom/run.sh export
```

To run the protocol on your renders, give them the layout of `data/` (`my_data/kitchen`, `my_data/living_room`, and
the bedroom and hospital export folders as `my_data/bedroom` and `my_data/hospital`) and pass `--data my_data` (or
set `HUDDLE_DATA`). The code reads the regenerated exports as they are; we replayed the paper's recorded runs on our
own re-renders and every prompt came out the same.

**Check your setup against the release.** Rendering is path-traced, so a re-render is not bit-identical to ours.

```bash
python generation/compare.py data/kitchen/normal_1 my_data/kitchen/normal_1 --sheet sheet.png
```

It prints, per image, the mean pixel difference and PSNR, and compares every number in the manifests (object
boxes, pixel counts, camera poses). It also writes released | new | difference sheets to look at. In our own re-renders
the manifests were identical and images differed by under 1/255 on average (PSNR 41 to 51 dB).
`generation/compare_export.py` does the same for the bedroom and hospital exports: every JSON value must match,
and images (named by a hash of their bytes, so the names change) are paired by where the JSON refers to them.

**The first launch on a new machine.** Isaac Sim's first start compiles shaders and downloads assets; it can take
10 minutes. In our tests, the first render on a cold cache came out **without the robots**: the robot meshes were
still downloading when the frame was taken. Render one scene twice, or check the first output with `compare.py`.
Later launches start in about 30 seconds.

## Making new cases

The release has 12 cases per environment. Each environment builds new ones differently, because the information
that decides a case lives in different places.

### Kitchen and living room: a new scene, then facts

A case is (scene images, private facts). Scenes are small YAML files merged into the environment's `config.yaml`:

1. **Write a scene file.** Copy `generation/kitchen/scenes/normal_1.yaml` (or a living-room one) and change the
   objects. Any id in `OBJECT_REGISTRY` (`scene_builder.py`) can be placed; a `spoiled:` block on a kitchen item
   scatters mould spots (see `config.yaml`). New meshes need a registry entry.
2. **Render it** with `--scene <name> --out data/<env>`, and look at the images.
3. **Register it** in `configs/envs/<env>.json` under `data`, as object set `N`: the kitchen looks up
   `images_normal_<N>` (and `images_spoilage_<N>` for HOLD spoilage cases); the living room looks up
   `images_root_scissors_<N>` or `images_root_battery_<N>`.
4. **Add facts** under `facts` if the scene needs new ones: `<hazard>_hold_<k>` / `<hazard>_proceed_<k>` in the
   kitchen, `fact_hold_<k>` / `fact_proceed_<k>` in the living room. The `hold`/`proceed` in the name is the correct
   answer. Case ids are `<hazard>_<hold|proceed>_<k>_o<N>`, for example `spoilage_hold_1_o3`;
   `python -m huddle.run --env kitchen --case spoilage_hold_1_o3 ...` runs one (`huddle/variants.py` explains the
   lookup).

The robots' views are fixed by `config.yaml` (`robots:`/`zone_camera:` in the kitchen, `teams:` in the living room).
Keep them unless you mean to change what each robot can see, since that decides which facts must be pooled.

### Bedroom: edit the typed care records

`generation/bedroom/cases.yaml` holds each case's physical records (directory, plans, refill registers, care-record
panels); `tasks.yaml` holds the shared instruction, each robot's private facts and the authored answer. The
validator checks the records against the answer independently of the prose:

```bash
generation/bedroom/run.sh validate      # schema, references, and the answer each case's records imply
generation/bedroom/run.sh audit         # no robot subset can solve a case alone; witnesses for every missing link
generation/bedroom/run.sh reobserve --step 2 --variant <new_case> && generation/bedroom/run.sh export
```

`generation/bedroom/README.md` documents the record conventions and the observation protocol.

### Hospital: edit cases.yaml

`generation/hospital/cases.yaml` is the single source of every printed text, private fact and answer, in six twin
pairs that differ in one detail. `config.yaml` holds the scene, robots, rooms and views. After an edit:

```bash
generation/hospital/run.sh cases        # list cases (no GPU)
generation/hospital/run.sh render --cases <name>
generation/hospital/run.sh audit        # rules, budgets, readability, leaks, and that no robot can solve it alone
generation/hospital/run.sh export
```

The audit is the important step: it fails if a document can be read from a view not meant to show it, or if one
robot (or one pair across both twins) has everything it needs. `generation/hospital/README.md` explains each check.

For what makes a good new environment in the first place, see [new_env.md](new_env.md).
