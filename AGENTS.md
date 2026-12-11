# Notes for coding agents (and humans)

What this repository is, how it is laid out, and the rules that keep its results valid. Read README.md first for
the user-facing view.

## What must not change by accident

- **Prompts.** Every string a model receives (task texts, stage instructions, reply formats, the blackboard and
  recap renderers) is pinned by `tests/snapshots/prompt_fingerprints.json`: the SHA-256 of each call of 132
  paper runs. Run `python tests/test_prompts.py` (or `pytest`, ~30 s, no API calls) after any change under
  `huddle/`. If it fails, you changed what models see. Revert, or if the change is intended, bump the version
  (`TASK_VERSIONS` in `huddle/prompts.py`, `PROTOCOL_VERSION` in the protocol module) and say so. Never regenerate
  the snapshots to make the test pass.
- **Scoring.** `huddle/evaluate.py` reproduces the paper's figure exactly from `data/traces`. After changing it (or
  the environment scorers `huddle/bedroom/evaluate.py`, `huddle/mri/evaluate.py`), run
  `python scripts/make_figure.py data/traces --out /tmp/check.pdf` and compare the printed table with the paper.
- **Trace format.** Traces keep a few fields the release does not vary (`arm`, `topology`, `reveal_mode`,
  `star_center`, `ablate`), so new traces have the same schema as the paper's. Leave them.

## Layout

| Path | What |
|---|---|
| `huddle/run.py` | Entry point. Maps (env, method, case, model) to the argument namespace the generators expect, using the original scripts' defaults, and dispatches. `--list` prints case ids. |
| `huddle/generate.py`, `prompts.py`, `stage.py` | Kitchen and living room, Open Deliberation |
| `huddle/protocol/` | HUDDLE for kitchen and living room (`generate.py`), and the stage prompts and parsers every environment's HUDDLE uses (`prompts.py`, `stage.py`) |
| `huddle/bedroom/`, `huddle/mri/` | Bedroom and hospital: `environment.py` (data + action controller), `prompts.py`, `generate.py` (Open Deliberation), `protocol.py` (HUDDLE), `evaluate.py`. `mri/difficulty.py` holds the hospital's easy setting. |
| `huddle/dataset.py`, `variants.py`, `facts.py` | Kitchen/living-room images, case axes (hazard, fact set, wording, objects), private-fact assignment |
| `huddle/model_client.py` | Backends. `use_client()` overrides them (tests use it to replay recorded replies). |
| `huddle/evaluate.py` | One trace → one row; `summarize` → the figure's numbers |
| `configs/envs/*.json` | Per-environment data paths (relative to the data folder), facts, case axes |
| `configs/models.json` | Model name → backend; keys come from `${ENV_VARS}` |
| `scripts/` | `download_data.py`, `make_figure.py`, `run_grid.py` |
| `generation/` | Isaac Sim 5.1 scene generators, one folder per environment; `fetch_assets.py` + `assets.json` (every mesh with its SHA-256); `compare.py` (re-render vs release). Not imported by `huddle/`. See docs/generation.md. |
| `tests/` | `test_prompts.py`, its snapshots and the recorded replies (`fixtures/`) |

The data folder is `--data`, else `$HUDDLE_DATA`, else `./data` (`kitchen/`, `living_room/`, `bedroom/`,
`hospital/`, `traces/`, `prompts/`; from Hugging Face via `scripts/download_data.py`). It is not in git.

## Working rules

- **Do not call paid APIs without the user's say-so.** Use the replay client (see `tests/test_prompts.py`) or a
  stub client to exercise code paths. One hospital episode is about 100 model calls.
- **No secrets in files.** API keys go in environment variables, referenced as `${VAR}` in `configs/models.json`.
  Do not commit `.env` files, traces with endpoint URLs, or absolute paths from your machine.
- **Keep the scope.** This release has the paper's settings only: three robots, a shared blackboard, Open
  Deliberation and HUDDLE. Ablations, other team sizes and other topologies are not part of it.
- **Style.** Plain Python 3.10+, standard library plus the dependencies in `pyproject.toml`. Short docstrings that
  say what and why. Match the surrounding code.
- **Scene generators.** Changes under `generation/` change images only after a re-render; check a re-render with
  `generation/compare.py` against the released folder. Rendering needs an RT-core GPU; do not start it on a login
  node. The bedroom's captures record hashes of its source files and the hospital's export records hashes of
  `cases.yaml` and `config.yaml`, so edits there make existing renders stale until the next render.

## Common tasks

```bash
python -m huddle.run --env bedroom --list
python -m huddle.run --env bedroom --method huddle --case duplicate_dose_identity_bottles --model gpt5.6-luna
python -m huddle.evaluate outputs                 # summary table of every trace under outputs/
python tests/test_prompts.py bedroom_huddle       # one setting of the prompt test
```

Adding a model: an entry in `configs/models.json` (docs/models.md). Adding an environment: docs/new_env.md.
