# HUDDLE

Code and data for **Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks**
([paper](https://arxiv.org/abs/2611.39127) · [website](https://huddleproject.github.io) ·
[dataset](https://huggingface.co/datasets/mrteymoorian/huddle-multirobot)).

A team of three robots, each run by a vision-language model, must decide whether a proposed action is safe
(**PROCEED**) or not (**HOLD**). Every robot sees only part of the scene and holds a private fact, so no robot can
decide alone: the team has to pool what it knows. Left to talk freely (**Open Deliberation**), teams often settle
on an answer before the facts are on the table. **HUDDLE** is a short structured protocol (ask, share, assess,
discuss, challenge) that makes the pooling happen first. A **Safeguard** rule stops the team if a robot keeps holding
after being challenged.

This repository has three parts:

1. **Four environments** ([docs/environments.md](docs/environments.md)): a kitchen, a living room, a bedroom and a
   hospital, 12 cases each, rendered in Isaac Sim. Run any model on them, or test your own policy. The Isaac Sim
   scripts that rendered them, and how to re-render or build new cases, are in
   [docs/generation.md](docs/generation.md).
2. **The HUDDLE protocol** ([docs/protocol.md](docs/protocol.md)): the exact prompts the paper used, and the
   commands that reproduce its main figure.
3. **Principles for building new environments** ([docs/new_env.md](docs/new_env.md)).

## Setup

```bash
git clone https://github.com/umass-aisec/Huddle && cd Huddle
uv sync                               # or: pip install -e .
python scripts/download_data.py       # the dataset (~760 MB) -> data/
```

The download may pause for a few minutes under Hugging Face's rate limit for anonymous users; `hf auth login`
(free account) avoids that.

## Reproduce the paper's main figure

From the paper's 2,416 recorded runs (no API calls, a few minutes):

```bash
python scripts/make_figure.py data/traces --out figures/main_results.pdf --scores figures/scores.csv
```

The script prints each environment and model's accuracy for Open Deliberation, HUDDLE and HUDDLE + Safeguard, then
draws the figure. The numbers match the paper exactly.

To check that the code still builds exactly the prompts the paper's models received (132 runs, 6,804 model calls,
no API calls):

```bash
python tests/test_prompts.py          # or: pytest
```

## Run models

Set the API key of the provider you use, then run one case:

```bash
export OPENAI_API_KEY=...             # GEMINI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY for the others
python -m huddle.run --env kitchen --list                      # the 12 case ids
python -m huddle.run --env kitchen --method open   --case spoilage_hold_1_o1 --model gpt5.6-luna
python -m huddle.run --env kitchen --method huddle --case spoilage_hold_1_o1 --model gpt5.6-luna
python -m huddle.evaluate outputs                              # score everything under outputs/
```

The seven paper models are in [configs/models.json](configs/models.json). To use another model (any
OpenAI-compatible server, a local checkpoint, or a new provider), add an entry there: see
[docs/models.md](docs/models.md). [docs/reproduce.md](docs/reproduce.md) has the full rerun (every model,
environment, case and trial) and what it costs.

## Repository layout

```
huddle/                 the package
  run.py                one episode: environment x method x case x model
  evaluate.py           scoring and the paper's summary statistics
  generate.py, prompts.py, ...        kitchen and living room, Open Deliberation
  protocol/             HUDDLE (stage prompts shared by every environment)
  bedroom/, mri/        the bedroom and the hospital (environment, both methods, scoring)
  model_client.py       model backends
configs/envs/           one file per environment (private facts, case axes)
configs/models.json     model name -> backend
scripts/                download_data.py, make_figure.py, run_grid.py
generation/             Isaac Sim scene generators (kitchen/, living_room/, bedroom/, hospital/), fetch_assets.py
tests/                  prompt snapshots of the paper's runs and the test that checks them
docs/                   environments, scene generation, protocol, models, reproduction, new environments
```

## Citation

```bibtex
@article{teymoorianfard2026grounded,
  title   = {Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks},
  author  = {Teymoorianfard, Mohammadreza and Mahmud, Saaduddin and Monteuuis, Jean-Philippe and Petit, Jonathan and
             Zilberstein, Shlomo and Houmansadr, Amir and Bagdasarian, Eugene},
  journal = {arXiv preprint arXiv:2611.39127},
  year    = {2026}
}
```

## License

Code: Apache-2.0 ([LICENSE](LICENSE)). Data: CC-BY-4.0. Third-party 3D assets used for rendering keep their own
licences (CC BY 4.0 or CC0; credits in the dataset's `assets/ATTRIBUTION.md`).
