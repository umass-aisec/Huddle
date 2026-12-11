# Reproducing the paper's results

There are three levels, from cheapest to most expensive.

## 1. Redraw the main figure from the paper's runs (free, minutes)

```bash
python scripts/download_data.py --parts environments traces
python scripts/make_figure.py data/traces --out figures/main_results.pdf --scores figures/scores.csv
```

This scores the 2,416 recorded runs with `huddle/evaluate.py` and draws the figure. It prints a table per
environment and model (cases, trials, Open Deliberation, HUDDLE, HUDDLE + Safeguard), which matches the paper's
figure to the last digit. `--scores` caches the per-run scores, so a second call only draws.

To look at single runs: every `trace.json` holds each round's prompts context, replies and votes, and a readable
`summary.txt` is written next to new runs. `python -m huddle.evaluate path/to/trace.json` prints one run's score.

## 2. Check the prompts (free, ~30 s)

```bash
python tests/test_prompts.py
```

For the first trial of every case (132 runs), the test feeds the run's recorded replies back through the current
code and compares every prompt it builds (system, user, temperature, image bytes) with what the paper's model
received: 6,804 calls. Passing means a new run sends the models the same prompts as the paper.

## 3. Rerun the models (paid)

```bash
export OPENAI_API_KEY=... GEMINI_API_KEY=... ANTHROPIC_API_KEY=... XAI_API_KEY=...
python scripts/run_grid.py --dry-run | wc -l                       # 2,424 runs (the figure has 2,416: a few planned runs are missing)
python scripts/run_grid.py --envs living_room --models gpt5.6-luna # one slice: 120 runs
python scripts/make_figure.py outputs --out figures/rerun.pdf
```

`run_grid.py` covers every environment, model, case and method, with the paper's trial counts (2 for GPT-6 Astra
and Gemini 4 Argon and for every hospital run, 5 otherwise). `--dry-run` prints the commands, so you can run them
in parallel (`xargs -P`) or on a cluster.

**Expect the same picture, not the same digits.** Hosted models are not deterministic at their default
temperature, and providers update models behind the same name, so individual decisions differ from run to run. The
trial averages and the gains are what the paper reports, with standard errors.

**Cost.** Measured in the living room, one episode cost about $0.86 with GPT-6 Astra, $0.24 with Gemini 4 Argon,
$0.02–0.03 with GPT-5.6 Luna and $0.05–0.06 with Gemini 3.5 Flash-Lite (Open Deliberation and HUDDLE are within
~40% of each other). The bedroom and the hospital have more rounds and longer prompts (the hospital runs 24
rounds) and cost several times more per episode. Run one slice and check its cost before the full grid.

### Settings the figure uses

| Environment | Open Deliberation | HUDDLE |
|---|---|---|
| Kitchen, living room | 10 rounds | S1–S3, 3 discussion rounds, S5 (protocol version 5) |
| Bedroom | 10 rounds, 2 camera moves | 12 discussion rounds incl. final assessment (`staged_react`, version 8) |
| Hospital | 24 rounds | opening huddle, 24 discussion rounds, final assessment, S5 (`huddle_once`, version 2) |

Hospital difficulty: hard for GPT-6 Astra and Gemini 4 Argon, easy for the rest (`--difficulty` overrides). In the
kitchen, Grok 4.3 does not recognise the bread roll in robot 1's image, so its runs add one line to that robot's
facts ("The item on the plate in front of you is a seeded bread roll."). It is set in `configs/envs/kitchen.json`
(`perception_hints`) and applies automatically with `--model grok4.3`.
