# The HUDDLE protocol

Two ways for the same team of three robots to reach a HOLD/PROCEED decision. Same models, same images and the
same private facts; only the conversation differs.

## Open Deliberation (the baseline)

Every round, each robot sees its image, its private facts and the shared blackboard (every robot's earlier replies),
and answers with `rationale`, `vote`, `confidence` and an optional `message` to the team. Rounds always run to
the end: 10 in the kitchen, living room and bedroom, 24 in the hospital, where robots also move. The team decision
is the majority of the robots' latest votes.

Code: `huddle/generate.py` (kitchen, living room), `huddle/bedroom/generate.py`, `huddle/mri/generate.py`.

## HUDDLE

A fixed sequence of steps, each with its own instruction and reply format (`huddle/protocol/prompts.py`):

| Step | Rounds | What each robot does |
|---|---|---|
| **S1 Grounding** | ask, answer | Ask the team what it needs to know; then answer the questions it can. No vote. |
| **S2 Share** | facts, observations | State its private facts; then describe what its camera shows, now knowing what the others are looking for. No vote. |
| **S3 Assess** | 1 | A first vote, with the information picture so far, the safety facts and what is still uncertain. |
| **S4 Discuss** | 3 (kitchen, living room) | Discuss and revise votes, seeing a numbered recap of S1–S3. |
| **S5 Challenge** | 1 + 1 | Everyone reaffirms or changes their vote. If HOLD is a strict minority, the challenge is worded more forcefully, and the robots still holding answer one more round (`challenge_ack`). |

Two team decisions come out of one run:

- **HUDDLE** is the majority vote at the end of S4.
- **HUDDLE + Safeguard** is the majority after S5, except that a robot that still holds through `challenge_ack`
  stops the team (HOLD). A safety-critical minority cannot be outvoted without a final, explicit look.

### In the environments where robots act

In the bedroom and the hospital, robots must move to see what matters (inspect a document; walk to another room). The
steps stay the same; S4 is where the acting happens:

- **Bedroom** (`huddle/bedroom/protocol.py`, protocol `staged_react`): S4 has 12 rounds. In rounds 1–11, each robot
  may choose a camera move. A move is *announced* on the blackboard, with the robot's plan, the round it is chosen,
  and carried out after the next round only if the robot chooses it again. Round 12 is the final assessment
  (vote, status, the package and 11 evidence fields). Each robot has 2 moves.
- **Hospital** (`huddle/mri/protocol.py`, protocol `huddle_once`): S1–S3 form an opening huddle with a team plan. S4
  has 24 rounds of discussion with announce-then-act moves through six rooms, then one final-assessment round
  (vote, status, the failed check, evidence). S5 as above.

## Exact prompts

The prompts in this repository are the ones the paper's models received, character for character. `tests/` holds
the record: for the first trial of every case, the SHA-256 of every call (system prompt, user prompt,
temperature, and each image's bytes), 6,804 calls over 132 runs. The test replays each run's recorded replies
through the code and compares:

```bash
python tests/test_prompts.py                       # all 11 settings, ~30 s, no API calls
python tests/test_prompts.py kitchen_huddle        # one setting
```

The full text of every prompt is in the dataset (`data/prompts/*.jsonl.gz`).

**If you change a prompt**, this test fails, which is the point: results are then no longer comparable with the
paper's. Bump the protocol's version (`PROTOCOL_VERSION` in the protocol module) so new traces are marked as
different.

## Reproducing the figure

See [reproduce.md](reproduce.md). In short:

```bash
python scripts/make_figure.py data/traces --out figures/main_results.pdf      # from the paper's traces
python scripts/make_figure.py outputs     --out figures/my_results.pdf        # from your own runs
```

Accuracy is case-balanced: the mean over the 12 cases of the mean over trials. Error bars are the standard error of
the mean over trials. The gain label is HUDDLE + Safeguard minus Open Deliberation, in percentage points.
