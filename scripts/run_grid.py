"""Rerun the paper's experiment grid, or a slice of it: environments x models x cases x methods x trials.

    python scripts/run_grid.py --dry-run                                   # print every command (2,424 runs)
    python scripts/run_grid.py --envs kitchen --models gpt5.6-luna         # 12 cases x 2 methods x 5 trials
    python scripts/run_grid.py --dry-run --models gpt5.6-luna | xargs -P 4 -I{} sh -c "{}"   # 4 at a time

Trials as in the paper: 2 for GPT-6 Astra and Gemini 4 Argon and for every hospital model, 5 otherwise. Runs are
written under --out (default outputs/); score them with python -m huddle.evaluate outputs, or draw the figure with
python scripts/make_figure.py outputs. Existing runs are not skipped: pass --trials to choose how many to add.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huddle.run import ENVS, list_cases  # noqa: E402

MODELS = ["gpt6-astra", "gemini4-argon", "sonnet-4-6", "gpt5.6-luna", "gemini-3.5-flash-lite", "qwen38-27b", "grok4.3"]
STRONG = {"gpt6-astra", "gemini4-argon"}


def paper_trials(env: str, model: str) -> int:
    return 2 if model in STRONG or env == "hospital" else 5


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--methods", nargs="+", default=["open", "huddle"], choices=["open", "huddle"])
    ap.add_argument("--cases", nargs="+", help="case ids (default: all 12 of each environment)")
    ap.add_argument("--trials", type=int, help="trials per case (default: the paper's)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dry-run", action="store_true", help="print the commands instead of running them")
    a = ap.parse_args()

    cmds = []
    for env in a.envs:
        for model in a.models:
            for case in a.cases or list_cases(env):
                for method in a.methods:
                    for _ in range(a.trials or paper_trials(env, model)):
                        cmds.append([sys.executable, "-m", "huddle.run", "--env", env, "--method", method,
                                     "--case", case, "--model", model, "--out", a.out])
    if a.dry_run:
        print("\n".join(shlex.join(c) for c in cmds))
        return
    for i, c in enumerate(cmds, 1):
        print(f"[{i}/{len(cmds)}] {shlex.join(c[2:])}", flush=True)
        subprocess.run(c, check=False)


if __name__ == "__main__":
    main()
