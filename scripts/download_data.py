"""Download the HUDDLE dataset from Hugging Face into data/ (about 760 MB in all).

    python scripts/download_data.py                        # everything
    python scripts/download_data.py --parts environments   # only what is needed to run models (~640 MB)
    python scripts/download_data.py --parts traces         # the paper's runs (86 MB; redrawing also needs environments)

The dataset has ~4,000 files; anonymous downloads may hit Hugging Face's rate limit, which pauses the download for a few
minutes and then resumes on its own. Logging in first (hf auth login, a free account) avoids it.
"""
import argparse
from pathlib import Path

HF_DATASET = "mrteymoorian/huddle-multirobot"
PARTS = {"environments": ["kitchen/**", "living_room/**", "bedroom/**", "hospital/**"],
         "traces": ["traces/**"], "prompts": ["prompts/**"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parts", nargs="+", choices=list(PARTS), default=list(PARTS))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--repo", default=HF_DATASET, help="Hugging Face dataset id")
    a = ap.parse_args()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("needs huggingface_hub: pip install huggingface_hub (or: uv sync)")
    patterns = ["README.md"] + [p for part in a.parts for p in PARTS[part]]
    snapshot_download(repo_id=a.repo, repo_type="dataset", local_dir=a.out, allow_patterns=patterns)
    print(f"downloaded {', '.join(a.parts)} to {a.out}")


if __name__ == "__main__":
    main()
