"""Fetch the 3D assets the scene generators need, and check them against assets.json.

Two sources, both listed file by file (with SHA-256) in assets.json:
  libero_ext  the Libero_ext asset library (LIBERO, RoboCasa and scanned-object meshes), cloned from GitHub at the
              pinned commit; only the folders the generators use are checked out.
  extras      assets that are not in that commit (Google Scanned Objects toys, a RoboCasa texture set, the Poly Haven
              sofa, the rug and baguette from Objaverse, our procedural battery). Downloaded from the Hugging Face
              dataset's assets/ folder; credits are in ATTRIBUTION.md there and in assets.json.

Robots (Unitree G1 and Go2, Franka, Ridgeback, Create 3) and the hospital props are not fetched: Isaac Sim streams
them from NVIDIA's public asset server at render time.

    python generation/fetch_assets.py                 # fill generation/assets/
    python generation/fetch_assets.py --out DIR       # or another folder; then export HUDDLE_ASSETS=DIR
    python generation/fetch_assets.py --check         # only verify what is there

Needs git, and huggingface_hub for the extras (both come with the repo's install).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_DATASET = "mrteymoorian/huddle-multirobot"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(root, files):
    """Paths that are missing or whose hash differs from the manifest."""
    return [f["path"] for f in files if not (root / f["path"]).is_file() or sha256(root / f["path"]) != f["sha256"]]


def fetch_libero(root, manifest, files):
    """Sparse-clone Libero_ext at the pinned commit into root/libero_ext."""
    repo = manifest["libero_ext"]
    dest = root / "libero_ext"
    folders = sorted({"/".join(f["path"].split("/")[1:-1]) for f in files})
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", repo["url"], str(dest)], check=True)
    git = ["git", "-C", str(dest)]
    subprocess.run(git + ["sparse-checkout", "set", "--no-cone", *[f"/{d}/" for d in folders]], check=True)
    subprocess.run(git + ["checkout", "--quiet", repo["commit"]], check=True)


def fetch_extras(root, files, repo):
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=tmp, allow_patterns=["assets/*", "assets/**"])
        for f in files:
            src = Path(tmp) / "assets" / f["path"]
            if not src.is_file():
                sys.exit(f"{src.relative_to(tmp)} is missing from {repo}")
            (root / f["path"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / f["path"])
        attribution = Path(tmp) / "assets" / "ATTRIBUTION.md"
        if attribution.is_file():
            shutil.copyfile(attribution, root / "ATTRIBUTION.md")


def main():
    ap = argparse.ArgumentParser(description="Fetch and verify the scene generators' 3D assets.")
    ap.add_argument("--out", type=Path, default=HERE / "assets", help="asset folder (default generation/assets)")
    ap.add_argument("--check", action="store_true", help="only verify the files already there")
    ap.add_argument("--only", choices=["libero_ext", "extras"], help="fetch one source only")
    ap.add_argument("--repo", default=HF_DATASET, help="Hugging Face dataset with the extras")
    args = ap.parse_args()
    manifest = json.loads((HERE / "assets.json").read_text())
    root = args.out.resolve()
    by_source = {s: [f for f in manifest["files"] if f["source"] == s] for s in ("libero_ext", "extras")}
    if not args.check:
        for source, files in by_source.items():
            if args.only and source != args.only:
                continue
            todo = check(root, files)
            if not todo:
                print(f"{source}: {len(files)} files already present")
                continue
            print(f"{source}: fetching {len(todo)} of {len(files)} files")
            if source == "libero_ext":
                fetch_libero(root, manifest, files)
            else:
                fetch_extras(root, [f for f in files if f["path"] in set(todo)], args.repo)
    bad = check(root, manifest["files"])
    if bad:
        print(f"{len(bad)} of {len(manifest['files'])} files missing or different, e.g.:")
        print("\n".join("  " + p for p in bad[:10]))
        sys.exit(1)
    print(f"all {len(manifest['files'])} asset files present and verified in {root}")
    if root != (HERE / "assets").resolve():
        print(f"export HUDDLE_ASSETS={root}")


if __name__ == "__main__":
    main()
