"""Compare a re-generated bedroom or hospital export with the released one (data/bedroom, data/hospital).

Every JSON file (export.json, agent_inputs/, controller/, evaluator/) is walked next to its released twin. All values
must be equal except image references: images are named by a hash of their bytes, and path-traced re-renders are not
bit-identical, so their names differ. Image references found at the same place in both trees are paired instead,
and each pair is compared by pixels (mean absolute difference, PSNR).

Usage: python generation/compare_export.py data/hospital generation/hospital/exports-mri
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

IGNORE = {"config_sha256", "cases_sha256", "generated_at", "created_at", "timestamp", "source_hashes"}


def walk(a, b, path, pairs, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: only in {'new' if k not in a else 'released'}")
            else:
                walk(a[k], b[k], f"{path}.{k}", pairs, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: {len(a)} vs {len(b)} items")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", pairs, diffs)
    elif isinstance(a, str) and isinstance(b, str) and a.endswith(".png") and b.endswith(".png"):
        pairs.add((a, b))
    elif a != b:
        diffs.append(f"{path}: {str(a)[:60]!r} vs {str(b)[:60]!r}")


def resolve(root, ref):
    p = Path(ref)
    if p.is_absolute():
        return p
    for cand in (root / ref, root / "images" / p.name):
        if cand.is_file():
            return cand
    return root / ref


def stats(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    if x.shape != y.shape:
        return None
    d = np.abs(x - y)
    mse = (d ** 2).mean()
    return d.mean(), math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("released", type=Path)
    ap.add_argument("new", type=Path)
    args = ap.parse_args()
    files = sorted(p.relative_to(args.released) for p in args.released.rglob("*.json"))
    pairs, diffs, missing = set(), [], []
    for rel in files:
        new = args.new / rel
        if not new.is_file():
            missing.append(str(rel))
            continue
        d = []
        walk(json.loads((args.released / rel).read_text()), json.loads(new.read_text()), str(rel), pairs, d)
        diffs += d
    print(f"{len(files)} JSON files: {len(missing)} missing, {len(diffs)} differing values")
    for line in (missing + diffs)[:15]:
        print("  ", line)
    rows = [(a, b, stats(resolve(args.released, a), resolve(args.new, b))) for a, b in sorted(pairs)]
    ok = [r for r in rows if r[2]]
    if ok:
        mad = np.array([r[2][0] for r in ok])
        psnr = np.array([min(r[2][1], 99) for r in ok])
        print(f"{len(pairs)} image pairs: mean |d| {mad.mean():.2f} (max {mad.max():.2f}), "
              f"PSNR median {np.median(psnr):.1f} dB (min {psnr.min():.1f})")
        for a, b, (m, p) in sorted(ok, key=lambda r: -r[2][0])[:5]:
            print(f"   worst: {Path(a).name} vs {Path(b).name}: mean |d| {m:.2f}, PSNR {p:.1f}")
    bad = [r for r in rows if not r[2]]
    if bad:
        print(f"{len(bad)} pairs with different image sizes")


if __name__ == "__main__":
    main()
