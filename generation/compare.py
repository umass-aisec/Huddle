"""Compare re-rendered kitchen or living-room scenes with the released ones.

For every PNG present in both folders: mean absolute pixel difference (0-255), share of pixels off by more than 16,
and PSNR. For the manifests: every numeric field per frame (bounding boxes, pixel counts, camera poses, intrinsics),
reporting the largest difference. Writes side-by-side sheets (released | new | 4x difference) for review by eye.

Rendering is path-traced, so re-renders are not bit-identical: our own re-renders differed by under 1/255 on
average (PSNR 41 to 51 dB) with identical manifests. A missing robot or a wrong colour shows up as a much larger difference.

Usage: python generation/compare.py data/kitchen/normal_1 my_render/kitchen/normal_1 [--sheet sheet.png]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

SKIP = {"timestamp", "image_path"}


def numeric_diffs(a, b, path=""):
    """(path, |a-b|) for numbers, (path, None) for other mismatches."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                out.append((f"{path}.{k}", None))
            else:
                out += numeric_diffs(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, None)]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in numeric_diffs(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [(path, abs(a - b))] if a != b else []
    return [] if a == b else [(path, None)]


def image_stats(a, b):
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    if x.shape != y.shape:
        return None
    d = np.abs(x - y)
    mse = (d ** 2).mean()
    return {"mad": d.mean(), "off16": (d.max(axis=2) > 16).mean(), "psnr": math.inf if mse == 0 else
            10 * math.log10(255 ** 2 / mse), "identical": mse == 0}


def compare(rel, new):
    rows = []
    for a in sorted(rel.rglob("*.png")):
        b = new / a.relative_to(rel)
        rows.append((a.relative_to(rel).as_posix(), image_stats(a, b) if b.is_file() else "missing"))
    report = {"images": rows, "manifest": []}
    for m in sorted(rel.rglob("manifest.jsonl")):
        n = new / m.relative_to(rel)
        if not n.is_file():
            report["manifest"].append((m.relative_to(rel).as_posix(), "missing"))
            continue
        fa = [json.loads(line) for line in m.open()]
        fb = [json.loads(line) for line in n.open()]
        diffs = [d for x, y in zip(fa, fb) for d in numeric_diffs(x, y)] + ([("frames", None)] if len(fa) != len(fb) else [])
        report["manifest"].append((m.relative_to(rel).as_posix(), diffs))
    return report


def sheet(rel, new, names, out):
    tiles = []
    for name in names:
        a, b = Image.open(rel / name).convert("RGB"), Image.open(new / name).convert("RGB")
        d = np.clip(np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)) * 4, 0, 255).astype(np.uint8)
        row = Image.new("RGB", (a.width * 3, a.height))
        for i, im in enumerate((a, b, Image.fromarray(d))):
            row.paste(im, (i * a.width, 0))
        tiles.append(row.resize((row.width // 2, row.height // 2)))
    canvas = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        canvas.paste(t, (0, y))
        y += t.height
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("released", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--sheet", type=Path)
    args = ap.parse_args()
    report = compare(args.released, args.new)
    for name, s in report["images"]:
        if isinstance(s, dict):
            print(f"  {name:45s} {'IDENTICAL' if s['identical'] else ''} mean|d|={s['mad']:.2f}  "
                  f">16: {100 * s['off16']:.2f}%  PSNR={s['psnr']:.1f} dB")
        else:
            print(f"  {name:45s} {s}")
    for name, diffs in report["manifest"]:
        if diffs == "missing":
            print(f"  {name}: missing")
            continue
        other = [p for p, d in diffs if d is None]
        num = [(d, p) for p, d in diffs if d is not None]
        worst = sorted(num, reverse=True)[:4]
        print(f"  {name}: {len(num)} numeric fields differ, {len(other)} other; largest: "
              + ", ".join(f"{p}={d:.4g}" for d, p in worst) + (f"; other: {other[:4]}" if other else ""))
    if args.sheet:
        names = [n for n, s in report["images"] if isinstance(s, dict)]
        sheet(args.released, args.new, names, args.sheet)
        print(f"sheet: {args.sheet}")


if __name__ == "__main__":
    main()
