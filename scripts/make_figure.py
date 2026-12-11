"""Draw the paper's main figure (Open Deliberation vs HUDDLE, four environments, seven models) from traces.

    # the paper's traces (downloaded with scripts/download_data.py)
    python scripts/make_figure.py data/traces --out figures/main_results.pdf

    # your own runs (any folder of trace.json files from python -m huddle.run)
    python scripts/make_figure.py outputs --out figures/my_results.pdf

Each point is a case-balanced accuracy; error bars are the standard error of the mean over trials; the label is
the gain of HUDDLE + Safeguard over Open Deliberation in percentage points (the +- combines the two errors).
Scoring a few thousand traces takes a few minutes; --scores caches the per-run scores in a CSV, so later calls
(for example while changing the look) only draw.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huddle.evaluate import score_runs, summarize  # noqa: E402

# --- content ----------------------------------------------------------------------------------------------------------
ENVS = {"kitchen": "Kitchen", "living_room": "Living room", "bedroom": "Bedroom", "hospital": "Hospital"}
MODELS = ["gpt6-astra", "gemini4-argon", "sonnet-4-6", "gpt5.6-luna", "gemini-3.5-flash-lite", "qwen38-27b", "grok4.3"]
LABELS = {"gpt6-astra": "GPT-6 Astra", "gemini4-argon": "Gemini 4 Argon", "sonnet-4-6": "Sonnet 4.6",
          "gpt5.6-luna": "GPT-5.6 luna", "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite", "qwen38-27b": "Qwen3.8 27b",
          "grok4.3": "Grok 4.3"}
NAMES = {"open": "Open Deliberation", "huddle": "Huddle", "safeguard": "Huddle + Safeguard"}   # as in the paper
# what the robots can do in each environment, shown under the panel title
SUBTITLES = {"kitchen": [("text", "fixed views")], "living_room": [("text", "fixed views")],
             "bedroom": [("insp", "inspect")], "hospital": [("nav", "navigate"), ("text", "+"), ("insp", "inspect")]}

# --- look (the paper's settings) --------------------------------------------------------------------------------------
COLORS = {"open": "#8a8a85", "huddle": "#eb6834", "up": "#1baf7a", "down": "#d64545", "neutral": "#a3a39e"}
SUB_COLORS = {"text": "#6b7280", "nav": "#2B6CB0", "insp": "#8E44AD"}
FIGSIZE = (21.0, 5.4)
X_LIM, X_TICKS = (0.3, 1.36), [0.5, 0.75, 1.0]
SCALE = 1.46
BASE_FONT = {"model": 15, "gain": 15, "panel_title": 18, "legend": 15, "sub": 13}
WEIGHT = {"model": 1.0, "gain": 1.0, "panel_title": 1.0, "legend": 0.9, "sub": 0.9}
TICK_SIZE = 20
FULL_LINE = dict(color="#8a8a85", lw=1.4, ls="--")          # 100%
MARKER, S4_MARKER, S4_OFFSET, LINE_W = 150, 60, 0.30, 3.4
ERR_KW = dict(elinewidth=1.8, capsize=4.5, capthick=1.8, alpha=0.85)


def _icon(kind, s):
    """A navigate (robot + arrow) or inspect (magnifier) icon, s points tall."""
    c = SUB_COLORS[kind]
    if kind == "insp":
        d = DrawingArea(s, s, clip=False)
        d.add_artist(Circle((0.42 * s, 0.60 * s), 0.28 * s, fill=False, ec=c, lw=0.13 * s))
        d.add_artist(Line2D([0.62 * s, 0.92 * s], [0.40 * s, 0.10 * s], color=c, lw=0.18 * s, solid_capstyle="round"))
        return d
    d = DrawingArea(1.75 * s, s, clip=False)
    d.add_artist(FancyBboxPatch((0.04 * s, 0.10 * s), 0.80 * s, 0.56 * s, boxstyle=f"round,pad=0,rounding_size={0.14 * s}",
                                fc=c, ec="none"))
    for ex in (0.28, 0.60):
        d.add_artist(Circle((ex * s, 0.40 * s), 0.08 * s, fc="white", ec="none"))
    d.add_artist(Line2D([0.44 * s, 0.44 * s], [0.66 * s, 0.86 * s], color=c, lw=0.07 * s))
    d.add_artist(Circle((0.44 * s, 0.90 * s), 0.07 * s, fc=c, ec="none"))
    d.add_artist(Polygon([(0.98 * s, 0.30 * s), (1.30 * s, 0.30 * s), (1.30 * s, 0.14 * s), (1.72 * s, 0.38 * s),
                          (1.30 * s, 0.62 * s), (1.30 * s, 0.46 * s), (0.98 * s, 0.46 * s)], closed=True, fc=c, ec="none"))
    return d


def _subtitle(ax, env, size):
    """The panel's capability line, centred just above the axes; returns its height in points."""
    parts = []
    for kind, label in SUBTITLES.get(env, []):
        if kind != "text":
            parts.append(_icon(kind, size * 0.95))
        parts.append(TextArea(label, textprops=dict(fontsize=size, color=SUB_COLORS[kind],
                                                    fontweight="bold" if kind != "text" else "normal")))
    if not parts:
        return 0
    box = HPacker(children=parts, align="center", pad=0, sep=size * 0.30)
    ax.add_artist(AnnotationBbox(box, (0.5, 1.0), xycoords="axes fraction", xybox=(0, 6), boxcoords="offset points",
                                 box_alignment=(0.5, 0.0), frameon=False, pad=0, annotation_clip=False))
    return size * 1.35 + 6


def _z(v):
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else v


def draw(values, envs, models):
    """values[(env, model)] = (open, huddle, safeguard, open_sem, safeguard_sem). Returns (figure, text collisions)."""
    F = {k: v * (1 + (SCALE - 1) * WEIGHT[k]) for k, v in BASE_FONT.items()}
    fig, axes = plt.subplots(1, len(envs), figsize=FIGSIZE, sharey=True, squeeze=False)
    axes = list(axes[0])
    y = np.arange(len(models))[::-1]
    gains = []
    for ax, env in zip(axes, envs):
        ax.axvline(0.5, color=COLORS["open"], ls="--", lw=1.0, zorder=0)              # always answering HOLD
        rows = [(yi, m, values.get((env, m))) for yi, m in zip(y, models)]
        for yi, m, v in rows:
            if v is None:
                continue
            b, s4, s5, eb, eh = v
            eb, eh = _z(eb), _z(eh)
            for x, e, c in ((b, eb, COLORS["open"]), (s5, eh, COLORS["huddle"])):
                if e > 0:
                    ax.errorbar(x, yi, xerr=e, fmt="none", ecolor=c, zorder=2, **ERR_KW)
            g, pm = 100 * (s5 - b), 100 * math.hypot(eb, eh)
            # a drop of at most one case from a perfect Open Deliberation score is drawn grey, not red
            neutral = b >= 1.0 - 1e-9 and -5 < g < 0
            col = COLORS["neutral"] if neutral else COLORS["up" if g >= 0 else "down"]
            ax.plot([b, s5], [yi, yi], color=col, lw=LINE_W, zorder=1, solid_capstyle="round")
            gains.append(ax.annotate(f"{g:+.0f} ± {pm:.0f} pp", (max(b + eb, s5 + eh, s4), yi),
                                     xytext=(MARKER ** 0.5 / 2 + 7, 0), textcoords="offset points", va="center",
                                     ha="left", fontsize=F["gain"], color=col, fontweight="bold", zorder=4,
                                     bbox=dict(facecolor="white", edgecolor="none", pad=1.0)))
        shown = [(yi, v) for yi, m, v in rows if v is not None]
        ys = [yi for yi, _ in shown]
        ax.scatter([v[0] for _, v in shown], ys, s=MARKER, color=COLORS["open"], zorder=3, label=NAMES["open"])
        ax.scatter([v[2] for _, v in shown], ys, s=MARKER, color=COLORS["huddle"], zorder=3, label=NAMES["safeguard"])
        ax.scatter([v[1] for _, v in shown], np.array(ys) - S4_OFFSET, s=S4_MARKER, facecolors="none",
                   edgecolors=COLORS["huddle"], linewidths=1.5, zorder=3, label=NAMES["huddle"])
        ax.set_title(ENVS.get(env, env), fontsize=F["panel_title"], fontweight="bold",
                     pad=_subtitle(ax, env, F["sub"]) + 4)
        ax.axvline(1.0, zorder=0.8, **FULL_LINE)
        ax.set_xlim(*X_LIM); ax.set_xticks(X_TICKS, [f"{t:.0%}" for t in X_TICKS])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_yticks(y); ax.set_yticklabels([LABELS.get(m, m) for m in models])
        ax.tick_params(axis="x", labelsize=TICK_SIZE); ax.tick_params(axis="y", labelsize=F["model"], length=0)
        ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.canvas.draw()
    bottom = min(t.get_window_extent().y0 for ax in axes for t in ax.get_xticklabels()) / fig.bbox.height
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, bottom - 0.01), frameon=False,
               fontsize=F["legend"], columnspacing=1.6, handletextpad=0.4)
    fig.canvas.draw()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent()) for t in texts]
    problems = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:]
                if ba.overlaps(bb)]
    return fig, problems


def load_rows(paths, data, cache):
    """Per-run scores: from the cache CSV when it exists, otherwise scored from the traces (and cached)."""
    if cache and Path(cache).exists():
        with open(cache) as f:
            rows = list(csv.DictReader(f))
        as_score = {"True": 1.0, "False": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
        for r in rows:
            r["trial"] = int(r["trial"])
            for k in ("decision", "huddle", "safeguard"):
                r[k] = as_score.get(r.get(k), None)
        return rows
    rows = score_runs(paths, data)
    if cache and rows:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader(); w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="trace.json files or folders to search")
    ap.add_argument("--data", help="dataset folder (default: $HUDDLE_DATA or ./data)")
    ap.add_argument("--out", type=Path, default=Path("figures/main_results.pdf"))
    ap.add_argument("--scores", type=Path, help="CSV cache of the per-run scores (read if it exists, else written)")
    ap.add_argument("--models", nargs="+", help="models to show, top to bottom (default: the paper's seven, then any other)")
    a = ap.parse_args()

    rows = load_rows(a.paths, a.data, a.scores)
    if not rows:
        raise SystemExit("no traces found")
    summary = summarize(rows)
    values = {(s["env"], s["model"]): (s["open"], s["huddle"], s["safeguard"], s["open_sem"], s["safeguard_sem"])
              for s in summary if not math.isnan(s["open"]) and not math.isnan(s["safeguard"])}
    envs = [e for e in ENVS if any(k[0] == e for k in values)]
    found = {m for _, m in values}
    models = a.models or [m for m in MODELS if m in found] + sorted(found - set(MODELS))

    print(f"{'environment':12s} {'model':24s} {'cases':>5s} {'trials':>7s}  {'Open':>5s} {'HUDDLE':>6s} {'+Safeguard':>10s}")
    for s in summary:
        print(f"{s['env']:12s} {s['model']:24s} {s['cases']:5d} {s['trials_open']:3d}/{s['trials_huddle']:<3d}  "
              f"{s['open']:5.3f} {s['huddle']:6.3f} {s['safeguard']:10.3f}")
    fig, problems = draw(values, envs, models)
    if problems:
        print("text collisions:", problems)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.05)
    print("saved", a.out)


if __name__ == "__main__":
    matplotlib.rcParams["pdf.fonttype"] = 42
    main()
