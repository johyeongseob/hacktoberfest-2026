"""Draw the 180-episode test of several models as three line panels.

Each model is one results folder of the test (results/<model>/ with
single.jsonl, heldout.jsonl and trained.jsonl, 60 episodes each). The panels:

1. Single pick: success on the table's own item (the one LIBERO-Object trains,
   10 episodes) and on the other items of the same table (50 episodes).
2. Two items, unseen orders (heldout.jsonl): the first item in the basket, and
   both items in order.
3. Two items, trained orders (trained.jsonl), the reference for panel 2.

Each model is one line; the labels on the points are success rates in %.

Runs on the laptop CPU (needs matplotlib), from dev-challenge/week-4:
    python tools/plot_three_conditions.py results/before-fine-tuning results/fine-tuned results/gt-box-009000 \
        --labels "Before fine-tuning" "Fine-tuned, no box (9k)" "Fine-tuned, ground-truth box (9k)" \
        --out assets/three_conditions_success.png
Add --lang ko for Korean titles (needs the Malgun Gothic font, as on Windows).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# LIBERO-Object task i trains item ITEMS[i] in scene i.
ITEMS = [
    "alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
    "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice",
]
# Categorical slots in fixed order (gray for the model before fine-tuning), and the page inks.
COLORS = ["#9a9a9a", "#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e7e7e7"
TEXT = {
    "en": {
        "panels": ["Single pick (60 episodes)", "Two items, unseen orders (60 episodes)",
                   "Two items, trained orders (reference, 60 episodes)"],
        "single": ["Table's\nown item", "Other\nitems"],
        "pair": ["First item\nonly", "Both\nitems"],
        "y": "Success rate (%)",
    },
    "ko": {
        "panels": ["한 개 집기 (60회)", "두 개 집기, 처음 보는 순서 (60회)", "두 개 집기, 학습한 순서 (대조군, 60회)"],
        "single": ["장면의\n자기 물건", "다른\n물건"],
        "pair": ["첫 번째\n물건만", "두 개\n모두"],
        "y": "성공률 (%)",
    },
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def rates(run: Path) -> list[list[tuple[int, int]]]:
    """(successes, episodes) per point, panel by panel."""
    single = read(run / "single.jsonl")
    own = [r["success"] for r in single if r["items"][0] == ITEMS[r["task_id"]]]
    other = [r["success"] for r in single if r["items"][0] != ITEMS[r["task_id"]]]
    panels = [[(sum(own), len(own)), (sum(other), len(other))]]
    for name in ("heldout", "trained"):
        pairs = read(run / f"{name}.jsonl")
        first = [r["first_in_step"].get(r["items"][0]) is not None for r in pairs]
        both = [r["success"] for r in pairs]
        panels.append([(sum(first), len(first)), (sum(both), len(both))])
    return panels


def label_points(ax, fig, points: list[tuple[float, float, str]], side: str) -> None:
    """Value labels beside the points, on the outer side of the lines, spread apart when close."""
    gap = 5.5  # percentage points between label centers
    points = sorted(points, key=lambda p: p[0])
    ys = [p[0] for p in points]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    renderer = fig.canvas.get_renderer()
    for (y, x, color), y_text in zip(points, ys):
        value = f"{round(y)}%"
        sign = -1 if side == "left" else 1
        text = ax.annotate(value, (x, y_text), xytext=(sign * 18, 0), textcoords="offset points",
                           ha="right" if side == "left" else "left", va="center", fontsize=12, color=INK,
                           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), annotation_clip=False)
        width = text.get_window_extent(renderer).width * 72 / fig.dpi
        dot_x = -18 - width - 7 if side == "left" else 11
        shift = matplotlib.transforms.ScaledTranslation(dot_x / 72, 0, fig.dpi_scale_trans)
        ax.plot([x], [y_text], marker="o", ms=5, color=color, transform=ax.transData + shift, clip_on=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="results folders, one per model")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--lang", choices=sorted(TEXT), default="en")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = args.labels or [run.name for run in args.runs]
    if len(labels) != len(args.runs) or len(args.runs) > len(COLORS):
        raise SystemExit(f"Give one label per results folder, at most {len(COLORS)} folders")
    text = TEXT[args.lang]
    if args.lang == "ko":
        plt.rcParams["font.family"] = "Malgun Gothic"

    data = [rates(run) for run in args.runs]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    fig.canvas.draw()
    for p, ax in enumerate(axes):
        for m, (label, panels) in enumerate(zip(labels, data)):
            ys = [100 * ok / n for ok, n in panels[p]]
            ax.plot([0, 1], ys, color=COLORS[m], lw=2.5, marker="o", ms=9, label=label, zorder=3, clip_on=False)
        for x, side in ((0, "left"), (1, "right")):
            label_points(ax, fig, [(100 * data[m][p][x][0] / data[m][p][x][1], x, COLORS[m])
                                   for m in range(len(data))], side)
        ax.set_xlim(-0.75, 1.75)
        ax.set_ylim(0, 105)
        ax.set_xticks([0, 1], text["single"] if p == 0 else text["pair"], fontsize=13, color=INK)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(axis="y", length=0, labelsize=11, colors=MUTED)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.grid(axis="y", color=GRID, zorder=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.set_title(text["panels"][p], fontsize=13, color=INK, loc="left", pad=12)
    axes[0].set_ylabel(text["y"], fontsize=13, color=MUTED)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=len(labels), frameon=False,
               fontsize=13, bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white")
    for label, panels in zip(labels, data):
        print(label + ": " + "; ".join(", ".join(f"{ok}/{n}" for ok, n in panel) for panel in panels))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
