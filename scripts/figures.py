"""Draw the picture of the README from the result files. Run: uv run python scripts/figures.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"card": ("Scorecard", "#257de0"), "boosting": ("Boosted trees", "#f47230")}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT})


def clean(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def quarters(rows, path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    x = range(len(rows))
    views = [
        ("Order: AUC within the quarter", lambda q, m: q[m]["auc"]),
        ("Level: bad loans expected for every one seen (1 is right)", lambda q, m: q[m]["expected to seen"]),
        ("Warning: shift of the score against the training loans (PSI)", lambda q, m: q["psi of the score"][m]),
    ]
    for ax, (title, value) in zip(axes, views, strict=True):
        for m, (label, colour) in SERIES.items():
            y = [value(q, m) for q in rows]
            ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor="white", label=label)
        clean(ax, title)
    axes[1].axhline(1, color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
    axes[1].set_ylim(0, None)
    axes[2].axhline(0.1, color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
    axes[2].annotate("usual first warning, 0.1", (0, 0.1), (0, 4), textcoords="offset points", color=SOFT, fontsize=9)
    axes[2].set_ylim(0, None)
    axes[0].legend(frameon=False, loc="upper right", ncols=2)
    axes[2].set_xticks(list(x), [q["quarter"].replace("Q", " Q") for q in rows], rotation=45, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    quarters(json.loads((ROOT / "results" / "test.json").read_text())["quarters"], ROOT / "docs" / "quarters.png")
