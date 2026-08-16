"""Plot what each model actually predicts after ten plies.

Accuracy alone hides how the models reach their score. Each panel is one
model's confusion matrix at N=10: rows are the true winner, columns are the
predicted winner, and each cell is shaded by the share of its own row, so a
row that is dark on the left means games of that class were nearly all called
White. The share of all test games predicted Black is printed under each panel,
because that single number is what separates a model reading the position from
one that has settled on the majority class.

Inputs: results/H1/confusion_at_selected_n.json,
results/H1/tree_confusion_at_selected_n.json.
Output: figures/H1/h1_confusion_at_n10.png (300 dpi).

Run:  python plot_confusion_at_n10.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
RES = paths.RESULTS
FIG = paths.FIGURES
LOGREG_RES = paths.RESULTS

LOGREG_JSON = LOGREG_RES / "confusion_at_selected_n.json"
TREE_JSON = RES / "tree_confusion_at_selected_n.json"
OUT_PNG = FIG / "h1_confusion_at_n10.png"

CELL_CMAP = "Blues"
TITLES = {
    "logreg": "Logistic regression on moves",
    "single_tree": "Single decision tree",
    "boosted": "Gradient-boosted trees",
}


def _load_matrices() -> tuple[dict[str, list[list[int]]], int]:
    with open(LOGREG_JSON, encoding="utf-8") as fh:
        logreg = json.load(fh)
    with open(TREE_JSON, encoding="utf-8") as fh:
        trees = json.load(fh)
    if int(logreg["n_moves"]) != int(trees["n_moves"]):
        raise SystemExit(
            "the two confusion files are at different N: %s vs %s"
            % (logreg["n_moves"], trees["n_moves"])
        )
    mats = {"logreg": logreg["matrix"]}
    mats.update(trees["matrices"])
    return mats, int(logreg["n_moves"])


def _draw(ax, matrix: list[list[int]], title: str) -> None:
    totals = [sum(row) for row in matrix]
    shares = [[cell / total if total else 0.0 for cell in row]
              for row, total in zip(matrix, totals)]

    ax.imshow(shares, cmap=CELL_CMAP, vmin=0.0, vmax=1.0)

    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            share = shares[i][j]
            ax.text(j, i, f"{count:,}\n{share:.0%} of row",
                    ha="center", va="center", fontsize=8,
                    color="white" if share > 0.55 else "#222222")

    predicted_black = sum(row[1] for row in matrix)
    n_test = sum(totals)
    ax.text(
        0.5, -0.22,
        f"said Black in {predicted_black:,} of {n_test:,} games"
        f"  ({predicted_black / n_test:.1%})",
        transform=ax.transAxes, fontsize=8, color="#333333", ha="center", va="top",
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["said\nWhite", "said\nBlack"], fontsize=8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["really\nWhite", "really\nBlack"], fontsize=8)
    ax.set_title(title, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def main() -> None:
    for path in (LOGREG_JSON, TREE_JSON):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the training scripts first.")
    FIG.mkdir(parents=True, exist_ok=True)

    mats, n_moves = _load_matrices()
    order = [k for k in ("logreg", "single_tree", "boosted") if k in mats]

    fig, axes = plt.subplots(1, len(order), figsize=(9.5, 4.0))
    for ax, key in zip(axes, order):
        _draw(ax, mats[key], TITLES.get(key, key))

    fig.suptitle(
        f"What the models actually predict after {n_moves} plies:\n"
        "all three lean on \"White wins\", and the tree almost never says Black",
        fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.88))
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PNG}")
    for key in order:
        matrix = mats[key]
        predicted_black = sum(row[1] for row in matrix)
        total = sum(sum(row) for row in matrix)
        print(f"  {key}: predicted Black {predicted_black:,} / {total:,}")


if __name__ == "__main__":
    main()
