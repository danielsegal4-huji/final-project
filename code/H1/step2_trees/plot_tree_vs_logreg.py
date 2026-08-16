"""Overlay the logistic-regression, single-tree, and boosted-tree curves.

All three accuracy-vs-N curves come from the same dataset and the same
train/test split, plotted against the shared majority-class baseline with a
95% Wilson band on the boosted curve and a survivorship note.

Inputs: results/H1/metrics_by_n.csv,
results/H1/tree_metrics_by_n.csv, game_length_coverage.csv (optional).
Output: figures/H1/h1_tree_vs_logreg_accuracy_vs_n.png (300 dpi).

Run:  python plot_tree_vs_logreg.py
"""

from __future__ import annotations

import sys
import csv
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

LOGREG_CSV = LOGREG_RES / "metrics_by_n.csv"
TREE_CSV = RES / "tree_metrics_by_n.csv"
COVERAGE_CSV = LOGREG_RES / "game_length_coverage.csv"
OUT_PNG = FIG / "h1_tree_vs_logreg_accuracy_vs_n.png"

# Okabe-Ito colorblind-safe palette.
COL_LOGREG = "#0072B2"    # blue
COL_TREE = "#009E73"      # green
COL_BOOST = "#CC79A7"     # reddish-purple
COL_BASELINE = "#E69F00"  # orange


def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _series(rows: list[dict]) -> tuple[list[int], list[float], list[float], list[float]]:
    n = [int(r["n_moves"]) for r in rows]
    acc = [float(r["test_accuracy"]) for r in rows]
    lo = [float(r["acc_ci_low"]) for r in rows]
    hi = [float(r["acc_ci_high"]) for r in rows]
    return n, acc, lo, hi


def _read_coverage(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out[int(r["depth_plies"])] = float(r["fraction_reaching"])
    return out


def main() -> None:
    for pth in (LOGREG_CSV, TREE_CSV):
        if not pth.exists():
            raise FileNotFoundError(
                f"{pth} not found. Run the corresponding training script first."
            )
    FIG.mkdir(parents=True, exist_ok=True)

    logreg_rows = _read_rows(LOGREG_CSV)
    tree_rows = _read_rows(TREE_CSV)
    single_rows = [r for r in tree_rows if r["model"] == "single_tree"]
    boost_rows = [r for r in tree_rows if r["model"] == "boosted"]

    n_lr, acc_lr, _, _ = _series(logreg_rows)
    n_st, acc_st, _, _ = _series(single_rows)
    n_bt, acc_bt, lo_bt, hi_bt = _series(boost_rows)
    baseline = float(logreg_rows[0]["baseline_accuracy"])
    coverage = _read_coverage(COVERAGE_CSV)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    ax.fill_between(n_bt, lo_bt, hi_bt, color=COL_BOOST, alpha=0.15, linewidth=0,
                    label="Boosted 95% CI")

    ax.plot(n_lr, acc_lr, "-o", color=COL_LOGREG, markersize=4, linewidth=2,
            label="Logistic regression (linear)")
    ax.plot(n_st, acc_st, "-s", color=COL_TREE, markersize=4, linewidth=2,
            label="Single decision tree")
    ax.plot(n_bt, acc_bt, "-^", color=COL_BOOST, markersize=4, linewidth=2,
            label="Gradient-boosted trees")

    ax.axhline(baseline, color=COL_BASELINE, linestyle="--", linewidth=1.6,
               label=f"Majority-class baseline ({baseline:.3f})")

    all_acc = acc_lr + acc_st + acc_bt
    y_top = max(max(hi_bt), max(all_acc)) + 0.01
    y_bot = min(baseline - 0.005, min(all_acc) - 0.005)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlim(0, max(n_lr + n_st + n_bt) + 1)

    ax.set_xlabel("Number of opening half-moves the model sees  (N plies)")
    ax.set_ylabel("Test accuracy  (predicting the winner)")
    ax.set_title(
        "Trees that can read move combinations do not change the story:\n"
        "the opening barely predicts the winner, with no early jump and no plateau",
        fontsize=11, loc="left",
    )

    for n_series, acc_series, col in (
        (n_lr, acc_lr, COL_LOGREG),
        (n_st, acc_st, COL_TREE),
        (n_bt, acc_bt, COL_BOOST),
    ):
        ax.annotate(f"{acc_series[-1]:.3f}",
                    xy=(n_series[-1], acc_series[-1]), xytext=(6, 0),
                    textcoords="offset points", fontsize=8, color=col, va="center")

    if coverage:
        deepest = max(n_lr + n_st + n_bt)
        near = max((d for d in coverage if d <= deepest), default=None)
        if near is not None:
            ax.text(
                0.97, 0.06,
                f"Note: only ~{coverage[near]:.0%} of games last to ply {near};\n"
                f"deep-N points condition on the longer (closer) games.",
                transform=ax.transAxes, fontsize=8, color="#555555",
                ha="right", va="bottom", style="italic",
            )

    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PNG}")
    print(f"  baseline={baseline:.4f}")
    print(f"  logreg best  ={max(acc_lr):.4f}")
    print(f"  tree   best  ={max(acc_st):.4f}")
    print(f"  boost  best  ={max(acc_bt):.4f}")


if __name__ == "__main__":
    main()
