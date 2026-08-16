"""Plot how far each model beats the always-guess-White baseline.

The accuracy-vs-N figures put the baseline near the floor of a wide y-axis,
which leaves the gap between model and baseline hard to read. Here the baseline
is subtracted out, so it becomes a flat zero line and the quantity plotted is
the gain each model earns by reading the opening. The confidence band is the
logistic-regression interval shifted by the same amount, so a band touching
zero marks an N where the model is indistinguishable from the baseline. Only
the opening is plotted, for the reason given at OPENING_PLIES below.

Inputs: results/H1/metrics_by_n.csv,
results/H1/tree_metrics_by_n.csv.
Output: figures/H1/h1_lift_over_baseline.png (300 dpi).

Run:  python plot_lift_over_baseline.py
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
OUT_PNG = FIG / "h1_lift_over_baseline.png"

# Okabe-Ito colorblind-safe palette, matched to plot_tree_vs_logreg.py.
COL_LOGREG = "#0072B2"    # blue
COL_TREE = "#009E73"      # green
COL_BOOST = "#CC79A7"     # reddish-purple
COL_ZERO = "#E69F00"      # orange

# The hypothesis is about the opening, so the figure stops here. Past this the
# models are reading most of a game, and on a 0-60 axis the late-N climb
# compresses the opening into the floor - the very problem this figure avoids.
# The full sweep to ply 60 is already shown by the accuracy-vs-N figures.
OPENING_PLIES = 20


def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opening_only(rows: list[dict]) -> list[dict]:
    return [r for r in rows if int(r["n_moves"]) <= OPENING_PLIES]


def _lift(rows: list[dict]) -> tuple[list[int], list[float]]:
    n = [int(r["n_moves"]) for r in rows]
    lift = [float(r["test_accuracy"]) - float(r["baseline_accuracy"]) for r in rows]
    return n, lift


def _lift_band(rows: list[dict]) -> tuple[list[int], list[float], list[float]]:
    n = [int(r["n_moves"]) for r in rows]
    lo = [float(r["acc_ci_low"]) - float(r["baseline_accuracy"]) for r in rows]
    hi = [float(r["acc_ci_high"]) - float(r["baseline_accuracy"]) for r in rows]
    return n, lo, hi


def main() -> None:
    for path in (LOGREG_CSV, TREE_CSV):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run the training scripts for both approaches first."
            )
    FIG.mkdir(parents=True, exist_ok=True)

    logreg_rows = _opening_only(_read_rows(LOGREG_CSV))
    tree_rows = _read_rows(TREE_CSV)
    single_rows = _opening_only([r for r in tree_rows if r["model"] == "single_tree"])
    boost_rows = _opening_only([r for r in tree_rows if r["model"] == "boosted"])

    n_lr, lift_lr = _lift(logreg_rows)
    n_st, lift_st = _lift(single_rows)
    n_bo, lift_bo = _lift(boost_rows)
    n_band, band_lo, band_hi = _lift_band(logreg_rows)
    baseline = float(logreg_rows[0]["baseline_accuracy"])

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.fill_between(n_band, band_lo, band_hi, color=COL_LOGREG, alpha=0.18,
                    linewidth=0, label="95% confidence interval (logistic regression)")
    ax.axhline(0.0, color=COL_ZERO, linestyle="--", linewidth=1.6,
               label=f"Always guess White ({baseline:.3f}), the baseline")

    ax.plot(n_lr, lift_lr, "-o", color=COL_LOGREG, markersize=4, linewidth=2,
            label="Logistic regression on moves")
    ax.plot(n_st, lift_st, "-s", color=COL_TREE, markersize=4, linewidth=2,
            label="Single decision tree")
    ax.plot(n_bo, lift_bo, "-^", color=COL_BOOST, markersize=4, linewidth=2,
            label="Gradient-boosted trees")

    ax.set_xlabel("Number of opening half-moves the model sees  (N plies)")
    ax.set_ylabel("Accuracy above the baseline")
    ax.set_title(
        "How much reading the opening is worth over ignoring it entirely:\n"
        "ten plies in, the best model gains under one point on always guessing White",
        fontsize=11, loc="left",
    )

    # One label per curve at its right end, offset so the three do not collide.
    for n_vals, lift_vals, color, dy in ((n_lr, lift_lr, COL_LOGREG, 7),
                                         (n_bo, lift_bo, COL_BOOST, 6),
                                         (n_st, lift_st, COL_TREE, -12)):
        ax.annotate(f"+{lift_vals[-1]:.4f} at N={n_vals[-1]}",
                    xy=(n_vals[-1], lift_vals[-1]),
                    xytext=(-4, dy), textcoords="offset points",
                    fontsize=8, color=color, ha="right")

    # One percentage point of accuracy, for scale against the plotted gains.
    ax.axhline(0.01, color="#555555", linestyle=":", linewidth=1.0)
    ax.text(0.4, 0.0104, "one percentage point", fontsize=8, color="#555555",
            style="italic", va="bottom")

    ax.set_xlim(0, OPENING_PLIES + 0.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PNG}")
    for name, n_vals, lift_vals in (("logreg", n_lr, lift_lr),
                                    ("single_tree", n_st, lift_st),
                                    ("boosted", n_bo, lift_bo)):
        if 10 in n_vals:
            print(f"  {name}: lift at N=10 = {lift_vals[n_vals.index(10)]:+.4f}")


if __name__ == "__main__":
    main()
