"""Step 4 of the H1 pipeline: plot test accuracy vs. opening depth N for the
logistic regression.

Line chart with a 95% Wilson confidence band, the majority-class baseline as a
reference line, a y-axis starting just below the baseline, and a survivorship
note giving the fraction of games that reach the deepest N shown.

Inputs: results/H1/metrics_by_n.csv, results/H1/game_length_coverage.csv
(optional).
Output: figures/H1/h1_accuracy_vs_n.png (300 dpi).

Run:  python plot_accuracy_vs_n.py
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

METRICS_CSV = RES / "metrics_by_n.csv"
COVERAGE_CSV = RES / "game_length_coverage.csv"
OUT_PNG = FIG / "h1_accuracy_vs_n.png"

# Okabe-Ito colorblind-safe palette.
COL_MODEL = "#0072B2"
COL_BAND = "#0072B2"
COL_BASELINE = "#E69F00"


def _read_metrics(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_coverage(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out[int(r["depth_plies"])] = float(r["fraction_reaching"])
    return out


def main() -> None:
    if not METRICS_CSV.exists():
        raise FileNotFoundError(
            f"{METRICS_CSV} not found. Run train_and_evaluate_by_n.py first."
        )
    FIG.mkdir(parents=True, exist_ok=True)

    rows = _read_metrics(METRICS_CSV)
    n = [int(r["n_moves"]) for r in rows]
    acc = [float(r["test_accuracy"]) for r in rows]
    lo = [float(r["acc_ci_low"]) for r in rows]
    hi = [float(r["acc_ci_high"]) for r in rows]
    baseline = float(rows[0]["baseline_accuracy"])
    coverage = _read_coverage(COVERAGE_CSV)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.fill_between(n, lo, hi, color=COL_BAND, alpha=0.18, linewidth=0,
                    label="95% confidence interval")
    ax.plot(n, acc, "-o", color=COL_MODEL, markersize=4, linewidth=2,
            label="Model accuracy (first N moves)")

    ax.axhline(baseline, color=COL_BASELINE, linestyle="--", linewidth=1.6,
               label=f"Majority-class baseline ({baseline:.3f})")

    y_top = max(hi) + 0.01
    ax.set_ylim(min(baseline - 0.005, min(lo) - 0.005), y_top)
    ax.set_xlim(0, max(n) + 1)

    ax.set_xlabel("Number of opening half-moves the model sees  (N plies)")
    ax.set_ylabel("Test accuracy  (predicting the winner)")
    ax.set_title(
        "Among evenly-rated players the opening barely predicts the winner:\n"
        "accuracy keeps rising with more moves, with no early jump and no plateau",
        fontsize=11, loc="left",
    )

    ax.annotate(
        f"N={n[-1]}: {acc[-1]:.3f}",
        xy=(n[-1], acc[-1]), xytext=(-8, 8), textcoords="offset points",
        fontsize=9, color=COL_MODEL, ha="right",
    )

    # Survivorship note: fraction of games reaching the deepest N shown.
    if coverage:
        deepest = max(n)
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
    print(f"  baseline={baseline:.4f}  best={max(acc):.4f} at N={n[acc.index(max(acc))]}")


if __name__ == "__main__":
    main()
