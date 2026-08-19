"""Step 5 of the H2 pipeline: plot the band-level spread metric S_b against
rating, for all three opening granularities.

Line chart with three series (ECO-3 code, ECO family, 6-ply move prefix) and
a dashed reference line at 5% - the fraction of openings that would be flagged
"significant" purely by Type I error under the null of no real per-opening
effect (09-stats26 p137/457). If the hypothesis holds, all three series should
sit above that line at low ratings and fall toward it at high ratings.

Inputs: results/H2/significance_by_band.csv, fam_significance_by_band.csv,
results/H2/prefix_significance_by_band.csv.
Output: figures/H2/h2_spread_vs_rating.png (300 dpi).

Run:  python plot_spread_vs_rating.py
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

OUT_PNG = FIG / "h2_spread_vs_rating.png"

CHANCE_BASELINE = 0.05  # Type I error rate under the null (p<.05 convention)

SERIES = [
    ("", "ECO-3 code (primary)", "#0072B2"),
    ("fam_", "ECO family", "#E69F00"),
    ("prefix_", "6-ply move prefix", "#009E73"),
]


def _read_band_table(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    any_series = False
    for prefix, label, color in SERIES:
        path = RES / f"{prefix}significance_by_band.csv"
        if not path.exists():
            print(f"  skipping {label}: {path} not found")
            continue
        rows = _read_band_table(path)
        mids = [float(r["band_mid"]) for r in rows if r["S_b"]]
        s_b = [float(r["S_b"]) for r in rows if r["S_b"]]
        k_b = [int(r["K_b"]) for r in rows if r["S_b"]]
        if not mids:
            continue
        any_series = True
        ax.plot(mids, s_b, "-o", color=color, markersize=4, linewidth=2, label=label)
        for x, y, k in zip(mids, s_b, k_b):
            ax.annotate(f"K={k}", xy=(x, y), xytext=(0, 6), textcoords="offset points",
                        fontsize=7, color=color, ha="center")

    if not any_series:
        raise FileNotFoundError(
            f"No significance_by_band.csv files found under {RES}. "
            f"Run compute_band_significance.py first."
        )

    ax.axhline(CHANCE_BASELINE, color="#555555", linestyle="--", linewidth=1.4,
               label=f"chance baseline ({CHANCE_BASELINE:.0%}, Type I rate)")

    ax.set_xlabel("Rating band midpoint (average Elo of the two players)")
    ax.set_ylabel("S_b: fraction of openings with a significant win-rate effect")
    ax.set_title(
        "Do winning openings vanish at high ratings?\n"
        "Fraction of openings significantly off the band's average win rate, by rating",
        fontsize=11, loc="left",
    )
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
