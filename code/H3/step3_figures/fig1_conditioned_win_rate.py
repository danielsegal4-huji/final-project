"""F1: the headline effect, conditioned on rating band and speed class.

Conditioning, as the course defines it (05-Visualization-long, p. 40), means
ALIGNING subgroups on a shared axis so they can be compared directly -- the
worked example there rejects side-by-side blocks in favour of one panel with the
subgroups drawn as lines on the same x positions. So the three speed classes are
overlaid within each rating band rather than split into separate rows.

Also applied: a reference line at even odds and direct line labels rather than a
legend (p. 58-59), consistent y limits across panels (p. 36), and a title that
states the takeaway rather than describing the axes (p. 59).
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths                      # noqa: E402
import plot_style                        # noqa: E402

plot_style.apply()
q = pd.read_csv(paths.RESULTS / "burn_quintiles.csv")
bands = h3lib.FIGURE_BANDS

fig, axes = plt.subplots(1, len(bands), figsize=(11.5, 3.6), sharey=True)
for j, bd in enumerate(bands):
    ax = axes[j]
    ax.axhline(50, color=plot_style.BASELINE_GREY, lw=0.9, ls="--", zorder=1)
    for sp in h3lib.PRIMARY_SPEEDS:
        s = q[(q.speed == sp) & (q.rating_band == bd)].sort_values("quintile")
        if not len(s):
            continue
        ax.plot(s.quintile, 100 * s.white_win_rate, "-o", ms=4, lw=1.8,
                color=plot_style.SPEED_COLORS[sp], zorder=3)
        # direct label at the end of each line, instead of a legend (p. 58)
        if j == len(bands) - 1:
            ax.annotate(sp, (s.quintile.iloc[-1], 100 * s.white_win_rate.iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=plot_style.SPEED_COLORS[sp])
    ax.set_title(f"{bd} Elo", fontsize=9.5)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("White's opening time use\n(quintile: 1 = fastest)")
axes[0].set_ylabel("White win %")
axes[0].annotate("even odds", (1.05, 50), xytext=(0, 5), textcoords="offset points",
                 fontsize=7.5, color=plot_style.BASELINE_GREY)
fig.subplots_adjust(right=0.90)
fig.suptitle("Spending more of your clock in the first five moves costs you the game, "
             "in every rating band —\nand the faster the time control, the steeper the cost",
             fontsize=12, y=1.10)
fig.text(0.5, -0.20, "Even-rated games (|Elo gap| ≤ 70), holdout half, n = 202,316. Quintile cut "
                     "points taken from the fit half.\nSource: Lichess public database, May 2026.",
         ha="center", fontsize=7.5, color="#555555")
fig.savefig(paths.FIGURES / "h3_fig1_conditioned_win_rate.png")
print("wrote", paths.FIGURES / "h3_fig1_conditioned_win_rate.png")
