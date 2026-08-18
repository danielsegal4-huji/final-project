"""F2: which channel carries the effect.

The whole point of the hypothesis. Each panel shows how the probability of the
four possible outcomes moves across the burn quintiles. Board outcomes are
blues, flag outcomes are oranges, so the reader sees at a glance that the
oranges cross and the blues do not.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths                      # noqa: E402
import plot_style                        # noqa: E402

plot_style.apply()
d = pd.read_csv(paths.RESULTS / "channel_decomposition.csv")
LABEL = {"white_board": "White wins at the board", "black_board": "Black wins at the board",
         "white_flag": "White wins on Black's flag", "black_flag": "Black wins on White's flag"}

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, sp in zip(axes, h3lib.PRIMARY_SPEEDS):
    s = d[d.speed == sp].sort_values("quintile")
    for c in ["white_board", "black_board", "white_flag", "black_flag"]:
        ax.plot(s.quintile, 100 * s[c], "-o", ms=4, lw=1.7,
                color=plot_style.CAT_COLORS[c], label=LABEL[c])
    ax.set_title(sp)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("White's opening time use\n(quintile: 1 = fastest)")
axes[0].set_ylabel("share of games (%)")
# Direct labels on the last panel instead of a legend (p. 58: no legend hunting).
for c in ["white_board", "black_board", "white_flag", "black_flag"]:
    s = d[d.speed == h3lib.PRIMARY_SPEEDS[-1]].sort_values("quintile")
    axes[-1].annotate(LABEL[c], (5, 100 * s[c].iloc[-1]), xytext=(7, 0),
                      textcoords="offset points", va="center", fontsize=8,
                      color=plot_style.CAT_COLORS[c])
fig.subplots_adjust(right=0.72)
fig.suptitle("Slow opening play loses on the clock, not on the board:\n"
             "flag outcomes swing 4–16 pp, board outcomes never more than 2.8 pp",
             fontsize=12, y=1.10)
fig.subplots_adjust(bottom=0.26)
fig.text(0.5, -0.13, "Competing-risks decomposition on the holdout half. Termination is part of the OUTCOME, never a "
                     "conditioning variable, so no post-treatment collider is opened.\n"
                     "In Blitz and Rapid the board channels are statistically indistinguishable from zero. In Bullet the "
                     "board channel is small but real and runs the OTHER way (+2.8 pp):\nthinking longer slightly improves "
                     "play at the board, and is then overwhelmed by a 16 pp rise in flag risk.",
         ha="center", fontsize=7.5, color="#555555")
fig.savefig(paths.FIGURES / "h3_fig2_channel_decomposition.png")
print("wrote", paths.FIGURES / "h3_fig2_channel_decomposition.png")
