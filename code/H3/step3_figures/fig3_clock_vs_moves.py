"""F3: the clock against the moves, on the same axes.

Context principle: H1's curve is the reference the reader needs in order to
judge whether H3's curve means anything.

Labels sit to the RIGHT of each line's final point, in a margin reserved for
them by extending the x limit. Direct labels beat a legend (05-Visualization-long
p58), but only if they do not collide with the title or with each other, which is
why the room is made explicitly rather than by nudging offsets.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths                             # noqa: E402
import plot_style                        # noqa: E402

plot_style.apply()
m = pd.read_csv(paths.RESULTS / "clock_vs_moves.csv")
CLOCK, MOVES = "#0072B2", "#D55E00"
xmax = m.n_plies.max()
xlim = (m.n_plies.min() - 1, xmax + 9)       # right-hand margin for the labels
TICKS = list(m.n_plies)                      # tick only where data exists

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))

a1.plot(m.n_plies, 100 * m.h3_lift, "-o", ms=5, lw=2, color=CLOCK)
a1.plot(m.n_plies, 100 * m.h1_lift, "-s", ms=5, lw=2, color=MOVES)
a1.axhline(0, color=plot_style.BASELINE_GREY, lw=0.8, ls="--")
a1.annotate("H3: clock\n1 feature", (xmax, 100 * m.h3_lift.iloc[-1]),
            xytext=(9, 0), textcoords="offset points", va="center",
            fontsize=8.5, color=CLOCK)
a1.annotate("H1: moves\n9,773 features", (xmax, 100 * m.h1_lift.iloc[-1]),
            xytext=(9, 0), textcoords="offset points", va="center",
            fontsize=8.5, color=MOVES)
a1.set_xlim(*xlim); a1.set_xticks(TICKS)
a1.set_xlabel("plies of opening used")
a1.set_ylabel("accuracy over baseline\n(percentage points)")
a1.set_title("Accuracy above the majority baseline", pad=10)

a2.plot(m.n_plies, m.h3_auc, "-o", ms=5, lw=2, color=CLOCK)
a2.plot(m.n_plies, m.h1_auc, "-s", ms=5, lw=2, color=MOVES)
a2.axhline(0.5, color=plot_style.BASELINE_GREY, lw=0.8, ls="--")
# The two AUC curves finish close together, so the labels are staggered
# vertically to keep them apart.
a2.annotate("H3: clock", (xmax, m.h3_auc.iloc[-1]), xytext=(9, 5),
            textcoords="offset points", va="center", fontsize=8.5, color=CLOCK)
a2.annotate("H1: moves", (xmax, m.h1_auc.iloc[-1]), xytext=(9, -6),
            textcoords="offset points", va="center", fontsize=8.5, color=MOVES)
a2.set_xlim(*xlim); a2.set_xticks(TICKS)
a2.set_xlabel("plies of opening used")
a2.set_ylabel("AUC")
a2.set_title("Ranking quality (AUC)", pad=10)

fig.suptitle("One number from the clock outperforms thousands of features from the moves",
             fontsize=12, y=1.06)
fig.text(0.5, -0.13, "H1's figures are its own published holdout on 717,135 games and a different "
                     "split; H3's are this pipeline's holdout on 202,316. Same even-Elo window, "
                     "same N.", ha="center", fontsize=7.5, color="#555555")
fig.savefig(paths.FIGURES / "h3_fig3_clock_vs_moves.png")
print("wrote", paths.FIGURES / "h3_fig3_clock_vs_moves.png")
