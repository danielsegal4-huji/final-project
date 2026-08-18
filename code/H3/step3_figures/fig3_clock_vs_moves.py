"""F3: the clock against the moves, on the same axes.

Context principle: H1's curve is the reference the reader needs in order to
judge whether H3's curve means anything.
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

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
a1.plot(m.n_plies, 100 * m.h3_lift, "-o", ms=5, lw=2, color="#0072B2")
a1.plot(m.n_plies, 100 * m.h1_lift, "-s", ms=5, lw=2, color="#D55E00")
a1.axhline(0, color=plot_style.BASELINE_GREY, lw=0.8, ls="--")
a1.set_xlabel("plies of opening used"); a1.set_ylabel("accuracy over baseline (pp)")
a1.set_title("Accuracy above the majority baseline")
for y, lbl, col in [(m.h3_lift.iloc[-1]*100, "H3: clock\n(1 feature)", "#0072B2"),
                    (m.h1_lift.iloc[-1]*100, "H1: moves\n(9,773 features)", "#D55E00")]:
    a1.annotate(lbl, (m.n_plies.iloc[-1], y), xytext=(-4, 10), textcoords="offset points",
                fontsize=8, color=col, ha="right")

a2.plot(m.n_plies, m.h3_auc, "-o", ms=5, lw=2, color="#0072B2")
a2.plot(m.n_plies, m.h1_auc, "-s", ms=5, lw=2, color="#D55E00")
a2.axhline(0.5, color=plot_style.BASELINE_GREY, lw=0.8, ls="--")
a2.set_xlabel("plies of opening used"); a2.set_ylabel("AUC")
a2.set_title("Ranking quality (AUC)")
for y, lbl, col in [(m.h3_auc.iloc[-1], "H3: clock", "#0072B2"),
                    (m.h1_auc.iloc[-1], "H1: moves", "#D55E00")]:
    a2.annotate(lbl, (m.n_plies.iloc[-1], y), xytext=(-4, 8), textcoords="offset points",
                fontsize=8, color=col, ha="right")

fig.suptitle("One number from the clock outperforms thousands of features from the moves",
             fontsize=12, y=1.03)
fig.text(0.5, -0.09, "H1's figures are its own published holdout on 717,135 games and a different "
                     "split; H3's are this pipeline's holdout on 202,316. Same even-Elo window, same N.",
         ha="center", fontsize=7.5, color="#555555")
fig.savefig(paths.FIGURES / "h3_fig3_clock_vs_moves.png")
print("wrote", paths.FIGURES / "h3_fig3_clock_vs_moves.png")
