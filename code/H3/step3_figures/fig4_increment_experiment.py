"""F4: the increment quasi-experiment, band by band.

Redrawn as aligned lines rather than grouped bars. The course's conditioning
example (05-Visualization-long, p. 40) rejects exactly the grouped-bar-in-blocks
form for a two-subgroup comparison across a category, because comparing across
blocks is hard; the fix is to put both subgroups on a shared x axis as lines.
The gap between the two lines is the quantity of interest here, and lines make
it readable directly.

Direct labels rather than a legend (p. 58); reference line at zero (p. 59);
title states the takeaway (p. 59).
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths                             # noqa: E402
import plot_style                        # noqa: E402

plot_style.apply()
obj = json.loads((paths.RESULTS / "increment_experiment.json").read_text())
d = obj["difference_test"]
pb = d["per_rating_band"]
bands = [b for b in ["<1200", "1200-1399", "1400-1599", "1600-1799",
                     "1800-1999", "2000-2199", "2200+"] if b in pb]
x = np.arange(len(bands))
no_inc = [pb[b]["spread_180+0_pp"] for b in bands]
inc = [pb[b]["spread_180+2_pp"] for b in bands]

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axhline(0, color="#333333", lw=0.9)
# shade the gap between the arms -- the gap IS the finding
ax.fill_between(x, no_inc, inc, color="#0072B2", alpha=0.10, zorder=1)
ax.plot(x, no_inc, "-o", ms=5.5, lw=2, color="#D55E00", zorder=3)
ax.plot(x, inc, "-o", ms=5.5, lw=2, color="#0072B2", zorder=3)
ax.annotate("180+0\nno increment", (x[-1], no_inc[-1]), xytext=(8, -2),
            textcoords="offset points", fontsize=8.5, color="#D55E00", va="center")
ax.annotate("180+2\n2s increment", (x[-1], inc[-1]), xytext=(8, 2),
            textcoords="offset points", fontsize=8.5, color="#0072B2", va="center")
ax.set_xticks(x); ax.set_xticklabels(bands, rotation=20)
ax.set_ylabel("penalty for slow opening play\n(percentage points)")
ax.set_xlabel("rating band")
ax.set_xlim(-0.3, len(bands) - 0.3 + 1.0)
ax.set_title("Giving the clock two seconds back per move softens the penalty in "
             f"{d['bands_with_positive_shrinkage']} of {d['bands_total']} rating bands",
             fontsize=11.5)
# The caption must agree with the writeup, which leads on the propensity-matched
# estimate rather than the raw pooled one.
pm = json.loads((paths.RESULTS / "propensity_matching.json").read_text())
fig.text(0.5, -0.13,
         f"Both arms share a 180s base time, so only the clock economy differs. Bands shown are "
         f"unmatched; median shrinkage {d['median_band_shrinkage_pp']:+.2f} pp.\n"
         f"Pooled and unmatched the difference is {d['shrinkage_pp']:+.2f} pp "
         f"(CI [{d['shrinkage_ci95_pp'][0]:+.2f}, {d['shrinkage_ci95_pp'][1]:+.2f}], not "
         f"significant), because the arms differ by about 87 Elo. After propensity-score matching "
         f"balances them\n(87 Elo to 0.0 across {pm['n_matched_pairs']:,} pairs) the shrinkage is "
         f"{pm['shrinkage_pp']:+.2f} pp, CI [{pm['shrinkage_ci95_pp'][0]:+.2f}, "
         f"{pm['shrinkage_ci95_pp'][1]:+.2f}] - significant.\n"
         f"Quasi-experimental throughout: players self-select into time controls. "
         f"Source: Lichess public database, May 2026.",
         ha="center", fontsize=7.5, color="#555555")
fig.savefig(paths.FIGURES / "h3_fig4_increment_experiment.png")
print("wrote", paths.FIGURES / "h3_fig4_increment_experiment.png")
