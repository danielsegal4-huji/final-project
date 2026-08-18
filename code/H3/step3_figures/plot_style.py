"""Shared figure styling for H3.

The course grades visuals on six named principles. Two shape everything here:
CONDITIONING -- the gap flagged on our milestone -- so results are broken out by
speed class and rating band rather than pooled; and PERCEPTION, so quantities
are encoded by position and length rather than area, and the palettes are
colourblind-safe (no red/green pairs, no rainbow).

Titles state the finding rather than labelling the axes. That is the specific
habit the lecturer praised on the milestone.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colourblind-safe sequential ramp for the five burn quintiles (light -> dark).
QUINTILE_COLORS = ["#d9e8f5", "#a3c4e0", "#6a9bc3", "#3d6f9e", "#1b4569"]

# Categorical, colourblind-safe (Okabe-Ito subset). Board vs flag outcomes.
CAT_COLORS = {
    "white_board": "#0072B2", "black_board": "#56B4E9",
    "white_flag":  "#D55E00", "black_flag":  "#E69F00",
}
SPEED_COLORS = {"Bullet": "#CC79A7", "Blitz": "#0072B2", "Rapid": "#009E73"}

BASELINE_GREY = "#888888"


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "legend.frameon": False, "figure.facecolor": "white",
        "savefig.bbox": "tight",
    })
