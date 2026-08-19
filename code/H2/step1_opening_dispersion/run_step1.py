"""Runs step 1 of the H2 pipeline: opening win-rate spread by rating band.

Runs the five scripts below in order, skipping any that already finished.
Each can still be run on its own if you only want that piece.

    build_labeled_openings.py     the games CSV -> the labeled opening table
    compute_band_significance.py  -> per-opening Z-tests, S_b per band (x3 methods)
    profile_opening_coverage.py   how much of each band the eligible openings cover
    compute_top_opening_movers.py the openings driving each band's spread
    plot_spread_vs_rating.py      -> figures/H2/h2_spread_vs_rating.png

Expect a few minutes total - this table is far smaller than H1's move-token
one, so nothing here approaches H1's training runtimes.

Run:  python run_step1.py
      python run_step1.py --list      show what would run and why
      python run_step1.py --force     re-run everything
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402
import runner  # noqa: E402

ART = paths.ARTIFACTS
RES = paths.RESULTS

GRANULARITY_TAGS = ["", "fam_", "prefix_"]
GRANULARITY_COLS = ["eco3", "eco_family", "move_prefix6"]

STAGES = [
    runner.Stage(
        name="labeled_games",
        script=str(HERE / "build_labeled_openings.py"),
        outputs=[paths.LABELED_GAMES_PARQUET],
        params=runner.read_constants(
            HERE / "build_labeled_openings.py",
            ["RATING_BAND_EDGES", "PREFIX_PLIES"],
        ),
        note="streams the 2 GB CSV, a few minutes",
    ),
    runner.Stage(
        name="significance",
        script=str(HERE / "compute_band_significance.py"),
        outputs=(
            [RES / f"{tag}significance_by_band.csv" for tag in GRANULARITY_TAGS]
            + [RES / f"{tag}evaluation_summary.json" for tag in GRANULARITY_TAGS]
            + [ART / f"opening_effects_{col}.csv" for col in GRANULARITY_COLS]
        ),
        params=runner.read_constants(
            HERE / "compute_band_significance.py",
            ["RATING_BAND_EDGES", "EVEN_ELO_WINDOW", "MIN_CELL_NP", "Z_CRIT"],
        ),
    ),
    runner.Stage(
        name="coverage",
        script=str(HERE / "profile_opening_coverage.py"),
        outputs=[RES / "opening_coverage_by_band.csv"],
        note="how much of each band the eligible (ECO-3) openings cover",
    ),
    runner.Stage(
        name="top_movers",
        script=str(HERE / "compute_top_opening_movers.py"),
        outputs=[RES / "top_opening_effects_by_band.csv"],
        params=runner.read_constants(
            HERE / "compute_top_opening_movers.py", ["TOP_K"]
        ),
    ),
    runner.Stage(
        name="plot",
        script=str(HERE / "plot_spread_vs_rating.py"),
        outputs=[paths.FIGURES / "h2_spread_vs_rating.png"],
    ),
]


def preflight():
    if not paths.GAMES_CSV.exists():
        return (
            f"The games CSV is not at {paths.GAMES_CSV}.\n"
            f"See code/dataset/README.md for the download link, or set "
            f"CHESS_DATA_DIR to the folder holding it."
        )
    return None


if __name__ == "__main__":
    raise SystemExit(
        runner.run_all("Step 1: opening win-rate spread by rating band", STAGES, preflight)
    )
