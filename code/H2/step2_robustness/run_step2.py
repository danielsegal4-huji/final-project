"""Runs step 2 of the H2 pipeline: robustness checks on the headline result.

Runs the two scripts below in order, skipping any that already finished.
Each can still be run on its own.

    robustness_matched_openings.py   same openings across every band -> is the
                                      headline result a matching artifact?
    robustness_gapwindow_sweep.py    headline test at 4 Elo-gap windows -> is
                                      it sensitive to the confound control?

Both read step 1's outputs, so run_step1.py must have finished first.

Run:  python run_step2.py
      python run_step2.py --list      show what would run and why
      python run_step2.py --force     re-run everything
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402
import runner  # noqa: E402

RES = paths.RESULTS
ART = paths.ARTIFACTS

STAGES = [
    runner.Stage(
        name="matched_openings",
        script=str(HERE / "robustness_matched_openings.py"),
        outputs=[RES / "robustness_matched_openings.json"],
    ),
    runner.Stage(
        name="gapwindow_sweep",
        script=str(HERE / "robustness_gapwindow_sweep.py"),
        outputs=[RES / "robustness_gapwindow_sweep.csv"],
        params=runner.read_constants(
            HERE / "robustness_gapwindow_sweep.py",
            ["GAP_WINDOWS", "RATING_BAND_EDGES", "MIN_CELL_NP"],
        ),
    ),
]


def preflight():
    missing = [
        p for p in (ART / "opening_effects_eco3.csv", paths.LABELED_GAMES_PARQUET)
        if not p.exists()
    ]
    if missing:
        names = ", ".join(str(p) for p in missing)
        return f"Step 1 outputs not found ({names}). Run step1_opening_dispersion/run_step1.py first."
    return None


if __name__ == "__main__":
    raise SystemExit(
        runner.run_all("Step 2: robustness checks", STAGES, preflight)
    )
