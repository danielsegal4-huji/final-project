"""Shared locations for the H2 code.

Every script resolves its inputs and outputs through this module rather than
hardcoding relative paths, so H2's step folders can sit apart and still agree
on where the dataset, the cached intermediates and the results are. Mirrors
code/H1/paths.py exactly, with H1's step1-specific intermediates (feature
matrices, trained models) replaced by the one table this hypothesis needs.

The layout assumed here:

    code/
        dataset/    the script that built the games CSV
        H2/         this file and the two step folders
    data/           lichess_full_1M.csv (see the dataset README to obtain it)
    results/H2/     the significance tables and summaries
    figures/H2/     the plot
    artifacts/H2/   cached intermediates, rebuilt by running the pipeline

The games CSV is shared with H1, so it is not nested under H2. Everything is
resolved from this file's own location, so the scripts work wherever the
project is unpacked.

Set CHESS_DATA_DIR to point at the dataset if it lives somewhere else, and
CHESS_OUT_DIR to write the outputs somewhere other than the project root.
"""

import os
from pathlib import Path

H2_CODE = Path(__file__).resolve().parent
CODE = H2_CODE.parent
PROJECT = CODE.parent

# This hypothesis owns a subfolder of each output directory, named after the
# code folder, so H1 and H3 can write alongside without clashing.
HYPOTHESIS = H2_CODE.name

# Outputs. CHESS_OUT_DIR moves all of them together.
OUT = Path(os.environ.get("CHESS_OUT_DIR", PROJECT))
ARTIFACTS = OUT / "artifacts" / HYPOTHESIS
RESULTS = OUT / "results" / HYPOTHESIS
FIGURES = OUT / "figures" / HYPOTHESIS

# The games CSV is shared by every hypothesis, so it sits at the project root.
DATA = Path(os.environ.get("CHESS_DATA_DIR", PROJECT / "data"))
GAMES_CSV = DATA / "lichess_full_1M.csv"

# Step 1's one intermediate: the labeled per-game opening table that every
# later script (significance, coverage, top movers, both robustness checks)
# reads instead of re-streaming the raw CSV.
LABELED_GAMES_PARQUET = ARTIFACTS / "h2_labeled_openings.parquet"


def ensure_dirs():
    """Create the output folders if they are not there yet."""
    for d in (ARTIFACTS, RESULTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
