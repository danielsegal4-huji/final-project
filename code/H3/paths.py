"""Shared locations for the H3 code.

Mirrors code/H1/paths.py deliberately: same layout, same environment-variable
overrides, so H1 and H3 resolve inputs and outputs the same way and cannot
collide. H3 owns the "H3" subfolder of each output directory.

data/ is READ-ONLY. Nothing in H3 ever writes there.
"""

from __future__ import annotations

import os
from pathlib import Path

H3_CODE = Path(__file__).resolve().parent
CODE = H3_CODE.parent
PROJECT = CODE.parent

HYPOTHESIS = H3_CODE.name                      # "H3"

OUT = Path(os.environ.get("CHESS_OUT_DIR", PROJECT))
ARTIFACTS = OUT / "artifacts" / HYPOTHESIS
RESULTS = OUT / "results" / HYPOTHESIS
FIGURES = OUT / "figures" / HYPOTHESIS
NOTES = OUT / "notes"

DATA = Path(os.environ.get("CHESS_DATA_DIR", PROJECT / "data"))
GAMES_CSV = DATA / "lichess_full_1M.csv"

# H1's per-N metrics. Baseline B3 -- the move-token comparison -- is read from
# here rather than recomputed, so H3 cannot accidentally restate H1's result.
H1_METRICS = OUT / "results" / "H1" / "metrics_by_n.csv"

# Step 1 output. Gzipped CSV rather than parquet: this machine's Homebrew
# Python is PEP 668 externally-managed and pyarrow cannot be installed into it
# without --break-system-packages. Nothing outside H3 reads this intermediate,
# so the format is a free choice and gzip costs no dependency.
CLOCK_CSV = ARTIFACTS / "h3_clock_features.csv.gz"
ATTRITION_CSV = RESULTS / "filter_attrition.csv"


def ensure_dirs() -> None:
    for d in (ARTIFACTS, RESULTS, FIGURES, NOTES):
        d.mkdir(parents=True, exist_ok=True)
