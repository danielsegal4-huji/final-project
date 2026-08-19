"""Step 1 of the H2 pipeline: build the labeled per-game opening table from the
raw Lichess CSV.

Streams data/lichess_full_1M.csv and keeps decisive games (draws dropped, same
convention as H1) whose average Elo, (WhiteElo+BlackElo)/2, falls inside the
rating-band range, and whose Moves field yields at least PREFIX_PLIES tokens.
The Elo-gap confound is NOT filtered here - rating_gap is kept as a column so
compute_band_significance.py and robustness_gapwindow_sweep.py can apply
different gap windows to the same table without re-streaming the CSV.

Every game is labeled at all three opening granularities used by the three
methods (ECO-3 code, ECO family, and a self-derived first-6-ply move prefix)
so all three see exactly the same population, cached to
artifacts/H2/h2_labeled_openings.parquet (one row per game: white_win,
avg_elo, rating_gap, band, eco3, eco_family, move_prefix6).

Run:  python build_labeled_openings.py
"""

from __future__ import annotations

import sys
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
CSV_PATH = paths.GAMES_CSV
OUT_PATH = paths.LABELED_GAMES_PARQUET

# 200-Elo bands from 1000 to 2400; games outside this range are dropped, same
# as H1 restricting to a population where the question is well-posed.
RATING_BAND_EDGES = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400]

PREFIX_PLIES = 6         # self-derived opening granularity: first 6 half-moves
CHUNK_SIZE = 100_000     # CSV rows per streaming chunk

USE_COLS = ["Result", "WhiteElo", "BlackElo", "ECO", "Moves"]

# --------------------------------------------------------------------------- #
# Move-text cleaning (same approach as H1's build_labeled_move_tokens.py)
# --------------------------------------------------------------------------- #
_CLOCK_COMMENT_RE = re.compile(r"\{[^}]*\}")          # { [%clk 0:00:30] }
_MOVE_NUMBER_RE = re.compile(r"^\d+\.(\.\.)?$")        # "1." or "1..."
_RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}


def move_prefix(moves_text: str, n_plies: int = PREFIX_PLIES) -> str | None:
    """First n_plies SAN tokens of a raw Lichess Moves string, space-joined.

    Returns None if fewer than n_plies tokens are found (clock comments and
    move-number/result tokens don't count).
    """
    if not isinstance(moves_text, str) or not moves_text:
        return None

    cleaned = _CLOCK_COMMENT_RE.sub(" ", moves_text)

    tokens: list[str] = []
    for tok in cleaned.split():
        if _MOVE_NUMBER_RE.match(tok):
            continue
        if tok in _RESULT_TOKENS:
            continue
        tokens.append(tok)
        if len(tokens) >= n_plies:
            break
    if len(tokens) < n_plies:
        return None
    return " ".join(tokens)


# --------------------------------------------------------------------------- #
# Main streaming build
# --------------------------------------------------------------------------- #
def build() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Cannot find input CSV at {CSV_PATH}")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    edges = np.array(RATING_BAND_EDGES)

    schema = pa.schema(
        [
            ("white_win", pa.int8()),
            ("avg_elo", pa.float32()),
            ("rating_gap", pa.int16()),
            ("band", pa.int8()),
            ("eco3", pa.string()),
            ("eco_family", pa.string()),
            ("move_prefix6", pa.string()),
        ]
    )

    writer = pq.ParquetWriter(OUT_PATH, schema, compression="zstd")

    total_read = 0
    kept = 0
    dropped_draw = 0
    dropped_result = 0       # "*" or missing result
    dropped_elo_missing = 0
    dropped_band_range = 0   # avg_elo outside [edges[0], edges[-1])
    dropped_no_eco = 0
    dropped_short_prefix = 0
    t0 = time.time()

    reader = pd.read_csv(
        CSV_PATH,
        usecols=USE_COLS,
        chunksize=CHUNK_SIZE,
        dtype={"Result": "string", "ECO": "string", "Moves": "string"},
    )

    for chunk in reader:
        total_read += len(chunk)

        white_elo = pd.to_numeric(chunk["WhiteElo"], errors="coerce")
        black_elo = pd.to_numeric(chunk["BlackElo"], errors="coerce")
        result = chunk["Result"]

        is_white_win = result == "1-0"
        is_black_win = result == "0-1"
        is_draw = result == "1/2-1/2"
        decisive = is_white_win | is_black_win

        dropped_draw += int(is_draw.sum())
        dropped_result += int((~decisive & ~is_draw).sum())

        elo_valid = white_elo.notna() & black_elo.notna()
        dropped_elo_missing += int((decisive & ~elo_valid).sum())

        avg_elo = (white_elo + black_elo) / 2.0
        in_range = (avg_elo >= edges[0]) & (avg_elo < edges[-1])
        dropped_band_range += int((decisive & elo_valid & ~in_range).sum())

        has_eco = chunk["ECO"].str.len().fillna(0) >= 3
        dropped_no_eco += int((decisive & elo_valid & in_range & ~has_eco).sum())

        keep_mask = decisive & elo_valid & in_range & has_eco
        sub = chunk[keep_mask].copy()
        if sub.empty:
            continue

        prefixes = sub["Moves"].map(move_prefix)
        has_prefix = prefixes.notna()
        dropped_short_prefix += int((~has_prefix).sum())
        if not has_prefix.any():
            continue

        sub = sub[has_prefix]
        sub_white_elo = white_elo[keep_mask][has_prefix]
        sub_black_elo = black_elo[keep_mask][has_prefix]
        sub_avg_elo = avg_elo[keep_mask][has_prefix].astype("float32")
        sub_label = (result[keep_mask][has_prefix] == "1-0").astype("int8")
        sub_gap = (sub_white_elo - sub_black_elo).astype("int16")
        sub_band = np.digitize(sub_avg_elo.to_numpy(), edges) - 1
        eco3 = sub["ECO"].str[:3].str.upper()
        eco_family = eco3.str[0]

        out = pd.DataFrame(
            {
                "white_win": sub_label.to_numpy(),
                "avg_elo": sub_avg_elo.to_numpy(),
                "rating_gap": sub_gap.to_numpy(),
                "band": sub_band.astype("int8"),
                "eco3": eco3.to_numpy(),
                "eco_family": eco_family.to_numpy(),
                "move_prefix6": prefixes[has_prefix].to_numpy(),
            }
        )
        kept += len(out)

        writer.write_table(pa.Table.from_pandas(out, schema=schema, preserve_index=False))

        print(
            f"  read {total_read:>9,}  kept {kept:>8,}  "
            f"({time.time() - t0:5.1f}s)",
            flush=True,
        )

    writer.close()

    # --------------------------- final report ------------------------------ #
    dt = time.time() - t0
    print("\n=== build_labeled_openings: DONE ===")
    print(f"input CSV                : {CSV_PATH}")
    print(f"output parquet           : {OUT_PATH}")
    print(f"total games read         : {total_read:,}")
    print(f"kept (H2 population)     : {kept:,}")
    print(f"dropped - draws          : {dropped_draw:,}")
    print(f"dropped - non-decisive(*): {dropped_result:,}")
    print(f"dropped - missing Elo    : {dropped_elo_missing:,}")
    print(f"dropped - outside bands  : {dropped_band_range:,}  "
          f"(avg Elo outside [{edges[0]},{edges[-1]}))")
    print(f"dropped - no ECO code    : {dropped_no_eco:,}")
    print(f"dropped - short opening  : {dropped_short_prefix:,}  "
          f"(fewer than {PREFIX_PLIES} plies logged)")
    print(f"elapsed                  : {dt:.1f}s")
    if kept:
        white_rate = (
            pq.read_table(OUT_PATH, columns=["white_win"])
            .column("white_win")
            .to_pandas()
            .mean()
        )
        print(f"White-win rate in kept   : {white_rate:.4f}  "
              f"(sanity: should be a little above 0.5)")


if __name__ == "__main__":
    build()
