"""Step 1 of the H1 pipeline: build the labeled opening-token table from the
raw Lichess CSV.

Streams data/lichess_full_1M.csv and keeps the H1 population: decisive games
(draws dropped) between players within EVEN_ELO_WINDOW Elo points, with at
least one real move. The Moves field is cleaned to bare SAN tokens, capped at
MAX_PLIES half-moves, and cached to artifacts/H1/h1_labeled_move_tokens.parquet
(one row per game: white_win, white_elo, black_elo, rating_gap, n_plies_kept,
moves).

Run:  python build_labeled_move_tokens.py
"""

from __future__ import annotations

import sys
import re
import time
from pathlib import Path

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
OUT_PATH = paths.TOKENS_PARQUET

EVEN_ELO_WINDOW = 70      # max |WhiteElo - BlackElo|
MAX_PLIES = 60            # ~53% of games reach ply 60 (see profile_game_lengths.py)
MIN_PLIES = 1             # drop empty/abandoned games
CHUNK_SIZE = 100_000      # CSV rows per streaming chunk

USE_COLS = ["Result", "WhiteElo", "BlackElo", "Moves"]

# --------------------------------------------------------------------------- #
# Move-text cleaning
# --------------------------------------------------------------------------- #
# Raw Moves field: "1. e4 { [%clk 0:00:30] } 1... e5 { ... } 2. Nf3 ..."

_CLOCK_COMMENT_RE = re.compile(r"\{[^}]*\}")          # { [%clk 0:00:30] }
_MOVE_NUMBER_RE = re.compile(r"^\d+\.(\.\.)?$")        # "1." or "1..."
_RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}


def moves_to_tokens(moves_text: str, max_plies: int = MAX_PLIES) -> list[str]:
    """Convert a raw Lichess Moves string into a list of SAN move tokens.

    Clock/eval comments in ``{ ... }`` are removed, move-number tokens
    ("1.", "1...") and the trailing result token are dropped, and only the
    first ``max_plies`` half-moves are returned.
    """
    if not isinstance(moves_text, str) or not moves_text:
        return []

    cleaned = _CLOCK_COMMENT_RE.sub(" ", moves_text)

    tokens: list[str] = []
    for tok in cleaned.split():
        if _MOVE_NUMBER_RE.match(tok):
            continue
        if tok in _RESULT_TOKENS:
            continue
        tokens.append(tok)
        if len(tokens) >= max_plies:
            break
    return tokens


# --------------------------------------------------------------------------- #
# Main streaming build
# --------------------------------------------------------------------------- #
def build() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Cannot find input CSV at {CSV_PATH}")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("white_win", pa.int8()),
            ("white_elo", pa.int16()),
            ("black_elo", pa.int16()),
            ("rating_gap", pa.int16()),
            ("n_plies_kept", pa.int16()),
            ("moves", pa.list_(pa.string())),
        ]
    )

    writer = pq.ParquetWriter(OUT_PATH, schema, compression="zstd")

    total_read = 0
    kept = 0
    dropped_draw = 0
    dropped_result = 0     # "*" or missing result
    dropped_elo_gap = 0
    dropped_no_moves = 0
    t0 = time.time()

    reader = pd.read_csv(
        CSV_PATH,
        usecols=USE_COLS,
        chunksize=CHUNK_SIZE,
        dtype={"Result": "string", "Moves": "string"},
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

        gap = white_elo - black_elo
        even = gap.abs() <= EVEN_ELO_WINDOW
        elo_valid = white_elo.notna() & black_elo.notna()

        # counted only for decisive games with valid Elo, so the report is meaningful
        dropped_elo_gap += int((decisive & elo_valid & ~even).sum())

        keep_mask = decisive & elo_valid & even
        sub = chunk[keep_mask].copy()
        if sub.empty:
            continue

        sub_gap = (white_elo[keep_mask] - black_elo[keep_mask]).astype("int16")
        sub_white_elo = white_elo[keep_mask].astype("int16")
        sub_black_elo = black_elo[keep_mask].astype("int16")
        sub_label = (result[keep_mask] == "1-0").astype("int8")

        token_lists = sub["Moves"].map(moves_to_tokens)
        n_plies = token_lists.map(len)
        has_moves = n_plies >= MIN_PLIES
        dropped_no_moves += int((~has_moves).sum())

        if not has_moves.any():
            continue

        out = pd.DataFrame(
            {
                "white_win": sub_label[has_moves].to_numpy(),
                "white_elo": sub_white_elo[has_moves].to_numpy(),
                "black_elo": sub_black_elo[has_moves].to_numpy(),
                "rating_gap": sub_gap[has_moves].to_numpy(),
                "n_plies_kept": n_plies[has_moves].astype("int16").to_numpy(),
                "moves": token_lists[has_moves].to_list(),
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
    print("\n=== build_labeled_move_tokens: DONE ===")
    print(f"input CSV                : {CSV_PATH}")
    print(f"output parquet           : {OUT_PATH}")
    print(f"total games read         : {total_read:,}")
    print(f"kept (H1 population)     : {kept:,}")
    print(f"dropped - draws          : {dropped_draw:,}")
    print(f"dropped - non-decisive(*): {dropped_result:,}")
    print(f"dropped - |gap| > {EVEN_ELO_WINDOW:>3}    : {dropped_elo_gap:,}")
    print(f"dropped - no moves       : {dropped_no_moves:,}")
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
