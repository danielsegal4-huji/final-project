"""Measure game-length coverage over the H1 population.

Streams the raw CSV with the same filters as the dataset builder and reports
the fraction of games reaching each depth in DEPTHS. Used to choose MAX_PLIES
and to annotate survivorship on the figures.

Output: results/H1/game_length_coverage.csv.

Run:  python profile_game_lengths.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)

from build_labeled_move_tokens import (  # noqa: E402
    CSV_PATH,
    EVEN_ELO_WINDOW,
    _CLOCK_COMMENT_RE,
    _MOVE_NUMBER_RE,
    _RESULT_TOKENS,
)

OUT_CSV = paths.RESULTS / "game_length_coverage.csv"

CHUNK_SIZE = 100_000
DEPTHS = [20, 30, 40, 50, 60, 70, 80, 100, 120]


def count_plies(moves_text: str) -> int:
    """Count SAN half-moves in a raw Moves field, same parse as the builder."""
    if not isinstance(moves_text, str) or not moves_text:
        return 0
    cleaned = _CLOCK_COMMENT_RE.sub(" ", moves_text)
    n = 0
    for tok in cleaned.split():
        if _MOVE_NUMBER_RE.match(tok) or tok in _RESULT_TOKENS:
            continue
        n += 1
    return n


def main() -> None:
    lengths: list[int] = []
    reader = pd.read_csv(
        CSV_PATH,
        usecols=["Result", "WhiteElo", "BlackElo", "Moves"],
        chunksize=CHUNK_SIZE,
        dtype={"Result": "string", "Moves": "string"},
    )
    total_read = 0
    for chunk in reader:
        total_read += len(chunk)
        white_elo = pd.to_numeric(chunk["WhiteElo"], errors="coerce")
        black_elo = pd.to_numeric(chunk["BlackElo"], errors="coerce")
        decisive = chunk["Result"].isin(["1-0", "0-1"])
        even = (white_elo - black_elo).abs() <= EVEN_ELO_WINDOW
        keep = decisive & white_elo.notna() & black_elo.notna() & even
        for mv in chunk.loc[keep, "Moves"]:
            n = count_plies(mv)
            if n >= 1:
                lengths.append(n)
        print(f"  read {total_read:>9,}  collected {len(lengths):>8,}", flush=True)

    arr = np.array(lengths)
    print(f"\nH1 population size: {len(arr):,}")
    print(f"ply length: mean {arr.mean():.1f}  median {np.median(arr):.0f}  "
          f"p90 {np.percentile(arr, 90):.0f}  max {arr.max()}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write("depth_plies,fraction_reaching,games_reaching\n")
        print("\ndepth  fraction of games reaching it")
        for d in DEPTHS:
            frac = float((arr >= d).mean())
            fh.write(f"{d},{frac:.4f},{int((arr >= d).sum())}\n")
            print(f"  {d:>3}  {frac:6.1%}")
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
