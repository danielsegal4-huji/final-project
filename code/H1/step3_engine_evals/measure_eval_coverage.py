"""Step 0 (feasibility gate) of the H1 third approach: measure eval-database
coverage of the opening positions.

The Lichess evaluation database only contains positions users requested
analysis for, so before building features we measure how many positions our
games pass through are present. Replays a random sample of games, records each
ply's truncated FEN, then streams the eval file once (zstd decompressed on the
fly) and reports the hit-rate overall and per ply.

Outputs: results/H1/eval_coverage_by_ply.csv,
results/H1/eval_coverage_summary.json.

Run:  python -u measure_eval_coverage.py
"""

from __future__ import annotations

import sys
import io
import json
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import zstandard as zstd

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
PARQUET = paths.TOKENS_PARQUET
EVAL_ZST = paths.EVAL_ZST

RES = paths.RESULTS
COVERAGE_CSV = RES / "eval_coverage_by_ply.csv"
SUMMARY_JSON = RES / "eval_coverage_summary.json"

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SAMPLE_GAMES = 4000     # enough for a tight per-ply hit-rate estimate
MAX_PLIES = 60          # matches the depth of the feature matrices
SAMPLE_SEED = 42

READ_CHUNK = 32 * 1024 * 1024


def truncated_fen(board: chess.Board) -> str:
    """4-field FEN (board, turn, castling, en-passant) - the eval file's format,
    which omits the halfmove/fullmove clocks."""
    return " ".join(board.fen().split(" ")[:4])


def clean_san(san: str) -> str:
    """Strip Lichess annotation glyphs ('?!', '?', '!'); '+' and '#' are valid SAN."""
    return san.rstrip("?!")


def build_needed_fens() -> tuple[dict[str, set[int]], int]:
    """Replay a sample of games; return {fen: plies it occurs at} and games used."""
    df = pd.read_parquet(PARQUET, columns=["moves"])
    n = len(df)
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.choice(n, size=min(SAMPLE_GAMES, n), replace=False)
    print(f"sampling {len(idx):,} of {n:,} games; replaying openings to {MAX_PLIES} plies ...")

    fen_plies: dict[str, set[int]] = {}
    bad = 0
    for count, i in enumerate(idx):
        moves = df["moves"].iloc[int(i)]
        board = chess.Board()
        for ply, san in enumerate(moves[:MAX_PLIES], start=1):
            try:
                board.push_san(clean_san(san))
            except Exception:
                bad += 1
                break
            fen = truncated_fen(board)
            fen_plies.setdefault(fen, set()).add(ply)
        if (count + 1) % 1000 == 0:
            print(f"  replayed {count + 1:,} games, distinct FENs so far: {len(fen_plies):,}")
    if bad:
        print(f"  note: {bad} games had a move that failed to parse (stopped early)")
    print(f"  distinct FENs needed: {len(fen_plies):,}")
    return fen_plies, len(idx)


def main() -> None:
    if not PARQUET.exists():
        raise FileNotFoundError(f"Missing {PARQUET}")
    if not EVAL_ZST.exists():
        raise FileNotFoundError(f"Missing {EVAL_ZST}")
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    fen_plies, n_games = build_needed_fens()
    needed = set(fen_plies.keys())
    found: set[str] = set()

    print(f"streaming {EVAL_ZST.name} (decompresses on the fly, nothing written to disk) ...")
    dctx = zstd.ZstdDecompressor()
    n_records = 0
    with open(EVAL_ZST, "rb") as fh:
        reader = dctx.stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text:
            n_records += 1
            try:
                fen = json.loads(line)["fen"]
            except Exception:
                continue
            if fen in needed and fen not in found:
                found.add(fen)
                if len(found) == len(needed):
                    print("  found all needed FENs; stopping stream early")
                    break
            if n_records % 20_000_000 == 0:
                mb = fh.tell() / 1e6
                print(f"  scanned {n_records:,} records "
                      f"({mb:,.0f} MB compressed read), "
                      f"found {len(found):,}/{len(needed):,} needed FENs "
                      f"[{time.time() - t0:.0f}s]")
        bytes_read = fh.tell()

    per_ply_total = np.zeros(MAX_PLIES + 1, dtype=np.int64)
    per_ply_found = np.zeros(MAX_PLIES + 1, dtype=np.int64)
    for fen, plies in fen_plies.items():
        hit = fen in found
        for p in plies:
            per_ply_total[p] += 1
            if hit:
                per_ply_found[p] += 1

    rows = []
    for p in range(1, MAX_PLIES + 1):
        tot = int(per_ply_total[p])
        fnd = int(per_ply_found[p])
        rows.append((p, tot, fnd, (fnd / tot) if tot else 0.0))

    with open(COVERAGE_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write("ply,n_positions_sampled,n_found,coverage_fraction\n")
        for p, tot, fnd, frac in rows:
            fh.write(f"{p},{tot},{fnd},{frac:.5f}\n")

    overall = len(found) / len(needed) if needed else 0.0

    def region_cov(lo: int, hi: int) -> float:
        t = int(per_ply_total[lo:hi + 1].sum())
        f = int(per_ply_found[lo:hi + 1].sum())
        return (f / t) if t else 0.0

    summary = {
        "sample_games": int(n_games),
        "max_plies": MAX_PLIES,
        "distinct_fens_needed": int(len(needed)),
        "distinct_fens_found": int(len(found)),
        "overall_position_coverage": round(overall, 5),
        "coverage_plies_1_10": round(region_cov(1, 10), 5),
        "coverage_plies_1_20": round(region_cov(1, 20), 5),
        "coverage_plies_1_30": round(region_cov(1, 30), 5),
        "eval_records_scanned": int(n_records),
        "compressed_bytes_read": int(bytes_read),
        "elapsed_seconds": round(time.time() - t0, 1),
        "decision_hint": (
            "If early-ply coverage (plies 1-20) is high (say >60%), the "
            "engine-eval approach is viable; if it is low, positions users "
            "didn't analyze dominate and we'd need to self-evaluate instead."
        ),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== eval coverage: DONE ===")
    print(f"  sampled games              : {n_games:,}")
    print(f"  distinct FENs needed/found : {len(needed):,} / {len(found):,}")
    print(f"  overall position coverage  : {overall:.3f}")
    print(f"  coverage plies  1-10       : {region_cov(1,10):.3f}")
    print(f"  coverage plies  1-20       : {region_cov(1,20):.3f}")
    print(f"  coverage plies  1-30       : {region_cov(1,30):.3f}")
    print(f"  eval records scanned       : {n_records:,}")
    print(f"  compressed read            : {bytes_read/1e9:.1f} GB")
    print(f"  elapsed                    : {summary['elapsed_seconds']}s")
    print(f"  wrote {COVERAGE_CSV.name} and {SUMMARY_JSON.name}")


if __name__ == "__main__":
    main()
