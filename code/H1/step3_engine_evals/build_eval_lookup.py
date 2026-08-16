"""Step 1 of the H1 third approach: build a FEN -> centipawn lookup for every
opening position.

Replays all games to MAX_PLIES, collects the distinct positions, and streams
the Lichess evaluation database once (zstd decompressed on the fly, never
unzipped) keeping only those FENs. MAX_PLIES = 14 because coverage collapses
beyond that (see measure_eval_coverage.py).

Scores are normalized to White's perspective (sign flipped when Black is to
move); mate scores become +/- MATE_CP; the deepest available analysis is used.

Outputs: artifacts/H1/eval_lookup.parquet (fen, cp_white),
artifacts/H1/eval_lookup_summary.json.

Run:  python -u build_eval_lookup.py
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
PARQUET = paths.TOKENS_PARQUET
EVAL_ZST = paths.EVAL_ZST

ART = paths.ARTIFACTS
LOOKUP_PARQUET = ART / "eval_lookup.parquet"
LOOKUP_SUMMARY = ART / "eval_lookup_summary.json"
# Periodic flush so a mid-stream interruption (~40 min run) keeps progress.
CHECKPOINT_PARQUET = ART / "eval_lookup_checkpoint.parquet"
CHECKPOINT_EVERY = 80_000_000   # records between checkpoints

MAX_PLIES = 14
MATE_CP = 10_000    # mate scores mapped to +/- this many centipawns
READ_CHUNK = 32 * 1024 * 1024


def clean_san(san: str) -> str:
    """Strip Lichess annotation glyphs ('?!', '?', '!'); '+' and '#' are valid SAN."""
    return san.rstrip("?!")


def truncated_fen(board: chess.Board) -> str:
    """4-field FEN (board, turn, castling, en-passant) - the eval file's format."""
    return " ".join(board.fen().split(" ")[:4])


def side_to_move_is_white(fen: str) -> bool:
    """The 2nd FEN field is 'w' or 'b'."""
    return fen.split(" ")[1] == "w"


def record_cp_white(obj: dict) -> int | None:
    """Best (deepest) eval from a record, converted to White's perspective.

    Returns None if the record has no usable eval.
    """
    evals = obj.get("evals")
    if not evals:
        return None
    best = max(evals, key=lambda e: e.get("depth", 0))
    pvs = best.get("pvs")
    if not pvs:
        return None
    pv = pvs[0]
    if "cp" in pv:
        score = int(pv["cp"])
    elif "mate" in pv:
        m = int(pv["mate"])
        score = MATE_CP if m > 0 else -MATE_CP
    else:
        return None
    if not side_to_move_is_white(obj["fen"]):
        score = -score
    return score


def build_needed_fens() -> set[str]:
    """Replay ALL games to MAX_PLIES and collect every distinct opening FEN."""
    df = pd.read_parquet(PARQUET, columns=["moves"])
    print(f"replaying {len(df):,} games to {MAX_PLIES} plies to collect needed FENs ...")
    needed: set[str] = set()
    bad = 0
    moves_col = df["moves"].to_numpy()
    for count, moves in enumerate(moves_col):
        board = chess.Board()
        for san in moves[:MAX_PLIES]:
            try:
                board.push_san(clean_san(san))
            except Exception:
                bad += 1
                break
            needed.add(truncated_fen(board))
        if (count + 1) % 100_000 == 0:
            print(f"  {count + 1:,} games, distinct FENs so far: {len(needed):,}")
    print(f"  distinct FENs needed: {len(needed):,}  (games with a parse issue: {bad:,})")
    return needed


def main() -> None:
    for p in (PARQUET, EVAL_ZST):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    needed = build_needed_fens()
    found: dict[str, int] = {}

    print(f"streaming {EVAL_ZST.name} once (on-the-fly decompress; nothing written) ...")
    dctx = zstd.ZstdDecompressor()
    n_records = 0
    with open(EVAL_ZST, "rb") as fh:
        text = io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8")
        for line in text:
            n_records += 1
            try:
                obj = json.loads(line)
                fen = obj["fen"]
            except Exception:
                continue
            if fen in needed and fen not in found:
                cp = record_cp_white(obj)
                if cp is not None:
                    found[fen] = cp
                    if len(found) == len(needed):
                        print("  found all needed FENs; stopping early")
                        break
            if n_records % 40_000_000 == 0:
                print(f"  scanned {n_records:,} records, "
                      f"found {len(found):,}/{len(needed):,} "
                      f"[{time.time() - t0:.0f}s]")
            if n_records % CHECKPOINT_EVERY == 0 and found:
                _fens = list(found.keys())
                _cps = np.fromiter((found[f] for f in _fens), dtype=np.int32,
                                   count=len(_fens))
                pd.DataFrame({"fen": _fens, "cp_white": _cps}).to_parquet(
                    CHECKPOINT_PARQUET, index=False)
                print(f"    checkpoint: {len(found):,} FENs flushed to "
                      f"{CHECKPOINT_PARQUET.name}")
        bytes_read = fh.tell()

    fens = list(found.keys())
    cps = np.fromiter((found[f] for f in fens), dtype=np.int32, count=len(fens))
    out = pd.DataFrame({"fen": fens, "cp_white": cps})
    out.to_parquet(LOOKUP_PARQUET, index=False)
    if CHECKPOINT_PARQUET.exists():
        CHECKPOINT_PARQUET.unlink()

    summary = {
        "max_plies": MAX_PLIES,
        "mate_cp": MATE_CP,
        "distinct_fens_needed": int(len(needed)),
        "distinct_fens_found": int(len(found)),
        "coverage_fraction": round(len(found) / len(needed), 5) if needed else 0.0,
        "eval_records_scanned": int(n_records),
        "compressed_bytes_read": int(bytes_read),
        "eval_perspective": "White (sign flipped when Black to move); mate -> +/-10000 cp",
        "elapsed_seconds": round(time.time() - t0, 1),
        "lookup_path": str(LOOKUP_PARQUET),
    }
    with open(LOOKUP_SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== build_eval_lookup: DONE ===")
    print(f"  needed / found FENs : {len(needed):,} / {len(found):,} "
          f"({summary['coverage_fraction']:.3f})")
    print(f"  records scanned     : {n_records:,}")
    print(f"  wrote               : {LOOKUP_PARQUET.name}  ({len(out):,} rows)")
    print(f"  elapsed             : {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
