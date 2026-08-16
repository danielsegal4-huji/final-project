"""Step 2 of the H1 third approach: build per-ply engine-evaluation features.

For each game, the feature vector is the White-perspective centipawn eval after
each of the first MAX_PLIES half-moves, read from the persisted lookup. Games
are processed in the same order as h1_labeled_move_tokens.parquet, so the
matrix aligns row-for-row with labels.npy and the shared train/test split.

Missing evals are carry-forward imputed (0 before first coverage) and a
covered[g, k] mask records which plies were really present, so the training
step can also restrict to fully-covered games.

Outputs: artifacts/H1/eval_features.npz (eval_cp, covered, max_plies),
artifacts/H1/eval_features_summary.json.

Run:  python -u build_eval_features.py
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
PARQUET = paths.TOKENS_PARQUET
ART = paths.ARTIFACTS
LOOKUP_PARQUET = ART / "eval_lookup.parquet"

FEATURES_NPZ = ART / "eval_features.npz"
FEATURES_SUMMARY = ART / "eval_features_summary.json"

MAX_PLIES = 14   # must be <= the depth used in build_eval_lookup.py


def clean_san(san: str) -> str:
    return san.rstrip("?!")


def truncated_fen(board: chess.Board) -> str:
    return " ".join(board.fen().split(" ")[:4])


def main() -> None:
    for p in (PARQUET, LOOKUP_PARQUET):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run build_eval_lookup.py first." )
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("loading eval lookup ...")
    lk = pd.read_parquet(LOOKUP_PARQUET)
    lookup: dict[str, int] = dict(zip(lk["fen"].to_numpy(), lk["cp_white"].to_numpy()))
    print(f"  lookup entries: {len(lookup):,}")

    df = pd.read_parquet(PARQUET, columns=["moves"])
    n = len(df)
    moves_col = df["moves"].to_numpy()
    print(f"building eval features for {n:,} games, {MAX_PLIES} plies ...")

    eval_cp = np.zeros((n, MAX_PLIES), dtype=np.float32)
    covered = np.zeros((n, MAX_PLIES), dtype=np.uint8)

    for g, moves in enumerate(moves_col):
        board = chess.Board()
        last_known = 0.0
        for k in range(MAX_PLIES):
            if k < len(moves):
                try:
                    board.push_san(clean_san(moves[k]))
                    fen = truncated_fen(board)
                    cp = lookup.get(fen)
                except Exception:
                    cp = None
                    fen = None
            else:
                cp = None
            if cp is not None:
                last_known = float(cp)
                covered[g, k] = 1
            eval_cp[g, k] = last_known
        if (g + 1) % 100_000 == 0:
            print(f"  {g + 1:,} games processed [{time.time() - t0:.0f}s]")

    np.savez(FEATURES_NPZ, eval_cp=eval_cp, covered=covered,
             max_plies=np.int32(MAX_PLIES))

    per_ply_cov = covered.mean(axis=0).round(5).tolist()
    summary = {
        "n_games": int(n),
        "max_plies": MAX_PLIES,
        "per_ply_coverage_full_population": per_ply_cov,
        "coverage_plies_1_10": round(float(covered[:, :10].mean()), 5),
        "coverage_plies_1_12": round(float(covered[:, :12].mean()), 5),
        "imputation": "carry-forward last covered eval; 0 (equal) before first coverage",
        "eval_perspective": "White; centipawns; mate -> +/-10000 (from lookup)",
        "features_path": str(FEATURES_NPZ),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(FEATURES_SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== build_eval_features: DONE ===")
    print(f"  matrix shape        : {eval_cp.shape}")
    print(f"  coverage plies 1-10 : {summary['coverage_plies_1_10']:.3f}")
    print(f"  coverage plies 1-12 : {summary['coverage_plies_1_12']:.3f}")
    print(f"  wrote               : {FEATURES_NPZ.name}")
    print(f"  elapsed             : {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
