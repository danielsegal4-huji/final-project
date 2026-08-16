"""Step 2 of the H1 pipeline: encode each game's opening as a sparse feature
vector.

Each feature is a (ply, move) token such as "1:e4" or "5:Nf3", so the same
move at a different ply is a different feature. The matrix is built once over
the first MAX_N plies; a parallel feature_ply array records each column's ply
so the training step can obtain the "first N plies" matrix as a column slice.

Outputs (artifacts/H1/): bag_of_moves_matrix.npz (CSR, games x features),
bag_of_moves_vocab.json (tokens + feature_ply), labels.npy, rating_gap.npy,
feature_build_summary.json.

Run:  python build_bag_of_moves_features.py
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
TOKENS_PATH = paths.TOKENS_PARQUET
ART = paths.ARTIFACTS

MATRIX_PATH = ART / "bag_of_moves_matrix.npz"
VOCAB_PATH = ART / "bag_of_moves_vocab.json"
LABELS_PATH = ART / "labels.npy"
GAP_PATH = ART / "rating_gap.npy"
SUMMARY_PATH = ART / "feature_build_summary.json"

# Deepest opening length encoded; training can slice any N in [1, MAX_N].
MAX_N = 60

# Tokens seen in fewer games than this are dropped (rare-token pruning).
MIN_TOKEN_COUNT = 20


def build() -> None:
    if not TOKENS_PATH.exists():
        raise FileNotFoundError(
            f"Token table not found at {TOKENS_PATH}. "
            "Run build_labeled_move_tokens.py first."
        )

    t0 = time.time()
    print(f"Loading token table: {TOKENS_PATH}")
    df = pd.read_parquet(TOKENS_PATH, columns=["white_win", "rating_gap", "moves"])
    n_games = len(df)
    print(f"  games: {n_games:,}")

    labels = df["white_win"].to_numpy(dtype=np.int8)
    gaps = df["rating_gap"].to_numpy(dtype=np.int16)

    # Pass 1: count tokens, prune rare ones, assign stable column indices.
    print("Pass 1/2: counting position-aware tokens ...")
    token_counts: dict[str, int] = {}
    move_lists = df["moves"].to_list()
    for moves in move_lists:
        upto = moves[:MAX_N]
        for ply, mv in enumerate(upto, start=1):
            tok = f"{ply}:{mv}"
            token_counts[tok] = token_counts.get(tok, 0) + 1

    # Deterministic column order: by ply, then move.
    kept_tokens = [t for t, c in token_counts.items() if c >= MIN_TOKEN_COUNT]

    def _sort_key(tok: str):
        ply_str, mv = tok.split(":", 1)
        return (int(ply_str), mv)

    kept_tokens.sort(key=_sort_key)
    vocab_index = {tok: j for j, tok in enumerate(kept_tokens)}
    feature_ply = np.array([_sort_key(t)[0] for t in kept_tokens], dtype=np.int16)
    n_features = len(kept_tokens)
    print(f"  distinct tokens seen : {len(token_counts):,}")
    print(f"  kept (count >= {MIN_TOKEN_COUNT}) : {n_features:,}")

    # Pass 2: build the CSR matrix (one 0/1 entry per ply per game).
    print("Pass 2/2: building sparse feature matrix ...")
    indptr = [0]
    indices: list[int] = []
    for moves in move_lists:
        upto = moves[:MAX_N]
        row_cols = []
        for ply, mv in enumerate(upto, start=1):
            j = vocab_index.get(f"{ply}:{mv}")
            if j is not None:
                row_cols.append(j)
        indices.extend(row_cols)
        indptr.append(len(indices))

    data = np.ones(len(indices), dtype=np.int8)
    X = sp.csr_matrix(
        (data, np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
        shape=(n_games, n_features),
    )

    ART.mkdir(parents=True, exist_ok=True)
    sp.save_npz(MATRIX_PATH, X)
    np.save(LABELS_PATH, labels)
    np.save(GAP_PATH, gaps)
    with open(VOCAB_PATH, "w", encoding="utf-8") as fh:
        json.dump(
            {"vocab": kept_tokens, "feature_ply": feature_ply.tolist(), "max_n": MAX_N},
            fh,
        )

    density = X.nnz / (X.shape[0] * X.shape[1]) if n_features else 0.0
    summary = {
        "n_games": int(n_games),
        "n_features": int(n_features),
        "max_n_plies": MAX_N,
        "min_token_count": MIN_TOKEN_COUNT,
        "nnz": int(X.nnz),
        "density": density,
        "white_win_rate": float(labels.mean()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== build_bag_of_moves_features: DONE ===")
    for k, v in summary.items():
        print(f"  {k:20s}: {v}")
    print(f"\nMatrix : {MATRIX_PATH}")
    print(f"Vocab  : {VOCAB_PATH}")
    print(f"Labels : {LABELS_PATH}")


if __name__ == "__main__":
    build()
