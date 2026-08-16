"""Predict a winner from an opening using a persisted per-N model.

Encodes the opening with the saved vocabulary exactly as at train time and
returns P(White wins). Usable as a library (load_model / predict_winner) or
from the command line:

    python predict_with_saved_model.py --n 10 --moves "e4 c5 Nf3 d6 d4 cxd4"
"""

from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
MODELS_DIR = ART / "models"
VOCAB_PATH = ART / "bag_of_moves_vocab.json"


def _load_vocab() -> dict:
    """Load the feature vocabulary and per-column ply index used at train time."""
    with open(VOCAB_PATH, encoding="utf-8") as fh:
        blob = json.load(fh)
    blob["index"] = {tok: j for j, tok in enumerate(blob["vocab"])}
    blob["feature_ply"] = np.array(blob["feature_ply"], dtype=np.int16)
    return blob


def load_model(n: int):
    """Load the persisted logistic-regression model trained on the first N plies."""
    path = MODELS_DIR / f"logreg_N{n}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model for N={n} at {path}. "
            "Run train_and_evaluate_by_n.py first (which trains and saves them)."
        )
    return joblib.load(path)


def encode_opening(moves: list[str], n: int, vocab: dict) -> sp.csr_matrix:
    """Encode one opening as the feature vector the N-model expects.

    Mirrors build_bag_of_moves_features.py, restricted to the columns with
    ply <= N that the N-model was trained on.
    """
    keep_cols = np.where(vocab["feature_ply"] <= n)[0]
    local_of_global = {int(g): local for local, g in enumerate(keep_cols)}

    cols = []
    for ply, mv in enumerate(moves[:n], start=1):
        g = vocab["index"].get(f"{ply}:{mv}")
        if g is not None and g in local_of_global:
            cols.append(local_of_global[g])

    data = np.ones(len(cols), dtype=np.int8)
    indptr = np.array([0, len(cols)], dtype=np.int64)
    return sp.csr_matrix(
        (data, np.array(cols, dtype=np.int32), indptr), shape=(1, len(keep_cols))
    )


def predict_winner(model, n: int, moves: list[str], vocab: dict | None = None) -> float:
    """Return P(White wins) for an opening, using the saved N-model."""
    vocab = vocab or _load_vocab()
    x = encode_opening(moves, n, vocab)
    return float(model.predict_proba(x)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a winner from an opening using a saved H1 model.")
    parser.add_argument("--n", type=int, required=True, help="Which N-model to use (must have been trained).")
    parser.add_argument("--moves", type=str, required=True,
                        help='Opening in SAN, space-separated, e.g. "e4 c5 Nf3 d6".')
    args = parser.parse_args()

    moves = args.moves.split()
    vocab = _load_vocab()
    model = load_model(args.n)
    p_white = predict_winner(model, args.n, moves, vocab)

    print(f"opening (first {args.n} plies): {' '.join(moves[:args.n])}")
    print(f"P(White wins) = {p_white:.4f}")
    print(f"predicted winner: {'White' if p_white >= 0.5 else 'Black'}")


if __name__ == "__main__":
    main()
