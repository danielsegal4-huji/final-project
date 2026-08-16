"""Time boosted-tree fits to right-size the configuration in train_trees_by_n.py.

For each (N, config) candidate, prints densify time, fit time, and test
accuracy/AUC on the shared held-out split. Nothing is persisted.

Run:  python -u profile_boosted_fit_time.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import json
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
LOGREG_ART = paths.ARTIFACTS
MATRIX_PATH = LOGREG_ART / "bag_of_moves_matrix.npz"
VOCAB_PATH = LOGREG_ART / "bag_of_moves_vocab.json"
LABELS_PATH = LOGREG_ART / "labels.npy"
SPLIT_PATH = LOGREG_ART / "models" / "split_indices.npz"

# float32 input and low max_bins keep memory in check on this machine
# (31 GB RAM; float64 with a 4000-feature cap ballooned to ~23 GB and thrashed).
CONFIGS = {
    "lean": dict(learning_rate=0.15, max_iter=150, max_leaf_nodes=31,
                 max_bins=63, l2_regularization=1.0, early_stopping=False,
                 random_state=42),
    "lean_es": dict(learning_rate=0.15, max_iter=200, max_leaf_nodes=31,
                    max_bins=63, l2_regularization=1.0, early_stopping=True,
                    validation_fraction=0.1, n_iter_no_change=10,
                    random_state=42),
}

N_TO_PROFILE = [10, 40]
MAX_FEATURES = 1200


def main() -> None:
    X = sp.load_npz(MATRIX_PATH).tocsc()
    y = np.load(LABELS_PATH)
    with open(VOCAB_PATH, encoding="utf-8") as fh:
        blob = json.load(fh)
    feature_ply = np.array(blob["feature_ply"], dtype=np.int16)
    col_freq = np.asarray((X != 0).sum(axis=0)).ravel()
    s = np.load(SPLIT_PATH)
    train_idx, test_idx = s["train_idx"], s["test_idx"]
    y_tr, y_te = y[train_idx], y[test_idx]
    print(f"train {len(train_idx):,}  test {len(test_idx):,}")

    for n in N_TO_PROFILE:
        cols = np.where(feature_ply <= n)[0]
        if len(cols) > MAX_FEATURES:
            order = np.argsort(col_freq[cols])[::-1]
            cols = np.sort(cols[order[:MAX_FEATURES]])
        t0 = time.time()
        Xtr = X[:, cols][train_idx].toarray().astype(np.float32)
        Xte = X[:, cols][test_idx].toarray().astype(np.float32)
        dt_dense = time.time() - t0
        print(f"\nN={n}  feats={len(cols)}  densify={dt_dense:.1f}s  "
              f"train array {Xtr.shape} ~{Xtr.nbytes/1e9:.2f} GB")
        for name, kw in CONFIGS.items():
            t1 = time.time()
            clf = HistGradientBoostingClassifier(**kw)
            clf.fit(Xtr, y_tr)
            dt_fit = time.time() - t1
            p = clf.predict_proba(Xte)[:, 1]
            acc = accuracy_score(y_te, (p >= 0.5).astype(int))
            auc = roc_auc_score(y_te, p)
            print(f"    [{name:>7}] fit={dt_fit:6.1f}s  "
                  f"n_iter={clf.n_iter_:>3}  test_acc={acc:.4f}  AUC={auc:.4f}")


if __name__ == "__main__":
    main()
