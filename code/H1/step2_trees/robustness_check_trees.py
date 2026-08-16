"""Check that the flat tree curves are not an artifact of pruning or caps.

Refits a much looser single tree (depth 30, min_samples_leaf 5, all training
rows) and a larger boosted configuration (4000 features / 200k rows; larger
sizes exceeded this machine's 31 GB RAM) at representative N values, and
reports test accuracy / AUC on the same held-out split. If these loosened
models also stay near the baseline, the flatness is a property of the data,
not of the production settings. Nothing is persisted.

Run:  python -u robustness_check_trees.py
"""

from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
LOGREG_ART = paths.ARTIFACTS
MATRIX_PATH = LOGREG_ART / "bag_of_moves_matrix.npz"
VOCAB_PATH = LOGREG_ART / "bag_of_moves_vocab.json"
LABELS_PATH = LOGREG_ART / "labels.npy"
SPLIT_PATH = LOGREG_ART / "models" / "split_indices.npz"

# Depth where logreg clearly pulls ahead (0.622) while the trees sat at baseline.
N_TO_CHECK = [40]

# Far looser than the production tree (depth 12 / leaf 50); max_depth=None took
# >10 min on 573k rows and only memorizes, so depth 30 is the practical bound.
DEEP_TREE_KWARGS = dict(criterion="entropy", max_depth=30,
                        min_samples_leaf=5, random_state=42)

# Larger cap and subsample than production (1200 / 150k); 8000/300k thrashed.
BIG_BOOST_FEATURES = 4000
BIG_BOOST_ROWS = 200_000
BIG_BOOST_KWARGS = dict(learning_rate=0.15, max_iter=300, max_leaf_nodes=63,
                        max_bins=127, l2_regularization=1.0, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=15,
                        random_state=42)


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
    baseline = accuracy_score(y_te, np.full_like(y_te, int(round(y_tr.mean()))))
    print(f"train {len(train_idx):,}  test {len(test_idx):,}  baseline={baseline:.4f}")

    rng = np.random.default_rng(42)
    boost_pos = np.sort(rng.choice(len(train_idx),
                                   size=min(BIG_BOOST_ROWS, len(train_idx)),
                                   replace=False))
    y_tr_boost = y_tr[boost_pos]

    for n in N_TO_CHECK:
        cols = np.where(feature_ply <= n)[0]
        print(f"\n=== N={n}  (full feature count = {len(cols)}) ===")

        # Deep single tree, sparse input, all training rows.
        Xn = X[:, cols].tocsr()
        t0 = time.time()
        tree = DecisionTreeClassifier(**DEEP_TREE_KWARGS)
        tree.fit(Xn[train_idx], y_tr)
        p_tr = tree.predict(Xn[train_idx])
        proba = tree.predict_proba(Xn[test_idx])[:, 1]
        acc = accuracy_score(y_te, (proba >= 0.5).astype(int))
        auc = roc_auc_score(y_te, proba)
        print(f"  [deep single tree]  depth={tree.get_depth()} leaves={tree.get_n_leaves()}  "
              f"train_acc={accuracy_score(y_tr, p_tr):.4f}  test_acc={acc:.4f}  "
              f"AUC={auc:.4f}  ({time.time()-t0:.0f}s)")

        # Boosted with the larger cap and subsample.
        if len(cols) > BIG_BOOST_FEATURES:
            order = np.argsort(col_freq[cols])[::-1]
            keep = np.sort(cols[order[:BIG_BOOST_FEATURES]])
        else:
            keep = cols
        Xk = X[:, keep].tocsr()
        Xk_tr = Xk[train_idx][boost_pos].toarray().astype(np.float32)
        Xk_te = Xk[test_idx].toarray().astype(np.float32)
        t1 = time.time()
        boost = HistGradientBoostingClassifier(**BIG_BOOST_KWARGS)
        boost.fit(Xk_tr, y_tr_boost)
        proba_b = boost.predict_proba(Xk_te)[:, 1]
        acc_b = accuracy_score(y_te, (proba_b >= 0.5).astype(int))
        auc_b = roc_auc_score(y_te, proba_b)
        print(f"  [big boosted]  feats={len(keep)} rows={len(boost_pos)} "
              f"n_iter={boost.n_iter_}  test_acc={acc_b:.4f}  AUC={auc_b:.4f}  "
              f"({time.time()-t1:.0f}s)")
        del Xk_tr, Xk_te

    print("\nInterpretation: if these loosened models are still ~baseline, the "
          "flat tree curve is REAL, not an artifact of pruning/caps.")


if __name__ == "__main__":
    main()
