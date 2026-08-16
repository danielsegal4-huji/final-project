"""Step 2 of the H1 pipeline: train a decision tree and boosted trees per
opening depth N.

Tests whether models that can represent move interactions reach a different
conclusion than the linear model. Reuses the step 1 features, labels, and fixed
train/test split verbatim, with the same N grid and metrics, so any curve
difference is due to the model alone.

Models: DecisionTreeClassifier (entropy, depth-capped) on sparse input, and
HistGradientBoostingClassifier on dense input - capped to the most frequent
MAX_BOOST_FEATURES tokens and a fixed training subsample for tractability
(the test set is always the full held-out population). Models are persisted
to artifacts/H1/models/ and reloaded on later runs.

Outputs: results/H1/tree_metrics_by_n.csv,
results/H1/tree_confusion_at_selected_n.json,
results/H1/tree_evaluation_summary.json.

Run:  python train_trees_by_n.py            # reuse saved models if present
      python train_trees_by_n.py --retrain  # force refit from scratch
"""

from __future__ import annotations

import sys
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
# Shared inputs from the first experiment; read-only.
LOGREG_ART = paths.ARTIFACTS

MATRIX_PATH = LOGREG_ART / "bag_of_moves_matrix.npz"
VOCAB_PATH = LOGREG_ART / "bag_of_moves_vocab.json"
LABELS_PATH = LOGREG_ART / "labels.npy"
SHARED_SPLIT_PATH = LOGREG_ART / "models" / "split_indices.npz"

ART = paths.ARTIFACTS
RES = paths.RESULTS
MODELS_DIR = ART / "models"
# Local copy of the split actually used, for self-contained reproducibility.
SPLIT_COPY_PATH = MODELS_DIR / "split_indices_used.npz"

METRICS_CSV = RES / "tree_metrics_by_n.csv"
CONFUSION_JSON = RES / "tree_confusion_at_selected_n.json"
SUMMARY_JSON = RES / "tree_evaluation_summary.json"

# --------------------------------------------------------------------------- #
# Configuration (kept identical to the logistic-regression run where relevant)
# --------------------------------------------------------------------------- #
N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50, 60]

CONFUSION_N = 10

SINGLE_TREE_KWARGS = dict(
    criterion="entropy",
    max_depth=12,
    min_samples_leaf=50,
    random_state=42,
)

# Settings chosen after profiling fit time and memory on this machine
# (31 GB RAM / 8 cores) - see profile_boosted_fit_time.py.
BOOSTED_KWARGS = dict(
    learning_rate=0.15,
    max_iter=200,
    max_depth=None,          # leaf-wise growth controlled by max_leaf_nodes
    max_leaf_nodes=31,
    max_bins=63,             # ample for 0/1 features
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42,
)

# Fixed training subsample for the boosted model only (the single tree trains
# on all rows; the test set is always the full held-out population). With 143k
# test games the Wilson CI is ~+/-0.003, so this does not affect conclusions.
BOOST_TRAIN_SUBSAMPLE = 150_000
BOOST_SUBSAMPLE_SEED = 42

BOOST_DTYPE = np.float32     # halves dense-array memory; features are 0/1

# Feature cap for the dense boosted input: most frequent tokens kept.
MAX_BOOST_FEATURES = 1200


def single_tree_path(n: int) -> Path:
    return MODELS_DIR / f"single_tree_N{n}.joblib"


def boosted_path(n: int) -> Path:
    return MODELS_DIR / f"boosted_N{n}.joblib"


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval (low, high) for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = (z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def evaluate(clf, X_tr, y_train, X_te, y_test) -> dict:
    """Return the metric dict for an already-fit model."""
    train_acc = accuracy_score(y_train, clf.predict(X_tr))
    proba_te = clf.predict_proba(X_te)[:, 1]
    pred_te = (proba_te >= 0.5).astype(int)
    test_acc = accuracy_score(y_test, pred_te)
    auc = roc_auc_score(y_test, proba_te)
    n_correct = int((pred_te == y_test).sum())
    ci_low, ci_high = wilson_ci(n_correct, len(y_test))
    return dict(
        train_accuracy=round(train_acc, 5),
        test_accuracy=round(test_acc, 5),
        acc_ci_low=round(ci_low, 5),
        acc_ci_high=round(ci_high, 5),
        auc=round(auc, 5),
        _pred_te=pred_te,   # not written to the CSV; used for the confusion matrix
    )


def main(retrain: bool = False) -> None:
    for pth in (MATRIX_PATH, VOCAB_PATH, LABELS_PATH, SHARED_SPLIT_PATH):
        if not pth.exists():
            raise FileNotFoundError(
                f"Missing {pth}. Run the step 1 pipeline first (build features "
                f"+ train_and_evaluate_by_n.py) so the shared features and "
                f"split exist."
            )
    RES.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Loading shared features from step 1 ...")
    X = sp.load_npz(MATRIX_PATH).tocsc()          # CSC for fast column slicing
    y = np.load(LABELS_PATH)
    with open(VOCAB_PATH, encoding="utf-8") as fh:
        vocab_blob = json.load(fh)
    feature_ply = np.array(vocab_blob["feature_ply"], dtype=np.int16)
    max_n = int(vocab_blob["max_n"])
    # Games per token; used to pick the most frequent tokens under the cap.
    col_freq = np.asarray((X != 0).sum(axis=0)).ravel()
    print(f"  X shape: {X.shape}, positives (White wins): {y.mean():.4f}")

    grid = [n for n in N_GRID if n <= max_n]
    if grid != N_GRID:
        print(f"  note: N grid trimmed to matrix depth {max_n}: {grid}")

    saved = np.load(SHARED_SPLIT_PATH)
    train_idx, test_idx = saved["train_idx"], saved["test_idx"]
    np.savez(SPLIT_COPY_PATH, train_idx=train_idx, test_idx=test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"  reused shared split: train {len(train_idx):,}  test {len(test_idx):,}")

    # Subsample positions selected once and reused for every N.
    if BOOST_TRAIN_SUBSAMPLE is not None and BOOST_TRAIN_SUBSAMPLE < len(train_idx):
        rng = np.random.default_rng(BOOST_SUBSAMPLE_SEED)
        boost_pos = np.sort(
            rng.choice(len(train_idx), size=BOOST_TRAIN_SUBSAMPLE, replace=False)
        )
        print(f"  boosted trains on a fixed subsample of {len(boost_pos):,} "
              f"training rows (test set stays full {len(test_idx):,})")
    else:
        boost_pos = np.arange(len(train_idx))
        print(f"  boosted trains on ALL {len(boost_pos):,} training rows")
    y_train_boost = y_train[boost_pos]

    majority_label = int(round(y_train.mean()))
    baseline_acc = accuracy_score(y_test, np.full_like(y_test, majority_label))
    print(f"  majority-class baseline (always predict "
          f"{'White' if majority_label else 'Black'}): {baseline_acc:.4f}")

    rows = []
    confusion_payload = {"n_moves": CONFUSION_N,
                         "labels": ["White (1)", "Black (0)"],
                         "note": "rows = true class, cols = predicted class, order [White, Black]",
                         "matrices": {}}
    counters = {"single_tree": {"trained": 0, "reused": 0},
                "boosted": {"trained": 0, "reused": 0}}

    for n in grid:
        cols = np.where(feature_ply <= n)[0]
        n_feats_full = len(cols)

        # Single decision tree (sparse input).
        X_n = X[:, cols].tocsr()
        X_tr, X_te = X_n[train_idx], X_n[test_idx]

        st_path = single_tree_path(n)
        if st_path.exists() and not retrain:
            st_clf = joblib.load(st_path)
            counters["single_tree"]["reused"] += 1
            st_status = "loaded"
        else:
            st_clf = DecisionTreeClassifier(**SINGLE_TREE_KWARGS)
            st_clf.fit(X_tr, y_train)
            joblib.dump(st_clf, st_path)
            counters["single_tree"]["trained"] += 1
            st_status = "trained"
        st = evaluate(st_clf, X_tr, y_train, X_te, y_test)

        # Boosted trees (dense input, capped to the most frequent tokens).
        if n_feats_full > MAX_BOOST_FEATURES:
            order = np.argsort(col_freq[cols])[::-1]
            keep = np.sort(cols[order[:MAX_BOOST_FEATURES]])
            capped = True
        else:
            keep = cols
            capped = False
        n_feats_boost = len(keep)

        Xk = X[:, keep].tocsr()
        # Densify only the sliced sub-matrix; train uses the subsample, test is full.
        Xk_tr = Xk[train_idx][boost_pos].toarray().astype(BOOST_DTYPE)
        Xk_te = Xk[test_idx].toarray().astype(BOOST_DTYPE)

        b_path = boosted_path(n)
        if b_path.exists() and not retrain:
            b_clf = joblib.load(b_path)
            counters["boosted"]["reused"] += 1
            b_status = "loaded"
        else:
            b_clf = HistGradientBoostingClassifier(**BOOSTED_KWARGS)
            b_clf.fit(Xk_tr, y_train_boost)
            joblib.dump(b_clf, b_path)
            counters["boosted"]["trained"] += 1
            b_status = "trained"
        # Train accuracy is measured on the boosted model's own training rows.
        bt = evaluate(b_clf, Xk_tr, y_train_boost, Xk_te, y_test)
        del Xk_tr, Xk_te

        for model_name, m, nf, cap in (
            ("single_tree", st, n_feats_full, False),
            ("boosted", bt, n_feats_boost, capped),
        ):
            rows.append(dict(
                model=model_name,
                n_moves=n,
                n_features=nf,
                feature_capped=cap,
                train_accuracy=m["train_accuracy"],
                test_accuracy=m["test_accuracy"],
                acc_ci_low=m["acc_ci_low"],
                acc_ci_high=m["acc_ci_high"],
                auc=m["auc"],
                baseline_accuracy=round(baseline_acc, 5),
                lift_over_baseline=round(m["test_accuracy"] - baseline_acc, 5),
            ))

        print(
            f"  N={n:>2}  "
            f"tree[{st_status}] test={st['test_accuracy']:.4f} AUC={st['auc']:.4f} | "
            f"boost[{b_status}] feats={n_feats_boost}{'*' if capped else ''} "
            f"test={bt['test_accuracy']:.4f} AUC={bt['auc']:.4f}"
        )

        if n == CONFUSION_N:
            for model_name, m in (("single_tree", st), ("boosted", bt)):
                cm = confusion_matrix(y_test, m["_pred_te"], labels=[1, 0])
                confusion_payload["matrices"][model_name] = cm.tolist()

    header = [k for k in rows[0].keys()]
    with open(METRICS_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in header) + "\n")

    with open(CONFUSION_JSON, "w", encoding="utf-8") as fh:
        json.dump(confusion_payload, fh, indent=2)

    # Per model: best test accuracy and first N within 0.5% of it.
    def best_and_knee(model_name: str):
        mr = [r for r in rows if r["model"] == model_name]
        best = max(r["test_accuracy"] for r in mr)
        knee = next(r["n_moves"] for r in mr if r["test_accuracy"] >= best - 0.005)
        return best, knee

    st_best, st_knee = best_and_knee("single_tree")
    bt_best, bt_knee = best_and_knee("boosted")

    summary = {
        "experiment": "H1 second approach: decision-tree & boosted-tree models",
        "compares_against": "step 1 (logistic regression)",
        "n_games_total": int(X.shape[0]),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "white_win_rate": float(y.mean()),
        "majority_baseline_accuracy": round(float(baseline_acc), 5),
        "shared_split_from": str(SHARED_SPLIT_PATH),
        "n_grid": grid,
        "single_tree": {
            "model": "DecisionTreeClassifier(" + ", ".join(f"{k}={v}" for k, v in SINGLE_TREE_KWARGS.items()) + ")",
            "best_test_accuracy": round(float(st_best), 5),
            "knee_n_within_0.5pct_of_best": int(st_knee),
            **counters["single_tree"],
        },
        "boosted": {
            "model": "HistGradientBoostingClassifier(" + ", ".join(f"{k}={v}" for k, v in BOOSTED_KWARGS.items()) + ")",
            "max_boost_features": MAX_BOOST_FEATURES,
            "train_subsample_rows": int(len(boost_pos)),
            "train_subsample_note": (
                "boosted model trained on a fixed random subsample of the training "
                "rows for tractability; TEST set is the full held-out population, "
                "so metrics are exact. See BOOST_TRAIN_SUBSAMPLE in the script."
            ),
            "input_dtype": str(np.dtype(BOOST_DTYPE)),
            "best_test_accuracy": round(float(bt_best), 5),
            "knee_n_within_0.5pct_of_best": int(bt_knee),
            **counters["boosted"],
        },
        "encoding": "position-aware bag-of-moves (token = ply:move), same as logreg run",
        "models_dir": str(MODELS_DIR),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== train_trees_by_n: DONE ===")
    print(f"  baseline (always majority) : {baseline_acc:.4f}")
    print(f"  single tree  best test acc : {st_best:.4f}  (knee N={st_knee})")
    print(f"  boosted      best test acc : {bt_best:.4f}  (knee N={bt_knee})")
    print(f"  models saved in            : {MODELS_DIR}")
    print(f"  metrics table              : {METRICS_CSV}")
    print(f"  elapsed                    : {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force refitting every model from scratch, ignoring saved ones.",
    )
    args = parser.parse_args()
    main(retrain=args.retrain)
