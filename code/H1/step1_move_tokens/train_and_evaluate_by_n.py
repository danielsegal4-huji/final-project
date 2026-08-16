"""Step 3 of the H1 pipeline: train one logistic regression per opening depth N.

For each N in N_GRID, slices the bag-of-moves matrix to columns with ply <= N
and fits LogisticRegression on a single fixed train/test split shared by every
N (and by the other approaches). Reports test accuracy with a 95% Wilson CI,
AUC, train accuracy, and the majority-class baseline. Models and the split are
persisted to artifacts/H1/models/ and reloaded on later runs instead of
refitting.

Outputs: results/H1/metrics_by_n.csv, results/H1/confusion_at_selected_n.json,
results/H1/evaluation_summary.json.

Run:  python train_and_evaluate_by_n.py            # reuse saved models if present
      python train_and_evaluate_by_n.py --retrain  # force refit from scratch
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
RES = paths.RESULTS

MATRIX_PATH = ART / "bag_of_moves_matrix.npz"
VOCAB_PATH = ART / "bag_of_moves_vocab.json"
LABELS_PATH = ART / "labels.npy"

MODELS_DIR = ART / "models"                 # persisted per-N models + split
SPLIT_PATH = MODELS_DIR / "split_indices.npz"

METRICS_CSV = RES / "metrics_by_n.csv"
CONFUSION_JSON = RES / "confusion_at_selected_n.json"
SUMMARY_JSON = RES / "evaluation_summary.json"


def model_path(n: int) -> Path:
    """Path of the persisted logistic-regression model trained on the first N plies."""
    return MODELS_DIR / f"logreg_N{n}.joblib"

# Dense at low N where an early rise would show, sparser later; max 60 plies.
N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 30, 40, 50, 60]

# N at which a full confusion matrix is dumped.
CONFUSION_N = 10

TEST_FRACTION = 0.20
RANDOM_STATE = 42

LOGREG_KWARGS = dict(solver="liblinear", C=1.0, max_iter=1000)


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval (low, high) for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = (z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main(retrain: bool = False) -> None:
    for pth in (MATRIX_PATH, VOCAB_PATH, LABELS_PATH):
        if not pth.exists():
            raise FileNotFoundError(
                f"Missing {pth}. Run build_bag_of_moves_features.py first."
            )
    RES.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Loading features ...")
    X = sp.load_npz(MATRIX_PATH).tocsc()   # CSC for fast column slicing
    y = np.load(LABELS_PATH)
    with open(VOCAB_PATH, encoding="utf-8") as fh:
        vocab_blob = json.load(fh)
    feature_ply = np.array(vocab_blob["feature_ply"], dtype=np.int16)
    max_n = int(vocab_blob["max_n"])
    print(f"  X shape: {X.shape}, positives (White wins): {y.mean():.4f}")

    grid = [n for n in N_GRID if n <= max_n]
    if grid != N_GRID:
        print(f"  note: N grid trimmed to matrix depth {max_n}: {grid}")

    # Reuse the saved split so persisted models are evaluated on the same
    # held-out games; otherwise create it deterministically and save it.
    if SPLIT_PATH.exists() and not retrain:
        saved = np.load(SPLIT_PATH)
        train_idx, test_idx = saved["train_idx"], saved["test_idx"]
        print(f"  reused saved split from {SPLIT_PATH.name}")
    else:
        idx = np.arange(X.shape[0])
        train_idx, test_idx = train_test_split(
            idx, test_size=TEST_FRACTION, random_state=RANDOM_STATE, stratify=y
        )
        np.savez(SPLIT_PATH, train_idx=train_idx, test_idx=test_idx)
        print(f"  created split and saved to {SPLIT_PATH.name}")
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"  train: {len(train_idx):,}   test: {len(test_idx):,}")

    majority_label = int(round(y_train.mean()))
    baseline_acc = accuracy_score(y_test, np.full_like(y_test, majority_label))
    print(f"  majority-class baseline (always predict "
          f"{'White' if majority_label else 'Black'}): {baseline_acc:.4f}")

    rows = []
    confusion_payload = None
    n_trained = 0
    n_reused = 0
    for n in grid:
        cols = np.where(feature_ply <= n)[0]
        X_n = X[:, cols].tocsr()
        X_tr, X_te = X_n[train_idx], X_n[test_idx]

        mpath = model_path(n)
        if mpath.exists() and not retrain:
            clf = joblib.load(mpath)
            n_reused += 1
            status = "loaded"
        else:
            clf = LogisticRegression(**LOGREG_KWARGS)
            clf.fit(X_tr, y_train)
            joblib.dump(clf, mpath)
            n_trained += 1
            status = "trained"

        train_acc = accuracy_score(y_train, clf.predict(X_tr))
        proba_te = clf.predict_proba(X_te)[:, 1]
        pred_te = (proba_te >= 0.5).astype(int)
        test_acc = accuracy_score(y_test, pred_te)
        auc = roc_auc_score(y_test, proba_te)
        n_correct = int((pred_te == y_test).sum())
        ci_low, ci_high = wilson_ci(n_correct, len(y_test))

        rows.append(
            dict(
                n_moves=n,
                n_features=len(cols),
                train_accuracy=round(train_acc, 5),
                test_accuracy=round(test_acc, 5),
                acc_ci_low=round(ci_low, 5),
                acc_ci_high=round(ci_high, 5),
                auc=round(auc, 5),
                baseline_accuracy=round(baseline_acc, 5),
                lift_over_baseline=round(test_acc - baseline_acc, 5),
            )
        )
        print(
            f"  N={n:>2}  feats={len(cols):>6}  [{status}]  "
            f"train={train_acc:.4f}  test={test_acc:.4f}  "
            f"[{ci_low:.4f},{ci_high:.4f}]  AUC={auc:.4f}"
        )

        if n == CONFUSION_N:
            cm = confusion_matrix(y_test, pred_te, labels=[1, 0])
            confusion_payload = {
                "n_moves": n,
                "labels": ["White (1)", "Black (0)"],
                "matrix": cm.tolist(),
                "note": "rows = true class, cols = predicted class, order [White, Black]",
            }

    header = list(rows[0].keys())
    with open(METRICS_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in header) + "\n")

    if confusion_payload is not None:
        with open(CONFUSION_JSON, "w", encoding="utf-8") as fh:
            json.dump(confusion_payload, fh, indent=2)

    # First N reaching within 0.5% of the best test accuracy.
    best_acc = max(r["test_accuracy"] for r in rows)
    knee_n = next(r["n_moves"] for r in rows if r["test_accuracy"] >= best_acc - 0.005)

    summary = {
        "n_games_total": int(X.shape[0]),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_fraction": TEST_FRACTION,
        "random_state": RANDOM_STATE,
        "white_win_rate": float(y.mean()),
        "majority_baseline_accuracy": round(float(baseline_acc), 5),
        "best_test_accuracy": round(float(best_acc), 5),
        "knee_n_within_0.5pct_of_best": int(knee_n),
        "n_grid": grid,
        "model": "LogisticRegression(" + ", ".join(f"{k}={v}" for k, v in LOGREG_KWARGS.items()) + ")",
        "encoding": "position-aware bag-of-moves (token = ply:move)",
        "models_trained_this_run": n_trained,
        "models_reused_this_run": n_reused,
        "models_dir": str(MODELS_DIR),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== train_and_evaluate_by_n: DONE ===")
    print(f"  baseline (always majority): {baseline_acc:.4f}")
    print(f"  best test accuracy        : {best_acc:.4f}")
    print(f"  knee (within 0.5% of best): N = {knee_n}")
    print(f"  models trained / reused   : {n_trained} / {n_reused}")
    print(f"  models saved in           : {MODELS_DIR}")
    print(f"  metrics table             : {METRICS_CSV}")
    print(f"  elapsed                   : {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force refitting every model from scratch, ignoring saved ones.",
    )
    args = parser.parse_args()
    main(retrain=args.retrain)
