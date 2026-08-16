"""Step 3 of the H1 third approach: train winner classifiers on the eval
features per opening depth N.

Fits logistic regression (standardized input) and gradient-boosted trees on the
per-ply eval sequence, using the same train/test split and metrics as the
token-based approaches so the curves are directly comparable. Each N runs in
two variants: "impute" (all games, carry-forward-imputed evals) and "covered"
(only games whose first N plies were all present in the eval file), to verify
the imputation does not drive the result. Models are persisted to
artifacts/H1/models/ and reloaded on later runs.

Outputs: results/H1/eval_metrics_by_n.csv,
results/H1/eval_evaluation_summary.json.

Run:  python -u train_eval_by_n.py
      python -u train_eval_by_n.py --retrain
"""

from __future__ import annotations

import sys
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
RES = paths.RESULTS
LOGREG_ART = paths.ARTIFACTS

FEATURES_NPZ = ART / "eval_features.npz"
LABELS_PATH = LOGREG_ART / "labels.npy"
SHARED_SPLIT = LOGREG_ART / "models" / "split_indices.npz"

MODELS_DIR = ART / "models"
SPLIT_COPY = MODELS_DIR / "split_indices_used.npz"
METRICS_CSV = RES / "eval_metrics_by_n.csv"
SUMMARY_JSON = RES / "eval_evaluation_summary.json"

N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14]
TEST_FRACTION = 0.20
RANDOM_STATE = 42

# Standardizing matters: centipawn magnitudes vary a lot and mate = +/-10000.
LOGREG_KWARGS = dict(solver="liblinear", C=1.0, max_iter=1000)
BOOSTED_KWARGS = dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=31,
                      l2_regularization=1.0, early_stopping=True,
                      validation_fraction=0.1, random_state=RANDOM_STATE)


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = (z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def model_path(model: str, variant: str, n: int) -> Path:
    return MODELS_DIR / f"{model}_{variant}_N{n}.joblib"


def make_model(model: str):
    if model == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(**LOGREG_KWARGS))
    return HistGradientBoostingClassifier(**BOOSTED_KWARGS)


def evaluate(clf, X_tr, y_tr, X_te, y_te) -> dict:
    train_acc = accuracy_score(y_tr, clf.predict(X_tr))
    proba = clf.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_acc = accuracy_score(y_te, pred)
    auc = roc_auc_score(y_te, proba)
    lo, hi = wilson_ci(int((pred == y_te).sum()), len(y_te))
    return dict(train_accuracy=round(train_acc, 5), test_accuracy=round(test_acc, 5),
                acc_ci_low=round(lo, 5), acc_ci_high=round(hi, 5), auc=round(auc, 5))


def main(retrain: bool = False) -> None:
    for p in (FEATURES_NPZ, LABELS_PATH, SHARED_SPLIT):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run the earlier steps first.")
    RES.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    blob = np.load(FEATURES_NPZ)
    eval_cp = blob["eval_cp"]
    covered = blob["covered"]
    max_plies = int(blob["max_plies"])
    y = np.load(LABELS_PATH)
    print(f"features {eval_cp.shape}, white-win rate {y.mean():.4f}")

    grid = [n for n in N_GRID if n <= max_plies]

    saved = np.load(SHARED_SPLIT)
    train_idx, test_idx = saved["train_idx"], saved["test_idx"]
    np.savez(SPLIT_COPY, train_idx=train_idx, test_idx=test_idx)
    y_train, y_test = y[train_idx], y[test_idx]
    majority = int(round(y_train.mean()))
    baseline = accuracy_score(y_test, np.full_like(y_test, majority))
    print(f"split train {len(train_idx):,} / test {len(test_idx):,}; baseline {baseline:.4f}")

    rows = []
    counters = {}
    for n in grid:
        Xn = eval_cp[:, :n]
        cov_all_n = covered[:, :n].all(axis=1)

        for variant in ("impute", "covered"):
            if variant == "impute":
                tr_mask_idx, te_mask_idx = train_idx, test_idx
            else:
                tr_mask_idx = train_idx[cov_all_n[train_idx]]
                te_mask_idx = test_idx[cov_all_n[test_idx]]

            X_tr, X_te = Xn[tr_mask_idx], Xn[te_mask_idx]
            y_tr, y_te = y[tr_mask_idx], y[te_mask_idx]
            # Baseline per population: the covered variant has its own class balance.
            maj = int(round(y_tr.mean()))
            base_v = accuracy_score(y_te, np.full_like(y_te, maj))

            for model in ("logreg", "boosted"):
                mp = model_path(model, variant, n)
                key = (model, variant)
                counters.setdefault(key, {"trained": 0, "reused": 0})
                if mp.exists() and not retrain:
                    clf = joblib.load(mp)
                    counters[key]["reused"] += 1
                else:
                    clf = make_model(model)
                    clf.fit(X_tr, y_tr)
                    joblib.dump(clf, mp)
                    counters[key]["trained"] += 1
                m = evaluate(clf, X_tr, y_tr, X_te, y_te)
                rows.append(dict(
                    model=model, variant=variant, n_moves=n,
                    n_train=len(tr_mask_idx), n_test=len(te_mask_idx),
                    **m,
                    baseline_accuracy=round(base_v, 5),
                    lift_over_baseline=round(m["test_accuracy"] - base_v, 5),
                ))
        print(f"  N={n:>2} done "
              f"[logreg/impute test={next(r['test_accuracy'] for r in rows if r['model']=='logreg' and r['variant']=='impute' and r['n_moves']==n):.4f}]")

    header = list(rows[0].keys())
    with open(METRICS_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in header) + "\n")

    def best(model, variant):
        mr = [r for r in rows if r["model"] == model and r["variant"] == variant]
        b = max(r["test_accuracy"] for r in mr)
        knee = next(r["n_moves"] for r in mr if r["test_accuracy"] >= b - 0.005)
        return round(b, 5), int(knee)

    summary = {
        "experiment": "H1 third approach: engine-evaluation features",
        "compares_against": ["step 1 (logistic regression on tokens)",
                             "step 2 (trees on tokens)"],
        "n_games": int(eval_cp.shape[0]),
        "white_win_rate": float(y.mean()),
        "shared_split_from": str(SHARED_SPLIT),
        "n_grid": grid,
        "majority_baseline_full_pop": round(float(baseline), 5),
        "best": {f"{m}_{v}": best(m, v)
                 for m in ("logreg", "boosted") for v in ("impute", "covered")},
        "feature": "per-ply White-perspective centipawn eval sequence (first N plies)",
        "models_dir": str(MODELS_DIR),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== train_eval_by_n: DONE ===")
    print(f"  baseline (full pop) : {baseline:.4f}")
    for k, (b, knee) in summary["best"].items():
        print(f"  best {k:16s}: {b:.4f} (knee N={knee})")
    print(f"  metrics  : {METRICS_CSV}")
    print(f"  elapsed  : {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true",
                        help="Force refit of every model, ignoring saved ones.")
    args = parser.parse_args()
    main(retrain=args.retrain)
