"""H3: confusion matrix and the metrics accuracy hides.

The evaluations deck (08-Evaluations26, p12) makes the point that accuracy hides
behaviour: two classifiers can both score 60% while one recognises positives well
and the other recognises negatives well. H1 used exactly this check and found its
decision tree was naming Black in 301 of 143,427 games -- it had effectively
learned to say "White" every time, which its accuracy number concealed.

The same check has to be run on the clock model before claiming it beats H1.
A model that only ever says "White" is not a model, whatever its accuracy.

Reports the confusion matrix, precision, recall, FP rate and F1 (p13, p17), at
the default 0.5 threshold and at the threshold that maximises F1, since the
classes here are imbalanced (White wins 51.5% of the time).

Outputs: results/H3/confusion_matrix.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths  # noqa: E402

N = h3lib.N_PRIMARY
COL = f"burn_diff_{N}"


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Confusion matrix in the deck's orientation, plus the derived metrics."""
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    P, Ng = tp + fn, fp + tn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / P if P else float("nan")
    fpr = fp / Ng if Ng else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": (tp + tn) / (P + Ng),
            "precision": prec, "recall_TPR": rec, "FP_rate": fpr, "F1": f1,
            "predicted_White_pct": 100 * (tp + fp) / (P + Ng),
            "actual_White_pct": 100 * P / (P + Ng)}


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load()
    fit, hold = df[df.is_fit], df[~df.is_fit]
    yf = fit.white_won.to_numpy().astype(float)
    yh = hold.white_won.to_numpy().astype(float)

    model = h3lib.Logistic().fit(fit[[COL]].to_numpy(), yf)
    p = model.predict_proba(hold[[COL]].to_numpy())

    at_half = metrics(yh, (p >= 0.5).astype(int))

    # Threshold sweep: the deck (p24) notes a probabilistic classifier is only a
    # classifier once a threshold is chosen, and 0.5 is not automatically right.
    grid = np.linspace(p.min(), p.max(), 200)
    f1s = []
    for t in grid:
        m = metrics(yh, (p >= t).astype(int))
        f1s.append((m["F1"] if m["F1"] == m["F1"] else -1, t))
    best_f1, best_t = max(f1s)
    at_best = metrics(yh, (p >= best_t).astype(int))

    # Majority-class baseline, for the "does it ever say Black?" comparison.
    base = metrics(yh, np.ones_like(yh, dtype=int))

    out = {
        "n_plies": N, "n_holdout": int(len(yh)), "auc": h3lib.auc(yh, p),
        "positive_class": "White wins",
        "at_threshold_0.5": at_half,
        "best_F1_threshold": float(best_t), "at_best_F1_threshold": at_best,
        "majority_baseline": base,
        "prediction_range": [float(p.min()), float(p.max())],
    }
    # H1's own confusion numbers, for context
    h1p = paths.RESULTS.parent / "H1" / "confusion_at_selected_n.json"
    if h1p.exists():
        out["h1_confusion_reference"] = json.loads(h1p.read_text())
    (paths.RESULTS / "confusion_matrix.json").write_text(json.dumps(out, indent=2) + "\n")

    def show(name, m):
        print(f"\n  --- {name} ---")
        print(f"     pred White |  TP {m['TP']:6,}   FP {m['FP']:6,}")
        print(f"     pred Black |  FN {m['FN']:6,}   TN {m['TN']:6,}")
        print(f"     accuracy {m['accuracy']:.4f}   precision {m['precision']:.4f}   "
              f"recall {m['recall_TPR']:.4f}   FPR {m['FP_rate']:.4f}   F1 {m['F1']:.4f}")
        print(f"     says White in {m['predicted_White_pct']:.1f}% of games "
              f"(actual White wins: {m['actual_White_pct']:.1f}%)")

    print(f"=== H3 clock model, N={N}, holdout n={len(yh):,}, AUC {out['auc']:.4f} ===")
    show("at threshold 0.5", at_half)
    show(f"at best-F1 threshold {best_t:.4f}", at_best)
    show("majority baseline (always White)", base)
    print(f"\n  predicted probability range: {p.min():.4f} to {p.max():.4f}")


if __name__ == "__main__":
    main()
