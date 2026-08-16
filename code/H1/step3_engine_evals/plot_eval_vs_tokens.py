"""Overlay the engine-eval curves on the token-based curves (shared N <= 14 window).

All approaches share the same games and train/test split, so the curves are
directly comparable; the eval approach only reaches N = 14, where the eval
database's coverage ends. Plotted with a 95% Wilson band on the headline eval
curve and the majority-class baseline.

Inputs: results/H1/eval_metrics_by_n.csv,
results/H1/metrics_by_n.csv,
results/H1/tree_metrics_by_n.csv.
Output: figures/H1/h1_eval_vs_tokens_accuracy_vs_n.png (300 dpi).

Run:  python plot_eval_vs_tokens.py
"""

from __future__ import annotations

import sys
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
RES = paths.RESULTS
FIG = paths.FIGURES
LOGREG_CSV = paths.RESULTS / "metrics_by_n.csv"
TREE_CSV = paths.RESULTS / "tree_metrics_by_n.csv"
EVAL_CSV = RES / "eval_metrics_by_n.csv"
OUT_PNG = FIG / "h1_eval_vs_tokens_accuracy_vs_n.png"

# Okabe-Ito colorblind-safe palette; gray baseline.
COL_EVAL = "#0072B2"
COL_LOGREG = "#E69F00"
COL_TREE = "#009E73"
COL_BASE = "#999999"

XMAX = 14   # the eval approach's reach


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def series(rows, xmax=XMAX):
    n = [int(r["n_moves"]) for r in rows if int(r["n_moves"]) <= xmax]
    acc = [float(r["test_accuracy"]) for r in rows if int(r["n_moves"]) <= xmax]
    return n, acc


def main() -> None:
    for p in (EVAL_CSV, LOGREG_CSV, TREE_CSV):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run the training scripts first.")
    FIG.mkdir(parents=True, exist_ok=True)

    eval_rows = read_rows(EVAL_CSV)
    # Headline: the impute variant, whose population matches the token approaches.
    eval_lr = [r for r in eval_rows if r["model"] == "logreg" and r["variant"] == "impute"]
    eval_bt = [r for r in eval_rows if r["model"] == "boosted" and r["variant"] == "impute"]

    n_e, acc_e = series(eval_lr)
    lo_e = [float(r["acc_ci_low"]) for r in eval_lr if int(r["n_moves"]) <= XMAX]
    hi_e = [float(r["acc_ci_high"]) for r in eval_lr if int(r["n_moves"]) <= XMAX]
    n_eb, acc_eb = series(eval_bt)

    n_lr, acc_lr = series(read_rows(LOGREG_CSV))
    tree_rows = [r for r in read_rows(TREE_CSV) if r["model"] == "boosted"]
    n_tr, acc_tr = series(tree_rows)
    baseline = float(eval_lr[0]["baseline_accuracy"])

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    ax.fill_between(n_e, lo_e, hi_e, color=COL_EVAL, alpha=0.15, linewidth=0,
                    label="Eval model 95% CI")
    ax.plot(n_e, acc_e, "-o", color=COL_EVAL, markersize=5, linewidth=2.4,
            label="Engine-eval features (logistic reg.)")
    ax.plot(n_eb, acc_eb, "--o", color=COL_EVAL, markersize=3, linewidth=1.3,
            alpha=0.7, label="Engine-eval features (boosted)")
    ax.plot(n_lr, acc_lr, "-s", color=COL_LOGREG, markersize=4, linewidth=2,
            label="Move tokens, logistic reg. (approach 1)")
    ax.plot(n_tr, acc_tr, "-^", color=COL_TREE, markersize=4, linewidth=2,
            label="Move tokens, boosted trees (approach 2)")
    ax.axhline(baseline, color=COL_BASE, linestyle=":", linewidth=1.6,
               label=f"Majority baseline ({baseline:.3f})")

    all_acc = acc_e + acc_eb + acc_lr + acc_tr
    ax.set_ylim(min(baseline - 0.005, min(all_acc) - 0.005), max(hi_e + all_acc) + 0.01)
    ax.set_xlim(0, XMAX + 1)
    ax.set_xlabel("Number of opening half-moves the model sees  (N plies)")
    ax.set_ylabel("Test accuracy  (predicting the winner)")
    ax.set_title(
        "Reading the opening through an engine vs. reading the raw moves:\n"
        "knowing who is ahead after N plies predicts no better than knowing the moves",
        fontsize=10.5, loc="left")

    for nn, aa, col in ((n_e, acc_e, COL_EVAL), (n_lr, acc_lr, COL_LOGREG),
                        (n_tr, acc_tr, COL_TREE)):
        if nn:
            ax.annotate(f"{aa[-1]:.3f}", xy=(nn[-1], aa[-1]), xytext=(6, 0),
                        textcoords="offset points", fontsize=8, color=col, va="center")

    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    print(f"wrote {OUT_PNG}")
    print(f"  baseline={baseline:.4f}  eval-LR best(N<=14)={max(acc_e):.4f}  "
          f"tokens-LR={max(acc_lr):.4f}  tokens-tree={max(acc_tr):.4f}")


if __name__ == "__main__":
    main()
