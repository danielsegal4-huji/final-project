"""H3 step 2e: the clock and the moves on the same axes.

H1 asked how much of the result the first N plies of MOVES explain, and found
almost nothing that never plateaued. This asks the same question of the same
opening, using only the CLOCK, and puts the two curves side by side.

The comparison is not perfectly controlled and the writeup says so: H1's numbers
come from its own 717,135-game population and its own random split, while these
come from this pipeline's holdout. Both use the same even-Elo window and the
same definition of N, which is as close as two separately-built pipelines get.

Outputs: results/H3/clock_vs_moves.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths  # noqa: E402

N_GRID = [4, 6, 10, 16, 20]


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load()
    fit, hold = df[df.is_fit], df[~df.is_fit]
    yf = fit.white_won.to_numpy().astype(float)
    yh = hold.white_won.to_numpy().astype(float)
    base = float((yh == (1.0 if yf.mean() >= .5 else 0.0)).mean())

    h1 = pd.read_csv(paths.H1_METRICS) if paths.H1_METRICS.exists() else None
    rows = []
    for n in N_GRID:
        c = f"burn_diff_{n}"
        m = h3lib.Logistic().fit(fit[[c]].to_numpy(), yf)
        p = m.predict_proba(hold[[c]].to_numpy())
        row = {"n_plies": n, "h3_accuracy": h3lib.accuracy(yh, p), "h3_auc": h3lib.auc(yh, p),
               "h3_baseline": base, "h3_n_holdout": len(yh), "h3_coefficient": float(m.beta[1])}
        if h1 is not None:
            r = h1[h1.n_moves == n]
            if len(r):
                row["h1_accuracy"] = float(r.iloc[0].test_accuracy)
                row["h1_auc"] = float(r.iloc[0].auc)
                row["h1_baseline"] = float(r.iloc[0].baseline_accuracy)
                row["h1_n_features"] = int(r.iloc[0].n_features)
        rows.append(row)

    out = pd.DataFrame(rows)
    out["h3_lift"] = (out.h3_accuracy - out.h3_baseline).round(5)
    if "h1_accuracy" in out:
        out["h1_lift"] = (out.h1_accuracy - out.h1_baseline).round(5)
    out.to_csv(paths.RESULTS / "clock_vs_moves.csv", index=False)
    print(out.round(5).to_string(index=False))
    print("\n  H3 uses ONE feature at every N; H1's feature count is the h1_n_features column.")


if __name__ == "__main__":
    main()
