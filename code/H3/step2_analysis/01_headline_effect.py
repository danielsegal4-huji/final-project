"""H3 step 2a: does opening clock burn predict the result?

The treatment is burn_diff -- the share of its own base time White spent over
its first five moves, minus Black's. Quintile CUT POINTS come off the fit half;
every reported win rate is computed on the holdout half, so the bins are not a
function of the data they are evaluated on.

Conditioned on speed class throughout, and on speed x rating band for the
figure grid, because a pooled number could be a composition artifact: speed
classes have different base rates and different burn distributions.

Outputs: results/H3/burn_quintiles.csv, results/H3/headline_effect.json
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
MIN_CELL = 200          # a quintile cell below this is not reported


def spread_stat(rows: np.ndarray) -> float:
    """Q5 win rate minus Q1 win rate, from an (n,2) array of [quintile, won]."""
    q, y = rows[:, 0], rows[:, 1]
    q1, q5 = y[q == 0], y[q == 4]
    if len(q1) == 0 or len(q5) == 0:
        return np.nan
    return q5.mean() - q1.mean()


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load()
    fit, hold = df[df.is_fit], df[~df.is_fit]

    rows, summary = [], {}
    for speed in h3lib.PRIMARY_SPEEDS:
        f_s, h_s = fit[fit.tc_class == speed], hold[hold.tc_class == speed]
        edges = h3lib.quintile_edges(f_s[COL].to_numpy())
        q = h3lib.assign_quintile(h_s[COL].to_numpy(), edges)
        y = h_s.white_won.to_numpy().astype(float)

        for qi in range(5):
            m = q == qi
            rows.append({"speed": speed, "rating_band": "ALL", "quintile": qi + 1,
                         "n": int(m.sum()), "white_win_rate": float(y[m].mean()),
                         "mean_burn_diff": float(h_s[COL].to_numpy()[m].mean())})

        lo, hi = h3lib.bootstrap_ci(np.column_stack([q, y]), spread_stat)
        summary[speed] = {
            "n_holdout": int(len(h_s)),
            "quintile_edges_from_fit": [float(e) for e in edges],
            "white_win_rate_overall": float(y.mean()),
            "white_win_rate_q1": float(y[q == 0].mean()),
            "white_win_rate_q5": float(y[q == 4].mean()),
            "q5_minus_q1_pp": float(100 * (y[q == 4].mean() - y[q == 0].mean())),
            "ci95_pp": [100 * lo, 100 * hi],
            "crosses_zero": bool(lo < 0 < hi),
        }

        # conditioned: speed x rating band, for the small-multiples figure
        for band in h3lib.FIGURE_BANDS:
            h_b = h_s[h_s.rating_band == band]
            if len(h_b) < MIN_CELL * 5:
                continue
            qb = h3lib.assign_quintile(h_b[COL].to_numpy(), edges)
            yb = h_b.white_won.to_numpy().astype(float)
            for qi in range(5):
                m = qb == qi
                if m.sum() < MIN_CELL:
                    continue
                rows.append({"speed": speed, "rating_band": band, "quintile": qi + 1,
                             "n": int(m.sum()), "white_win_rate": float(yb[m].mean()),
                             "mean_burn_diff": float(h_b[COL].to_numpy()[m].mean())})

    pd.DataFrame(rows).to_csv(paths.RESULTS / "burn_quintiles.csv", index=False)
    out = {"n_plies": N, "feature": COL, "bootstrap_resamples": h3lib.BOOTSTRAP_RESAMPLES,
           "random_seed": h3lib.RANDOM_SEED, "n_fit": int(len(fit)),
           "n_holdout": int(len(hold)), "by_speed": summary}
    (paths.RESULTS / "headline_effect.json").write_text(json.dumps(out, indent=2) + "\n")

    print(f"holdout n={len(hold):,}   feature={COL}\n")
    for s, d in summary.items():
        print(f"  {s:7s} n={d['n_holdout']:7,}  Q1={100*d['white_win_rate_q1']:5.2f}%"
              f" -> Q5={100*d['white_win_rate_q5']:5.2f}%   spread={d['q5_minus_q1_pp']:+6.2f} pp"
              f"  CI95=[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}]"
              f"  {'CROSSES ZERO' if d['crosses_zero'] else ''}")


if __name__ == "__main__":
    main()
