"""H3 step 2d: the increment comparison -- a quasi-natural experiment.

180+0 and 180+2 have the SAME base time. The second returns two seconds per
move, which changes the clock cost of thinking while leaving the position, the
opening theory and the board itself untouched.

That yields a falsifiable prediction. If the burn penalty is a clock-management
channel -- as the competing-risks decomposition says -- then it must SHRINK
under increment, because time spent early is partly refunded over the following
moves. If the penalty were positional, increment would not matter.

This is quasi-experimental, NOT a clean natural experiment: players CHOOSE their
time control, so assignment is not close to random the way an enrolment cutoff
is. The script therefore also reports covariate balance between the two groups
so a reader can judge comparability rather than take it on trust.

Outputs: results/H3/increment_experiment.csv / .json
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
ARMS = ["180+0", "180+2"]


def spread_stat(rows: np.ndarray) -> float:
    q, y = rows[:, 0], rows[:, 1]
    a, b = y[q == 0], y[q == 4]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return b.mean() - a.mean()


def paired_difference_and_matching(fit, hold, summary) -> dict:
    """Two things the raw arm-vs-arm comparison above cannot settle.

    1. Overlapping confidence intervals are NOT a test of a difference. The
       shrinkage needs its own bootstrap interval, resampling both arms.

    2. The balance table shows the arms differ by ~90 Elo, which is exactly the
       self-selection worry. Recomputing the contrast INSIDE each rating band
       removes the main observable imbalance -- the matching idea from the
       course's causal-inference material -- and reports whether the shrinkage
       survives.
    """
    rng = np.random.default_rng(h3lib.RANDOM_SEED)

    def arm_arrays(arm, frame_fit, frame_hold):
        f_a = frame_fit[frame_fit.tc_raw == arm]
        h_a = frame_hold[frame_hold.tc_raw == arm]
        if len(f_a) < 500 or len(h_a) < 500:
            return None
        edges = h3lib.quintile_edges(f_a[COL].to_numpy())
        q = h3lib.assign_quintile(h_a[COL].to_numpy(), edges)
        return np.column_stack([q, h_a.white_won.to_numpy().astype(float)])

    def spread(rows):
        a, b = rows[rows[:, 0] == 0][:, 1], rows[rows[:, 0] == 4][:, 1]
        return np.nan if len(a) == 0 or len(b) == 0 else b.mean() - a.mean()

    # --- 1. bootstrap the DIFFERENCE in spreads ---
    A, B = arm_arrays("180+0", fit, hold), arm_arrays("180+2", fit, hold)
    diffs = np.empty(h3lib.BOOTSTRAP_RESAMPLES)
    for i in range(h3lib.BOOTSTRAP_RESAMPLES):
        sa = A[rng.integers(0, len(A), len(A))]
        sb = B[rng.integers(0, len(B), len(B))]
        diffs[i] = 100 * (spread(sb) - spread(sa))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = 100 * (spread(B) - spread(A))

    # --- 2. the same contrast inside each rating band ---
    per_band = {}
    for band in sorted(set(hold.rating_band)):
        fb, hb = fit[fit.rating_band == band], hold[hold.rating_band == band]
        a, b = arm_arrays("180+0", fb, hb), arm_arrays("180+2", fb, hb)
        if a is None or b is None:
            continue
        per_band[band] = {
            "n_180+0": int(len(a)), "n_180+2": int(len(b)),
            "spread_180+0_pp": float(100 * spread(a)),
            "spread_180+2_pp": float(100 * spread(b)),
            "shrinkage_pp": float(100 * (spread(b) - spread(a))),
        }

    shr = [v["shrinkage_pp"] for v in per_band.values()]
    return {
        "shrinkage_pp": float(point),
        "shrinkage_ci95_pp": [float(lo), float(hi)],
        "shrinkage_significant": bool(lo > 0 or hi < 0),
        "per_rating_band": per_band,
        "bands_with_positive_shrinkage": int(sum(s > 0 for s in shr)),
        "bands_total": len(shr),
        "median_band_shrinkage_pp": float(np.median(shr)) if shr else None,
    }


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load(primary_speeds_only=False)
    df = df[df.tc_raw.isin(ARMS)]
    fit, hold = df[df.is_fit], df[~df.is_fit]

    rows, summary = [], {}
    for arm in ARMS:
        f_a, h_a = fit[fit.tc_raw == arm], hold[hold.tc_raw == arm]
        edges = h3lib.quintile_edges(f_a[COL].to_numpy())
        q = h3lib.assign_quintile(h_a[COL].to_numpy(), edges)
        y = h_a.white_won.to_numpy().astype(float)
        lo, hi = h3lib.bootstrap_ci(np.column_stack([q, y]), spread_stat)

        for qi in range(5):
            m = q == qi
            rows.append({"arm": arm, "quintile": qi + 1, "n": int(m.sum()),
                         "white_win_rate": float(y[m].mean())})

        summary[arm] = {
            "n_holdout": int(len(h_a)),
            "q1_white_win": float(y[q == 0].mean()),
            "q5_white_win": float(y[q == 4].mean()),
            "spread_pp": float(100 * (y[q == 4].mean() - y[q == 0].mean())),
            "ci95_pp": [100 * lo, 100 * hi],
            # covariate balance -- the honesty check on self-selection
            "balance": {
                "mean_elo": float(h_a.mean_elo.mean()),
                "median_elo": float(h_a.mean_elo.median()),
                "mean_plies": float(h_a.n_plies_with_clock.mean()),
                "time_forfeit_rate": float((h_a.termination == "Time forfeit").mean()),
                "white_win_rate": float(y.mean()),
                "mean_burn_tot": float(h_a[f"burn_tot_{N}"].mean()),
            },
        }

    a, b = summary["180+0"], summary["180+2"]
    shrink = a["spread_pp"] - b["spread_pp"]
    verdict = ("consistent with a clock-management channel"
               if b["spread_pp"] > a["spread_pp"] else
               "NOT consistent with a clock-management channel")

    pd.DataFrame(rows).to_csv(paths.RESULTS / "increment_experiment.csv", index=False)
    (paths.RESULTS / "increment_experiment.json").write_text(json.dumps(
        {"n_plies": N, "arms": summary,
         "prediction": "increment should SHRINK the burn penalty",
         "shrinkage_pp": shrink, "verdict": verdict,
         "caveat": "quasi-experimental: players self-select into time controls"},
        indent=2) + "\n")

    print("=== increment comparison, same 180s base ===\n")
    for arm, d in summary.items():
        print(f"  {arm}  n={d['n_holdout']:6,}  Q1={100*d['q1_white_win']:5.2f}% -> "
              f"Q5={100*d['q5_white_win']:5.2f}%   spread={d['spread_pp']:+6.2f} pp  "
              f"CI=[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}]")
    print(f"\n  penalty shrinks by {shrink:.2f} pp with a 2s increment -> {verdict}")

    extra = paired_difference_and_matching(fit, hold, summary)
    obj = json.loads((paths.RESULTS / "increment_experiment.json").read_text())
    obj["difference_test"] = extra
    (paths.RESULTS / "increment_experiment.json").write_text(json.dumps(obj, indent=2) + "\n")

    print(f"\n  bootstrap on the DIFFERENCE: {extra['shrinkage_pp']:+.2f} pp "
          f"CI=[{extra['shrinkage_ci95_pp'][0]:+.2f}, {extra['shrinkage_ci95_pp'][1]:+.2f}]  "
          f"{'SIGNIFICANT' if extra['shrinkage_significant'] else 'NOT SIGNIFICANT'}")
    print(f"  shrinkage positive in {extra['bands_with_positive_shrinkage']}/{extra['bands_total']} "
          f"rating bands, median {extra['median_band_shrinkage_pp']:+.2f} pp")
    print("\n  per rating band (matched contrast):")
    for b, v in extra["per_rating_band"].items():
        print(f"    {b:12s} 180+0={v['spread_180+0_pp']:+6.2f}  180+2={v['spread_180+2_pp']:+6.2f}"
              f"  shrink={v['shrinkage_pp']:+6.2f}  (n={v['n_180+0']:,}/{v['n_180+2']:,})")

    print("\n=== covariate balance (self-selection check) ===")
    bal = pd.DataFrame({arm: summary[arm]["balance"] for arm in ARMS}).T
    print(bal.round(4).to_string())


if __name__ == "__main__":
    main()
