"""H3: the increment comparison redone with propensity-score matching.

The course's treatment of confounding in observational data (09-stats26, p56-p59)
prescribes exactly this: when you cannot randomise, model each unit's probability
of *receiving the treatment* with a logistic regression on covariates, call that
the propensity score, and pair treated with untreated units that were equally
likely to be treated. It is the named remedy for the situation we are in --
players choose their own time control, so the 180+2 arm is not comparable to the
180+0 arm as it stands (the arms differ by about 90 Elo).

Honest limitation, stated here and in the writeup: the only genuinely
pre-treatment covariates this dataset offers are the two ratings. Game length and
forfeit rate are consequences of the treatment and must not be matched on. So
this is finer-grained rating matching rather than the rich multi-covariate
matching of the smoking example in the notes, and it cannot adjust for anything
unobserved -- as p59 says, "we'll never know if we actually adjusted for
everything."

Outputs: results/H3/propensity_matching.json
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
CALIPER = 0.01          # max allowed propensity distance within a matched pair


def spread(rows: np.ndarray) -> float:
    a, b = rows[rows[:, 0] == 0][:, 1], rows[rows[:, 0] == 4][:, 1]
    return np.nan if len(a) == 0 or len(b) == 0 else b.mean() - a.mean()


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load(primary_speeds_only=False)
    df = df[df.tc_raw.isin(["180+0", "180+2"])].copy()
    df["treated"] = (df.tc_raw == "180+2").astype(float)

    # --- propensity score: P(chose the increment | pre-treatment covariates) ---
    X = df[["mean_elo", "rating_gap"]].to_numpy()
    model = h3lib.Logistic().fit(X, df.treated.to_numpy())
    df["pscore"] = model.predict_proba(X)

    t = df[df.treated == 1].copy()
    c = df[df.treated == 0].copy()

    # --- nearest-neighbour matching on the score, without replacement ---
    c = c.sort_values("pscore").reset_index(drop=True)
    c_scores = c.pscore.to_numpy()
    used = np.zeros(len(c), dtype=bool)
    t_idx, c_idx = [], []
    for i, ps in enumerate(t.pscore.to_numpy()):
        j = np.searchsorted(c_scores, ps)
        best, best_d = -1, np.inf
        for k in range(max(0, j - 30), min(len(c), j + 30)):
            if used[k]:
                continue
            d = abs(c_scores[k] - ps)
            if d < best_d:
                best, best_d = k, d
        if best >= 0 and best_d <= CALIPER:
            used[best] = True
            t_idx.append(i); c_idx.append(best)

    tm = t.iloc[t_idx]
    cm = c.iloc[c_idx]

    def arm_spread(frame):
        fit_ = frame[frame.is_fit]
        hold_ = frame[~frame.is_fit]
        src = fit_ if len(fit_) > 500 else frame
        edges = h3lib.quintile_edges(src[COL].to_numpy())
        q = h3lib.assign_quintile(hold_[COL].to_numpy(), edges)
        y = hold_.white_won.to_numpy().astype(float)
        arr = np.column_stack([q, y])
        lo, hi = h3lib.bootstrap_ci(arr, spread)
        return 100 * spread(arr), [100 * lo, 100 * hi], int(len(hold_))

    s_t, ci_t, n_t = arm_spread(tm)
    s_c, ci_c, n_c = arm_spread(cm)

    # Overlapping intervals are not a test of a difference -- bootstrap it directly.
    def arm_array(frame):
        fit_ = frame[frame.is_fit]; hold_ = frame[~frame.is_fit]
        src = fit_ if len(fit_) > 500 else frame
        edges = h3lib.quintile_edges(src[COL].to_numpy())
        return np.column_stack([h3lib.assign_quintile(hold_[COL].to_numpy(), edges),
                                hold_.white_won.to_numpy().astype(float)])
    A, B = arm_array(cm), arm_array(tm)
    rng = np.random.default_rng(h3lib.RANDOM_SEED)
    diffs = np.empty(h3lib.BOOTSTRAP_RESAMPLES)
    for i in range(h3lib.BOOTSTRAP_RESAMPLES):
        sa = A[rng.integers(0, len(A), len(A))]
        sb = B[rng.integers(0, len(B), len(B))]
        diffs[i] = 100 * (spread(sb) - spread(sa))
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])

    out = {
        "method": "propensity-score matching, nearest neighbour, caliper 0.01",
        "covariates": ["mean_elo", "rating_gap"],
        "note": "Only pre-treatment covariates are used. Game length and forfeit rate "
                "are consequences of the treatment and are deliberately excluded.",
        "n_before": {"180+0": int(len(c)), "180+2": int(len(t))},
        "n_matched_pairs": int(len(t_idx)),
        "balance_before": {
            "mean_elo_180+0": float(c.mean_elo.mean()),
            "mean_elo_180+2": float(t.mean_elo.mean()),
            "abs_diff": float(abs(c.mean_elo.mean() - t.mean_elo.mean())),
        },
        "balance_after": {
            "mean_elo_180+0": float(cm.mean_elo.mean()),
            "mean_elo_180+2": float(tm.mean_elo.mean()),
            "abs_diff": float(abs(cm.mean_elo.mean() - tm.mean_elo.mean())),
        },
        "spread_180+0_pp": s_c, "ci_180+0": ci_c, "n_holdout_180+0": n_c,
        "spread_180+2_pp": s_t, "ci_180+2": ci_t, "n_holdout_180+2": n_t,
        "shrinkage_pp": s_t - s_c,
        "shrinkage_ci95_pp": [float(d_lo), float(d_hi)],
        "shrinkage_significant": bool(d_lo > 0 or d_hi < 0),
    }
    (paths.RESULTS / "propensity_matching.json").write_text(json.dumps(out, indent=2) + "\n")

    b0, b1 = out["balance_before"], out["balance_after"]
    print("=== propensity-score matching on the increment comparison ===\n")
    print(f"  matched pairs: {out['n_matched_pairs']:,} "
          f"(from {out['n_before']['180+2']:,} treated / {out['n_before']['180+0']:,} control)\n")
    print("  covariate balance (mean Elo):")
    print(f"    before matching : 180+0 = {b0['mean_elo_180+0']:.1f}   "
          f"180+2 = {b0['mean_elo_180+2']:.1f}   gap = {b0['abs_diff']:.1f}")
    print(f"    after  matching : 180+0 = {b1['mean_elo_180+0']:.1f}   "
          f"180+2 = {b1['mean_elo_180+2']:.1f}   gap = {b1['abs_diff']:.1f}\n")
    print(f"  penalty 180+0 (no increment): {s_c:+6.2f} pp  CI [{ci_c[0]:+.2f}, {ci_c[1]:+.2f}]")
    print(f"  penalty 180+2 (2s increment): {s_t:+6.2f} pp  CI [{ci_t[0]:+.2f}, {ci_t[1]:+.2f}]")
    print(f"  shrinkage after matching    : {out['shrinkage_pp']:+6.2f} pp  "
          f"CI [{d_lo:+.2f}, {d_hi:+.2f}]  "
          f"{'SIGNIFICANT' if out['shrinkage_significant'] else 'not significant'}")


if __name__ == "__main__":
    main()
