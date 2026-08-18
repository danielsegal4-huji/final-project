"""H3 step 2c: what is the clock signal worth against the alternatives?

The project spec requires stating what a prediction model is compared against
and how ground truth was obtained. Ground truth here is the result Lichess
recorded at the end of the game -- no labelling, no annotation, no judgement.

Four baselines:
  B1  majority class (always White)      the floor; also H1's baseline
  B2  rating gap only                    the population is restricted to +/-70
                                         Elo, so this tests whether the clock
                                         effect is a rating effect in disguise
  B3  H1's move tokens at the same N     READ from results/H1/metrics_by_n.csv
                                         rather than recomputed, so H3 cannot
                                         accidentally restate H1's result
  B4  White base rate per speed class    guards against a composition artifact

Everything is fitted on the fit half and scored on the holdout half.

Outputs: results/H3/baselines.csv, results/H3/baselines.json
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


def dummies(s: pd.Series, levels) -> np.ndarray:
    """One-hot with the first level dropped (it is absorbed by the intercept)."""
    return np.column_stack([(s == lv).to_numpy().astype(float) for lv in levels[1:]])


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load()
    fit, hold = df[df.is_fit], df[~df.is_fit]
    yf = fit.white_won.to_numpy().astype(float)
    yh = hold.white_won.to_numpy().astype(float)

    speeds = h3lib.PRIMARY_SPEEDS
    bands = sorted(df.rating_band.unique())
    res = []

    # ---- B1: majority class ----
    maj = 1.0 if yf.mean() >= 0.5 else 0.0
    res.append({"model": "B1: majority class (always White)", "n_holdout": len(yh),
                "accuracy": float((yh == maj).mean()), "auc": 0.5, "source": ""})

    def add(name, Xf, Xh):
        m = h3lib.Logistic().fit(Xf, yf)
        p = m.predict_proba(Xh)
        res.append({"model": name, "n_holdout": len(yh),
                    "accuracy": h3lib.accuracy(yh, p), "auc": h3lib.auc(yh, p),
                    "source": ""})
        return m

    # ---- B2: rating gap only ----
    add("B2: rating gap only",
        fit[["rating_gap"]].to_numpy(), hold[["rating_gap"]].to_numpy())

    # ---- B3: H1's move tokens, read from H1's own results ----
    if paths.H1_METRICS.exists():
        h1 = pd.read_csv(paths.H1_METRICS)
        r = h1[h1.n_moves == N]
        if len(r):
            r = r.iloc[0]
            res.append({"model": f"B3: H1 move tokens at N={N}",
                        "n_holdout": 143427,
                        "accuracy": float(r.test_accuracy), "auc": float(r.auc),
                        "source": str(paths.H1_METRICS)})

    # ---- B4: White base rate per speed ----
    rate = fit.groupby("tc_class", observed=True)["white_won"].mean()
    p4 = hold.tc_class.map(rate).to_numpy()
    res.append({"model": "B4: White base rate per speed", "n_holdout": len(yh),
                "accuracy": h3lib.accuracy(yh, p4), "auc": h3lib.auc(yh, p4),
                "source": ""})

    # ---- H3 models ----
    m_burn = add("H3: burn_diff alone", fit[[COL]].to_numpy(), hold[[COL]].to_numpy())
    add("H3: burn_diff + speed + band",
        np.column_stack([fit[COL].to_numpy(), dummies(fit.tc_class, speeds), dummies(fit.rating_band, bands)]),
        np.column_stack([hold[COL].to_numpy(), dummies(hold.tc_class, speeds), dummies(hold.rating_band, bands)]))
    m_both = add("H3: burn_diff + rating gap",
                 fit[[COL, "rating_gap"]].to_numpy(), hold[[COL, "rating_gap"]].to_numpy())

    # ---- is the clock effect just rating in disguise? ----
    r = float(np.corrcoef(df[COL], df.rating_gap)[0, 1])
    orth = {
        "burn_coefficient_alone": float(m_burn.beta[1]),
        "burn_coefficient_controlling_rating_gap": float(m_both.beta[1]),
        "rating_gap_coefficient": float(m_both.beta[2]),
        "pearson_r_burn_vs_rating_gap": r,
        "burn_coefficient_shift_pct": float(
            100 * (m_both.beta[1] - m_burn.beta[1]) / m_burn.beta[1]),
    }

    out = pd.DataFrame(res)
    b1 = out.loc[0, "accuracy"]
    out["lift_over_B1"] = (out.accuracy - b1).round(5)
    out.to_csv(paths.RESULTS / "baselines.csv", index=False)
    (paths.RESULTS / "baselines.json").write_text(json.dumps(
        {"n_plies": N, "n_fit": int(len(fit)), "n_holdout": int(len(hold)),
         "note": "B3 is H1's own holdout number on its 717,135-game population "
                 "and a different split; every other row is this pipeline's holdout.",
         "results": res, "orthogonality": orth}, indent=2) + "\n")

    print(out[["model", "n_holdout", "accuracy", "auc", "lift_over_B1"]].to_string(index=False))
    print("\n--- is the clock effect just rating in disguise? ---")
    for k, v in orth.items():
        print(f"  {k:42s} {v: .6f}")


if __name__ == "__main__":
    main()
