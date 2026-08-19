"""Check that the headline result doesn't depend on how strictly the
rating-gap confound is controlled.

compute_band_significance.py fixes EVEN_ELO_WINDOW=70 (H1's own choice) to
hold the rating-gap confound fixed (09-stats26's confounding material).
Reruns the same low-vs-high headline test - primary ECO-3 granularity only,
this is a sensitivity check, not a fourth method - at gap windows
30/70/150/300 and reports how the result moves. If the conclusion only shows
up at one arbitrary window, it isn't trustworthy.

Output: results/H2/robustness_gapwindow_sweep.csv

Run:  python robustness_gapwindow_sweep.py
"""

from __future__ import annotations

import sys
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
RES = paths.RESULTS

GAP_WINDOWS = [30, 70, 150, 300]
RATING_BAND_EDGES = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400]
MIN_CELL_NP = 5
Z_CRIT = 1.96

OUT_CSV = RES / "robustness_gapwindow_sweep.csv"


def two_sided_p(z: float) -> float:
    return float(2 * norm.sf(abs(z))) if math.isfinite(z) else float("nan")


def headline_for_window(df: pd.DataFrame, gap_window: int) -> dict:
    sub = df[df["rating_gap"].abs() <= gap_window]
    n_bands = len(RATING_BAND_EDGES) - 1

    band_rate = sub.groupby("band")["white_win"].agg(["mean", "size"])
    band_rate.columns = ["p_bar_b", "n_games_band"]

    grp = sub.groupby(["band", "eco3"])["white_win"].agg(["sum", "count"]).reset_index()
    grp.columns = ["band", "opening", "x_o", "n_o"]
    grp = grp.merge(band_rate, left_on="band", right_index=True)
    grp["p_hat"] = grp["x_o"] / grp["n_o"]

    null_var = grp["p_bar_b"] * (1 - grp["p_bar_b"])
    se0 = np.sqrt(null_var / grp["n_o"])
    grp["z"] = np.where(se0 > 0, (grp["p_hat"] - grp["p_bar_b"]) / se0, np.nan)
    grp["eligible"] = (grp["n_o"] * null_var) >= MIN_CELL_NP
    grp["sig"] = grp["eligible"] & (grp["z"].abs() >= Z_CRIT)

    elig = grp[grp["eligible"]]
    per_band = elig.groupby("band")["sig"].agg(["mean", "size"]).reindex(range(n_bands))
    usable = per_band.dropna()

    row = dict(gap_window=gap_window, n_games=int(len(sub)),
               n_bands_usable=int(len(usable)))
    if len(usable) >= 2:
        low = usable.iloc[0]
        high = usable.iloc[-1]
        s_low, k_low = float(low["mean"]), int(low["size"])
        s_high, k_high = float(high["mean"]), int(high["size"])
        se_low = math.sqrt(s_low * (1 - s_low) / k_low) if k_low else 0.0
        se_high = math.sqrt(s_high * (1 - s_high) / k_high) if k_high else 0.0
        denom = math.sqrt(se_low**2 + se_high**2)
        z = (s_low - s_high) / denom if denom > 0 else float("nan")
        row.update(
            K_low=k_low, S_low=round(s_low, 5),
            K_high=k_high, S_high=round(s_high, 5),
            z_headline=round(z, 4) if math.isfinite(z) else None,
            p_headline=round(two_sided_p(z), 6) if math.isfinite(z) else None,
        )
    else:
        row.update(K_low=None, S_low=None, K_high=None, S_high=None,
                    z_headline=None, p_headline=None)
    return row


def main() -> None:
    if not paths.LABELED_GAMES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing {paths.LABELED_GAMES_PARQUET}. Run build_labeled_openings.py first."
        )
    RES.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(paths.LABELED_GAMES_PARQUET,
                        columns=["white_win", "band", "eco3", "rating_gap"]).to_pandas()

    rows = [headline_for_window(df, w) for w in GAP_WINDOWS]

    header = list(rows[0].keys())
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join("" if r[k] is None else str(r[k]) for k in header) + "\n")

    print("=== robustness_gapwindow_sweep: DONE ===")
    for r in rows:
        print(f"  gap<={r['gap_window']:>3}: n={r['n_games']:,}  "
              f"S_low={r['S_low']} S_high={r['S_high']} "
              f"Z={r['z_headline']} p={r['p_headline']}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
