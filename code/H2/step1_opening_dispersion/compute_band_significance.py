"""Step 2 of the H2 pipeline: per-opening significance and the band-level
spread metric, at three independent opening granularities.

For each granularity (ECO-3 code, ECO family, 6-ply move prefix) and each
rating band: every opening's win rate p_hat = x_o/n_o is tested against the
band's pooled rate p_bar_b with a one-sample proportion Z-test (the same
Z = (observed-null)/SE structure as the course's vitamin-D example,
09-stats26 p129-139), restricted to cells where the binomial-normal
approximation holds (n_o * p_bar_b*(1-p_bar_b) >= MIN_CELL_NP, the course's
own np>5 rule, p93). An opening is "significant" if its 95% CI excludes
p_bar_b (CI/test duality, p140-142).

S_b, the fraction of tested openings flagged significant in band b, is the
band's spread metric. Under the null of no real per-opening effect, ~5% of
openings would be flagged by chance alone (the course's own Type I error
discussion, p137/457) - so S_b is judged against that 5% baseline, not zero.
The headline test compares S_b between the lowest and highest rating band via
a difference-in-proportions Z-test (p83).

Filters games to |rating_gap| <= EVEN_ELO_WINDOW before any of this - the
rating-gap confound H1 already isolated (09-stats26's confounding material).

Outputs per granularity (unprefixed = primary ECO-3):
  results/H2/{tag}significance_by_band.csv
  results/H2/{tag}evaluation_summary.json
  artifacts/H2/opening_effects_{name}.csv   (per-opening detail, for
                                              compute_top_opening_movers.py and
                                              the step2 robustness checks)

Run:  python compute_band_significance.py
"""

from __future__ import annotations

import sys
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
RES = paths.RESULTS

# Must match build_labeled_openings.py's RATING_BAND_EDGES - both define the
# same 200-Elo bands; band membership itself was already computed at build
# time, this copy is only used to label band_low/band_high/band_mid here.
RATING_BAND_EDGES = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400]

EVEN_ELO_WINDOW = 70    # max |WhiteElo - BlackElo|, same confound control as H1
MIN_CELL_NP = 5         # course's np>5 rule for the binomial-normal approximation
Z_CRIT = 1.96            # 95% two-sided critical value

# (dataframe column, output-file prefix, human label)
GRANULARITIES = [
    ("eco3", "", "ECO-3 code"),
    ("eco_family", "fam_", "ECO family"),
    ("move_prefix6", "prefix_", "6-ply move prefix"),
]


def two_sided_p(z: float) -> float:
    return float(2 * norm.sf(abs(z))) if math.isfinite(z) else float("nan")


def band_bounds(band_idx: int) -> tuple[float, float, float]:
    lo = RATING_BAND_EDGES[band_idx]
    hi = RATING_BAND_EDGES[band_idx + 1]
    return lo, hi, (lo + hi) / 2


def main() -> None:
    if not paths.LABELED_GAMES_PARQUET.exists():
        raise FileNotFoundError(
            f"Missing {paths.LABELED_GAMES_PARQUET}. Run build_labeled_openings.py first."
        )
    RES.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = pq.read_table(paths.LABELED_GAMES_PARQUET).to_pandas()
    df = df[df["rating_gap"].abs() <= EVEN_ELO_WINDOW].copy()
    n_bands = len(RATING_BAND_EDGES) - 1
    n_games_total = len(df)
    print(f"games after |gap|<={EVEN_ELO_WINDOW} filter: {n_games_total:,}")

    for col, tag, label in GRANULARITIES:
        # Pooled rate per band, from every game in the band (not just games in
        # eligible opening cells) - the null every opening is tested against.
        band_rate = df.groupby("band")["white_win"].agg(["mean", "size"])
        band_rate.columns = ["p_bar_b", "n_games_band"]

        grp = df.groupby(["band", col])["white_win"].agg(["sum", "count"]).reset_index()
        grp.columns = ["band", "opening", "x_o", "n_o"]
        grp = grp.merge(band_rate, left_on="band", right_index=True)
        grp["p_hat"] = grp["x_o"] / grp["n_o"]

        null_var = grp["p_bar_b"] * (1 - grp["p_bar_b"])
        se0 = np.sqrt(null_var / grp["n_o"])
        grp["z"] = np.where(se0 > 0, (grp["p_hat"] - grp["p_bar_b"]) / se0, np.nan)
        grp["eligible"] = (grp["n_o"] * null_var) >= MIN_CELL_NP

        se_sample = np.sqrt(grp["p_hat"] * (1 - grp["p_hat"]) / grp["n_o"])
        grp["ci_low"] = (grp["p_hat"] - Z_CRIT * se_sample).clip(lower=0.0)
        grp["ci_high"] = (grp["p_hat"] + Z_CRIT * se_sample).clip(upper=1.0)
        grp["sig"] = grp["eligible"] & (grp["z"].abs() >= Z_CRIT)

        detail_path = ART / f"opening_effects_{col}.csv"
        grp.sort_values(["band", "opening"]).to_csv(detail_path, index=False)

        eligible = grp[grp["eligible"]]
        band_summary = (
            eligible.groupby("band")
            .agg(K_b=("sig", "size"), S_b=("sig", "mean"))
            .reindex(range(n_bands), fill_value=0)
        )
        band_summary["K_b"] = band_summary["K_b"].astype(int)
        band_summary["se_S_b"] = np.where(
            band_summary["K_b"] > 0,
            np.sqrt(band_summary["S_b"] * (1 - band_summary["S_b"]) / band_summary["K_b"].clip(lower=1)),
            np.nan,
        )
        band_summary = band_summary.join(band_rate).reindex(range(n_bands))
        band_summary["n_games_band"] = band_summary["n_games_band"].fillna(0).astype(int)

        rows = []
        for b in range(n_bands):
            lo, hi, mid = band_bounds(b)
            r = band_summary.loc[b]
            rows.append(
                dict(
                    band=b,
                    band_low=lo,
                    band_high=hi,
                    band_mid=mid,
                    n_games_band=int(r["n_games_band"]),
                    p_bar_b=round(float(r["p_bar_b"]), 5) if pd.notna(r["p_bar_b"]) else None,
                    K_b=int(r["K_b"]),
                    S_b=round(float(r["S_b"]), 5) if pd.notna(r["S_b"]) else None,
                    se_S_b=round(float(r["se_S_b"]), 5) if pd.notna(r["se_S_b"]) else None,
                )
            )

        band_csv = RES / f"{tag}significance_by_band.csv"
        header = list(rows[0].keys())
        with open(band_csv, "w", encoding="utf-8", newline="") as fh:
            fh.write(",".join(header) + "\n")
            for r in rows:
                fh.write(",".join("" if r[k] is None else str(r[k]) for k in header) + "\n")

        # Headline test: lowest vs highest band that actually has openings tested.
        usable = [r for r in rows if r["K_b"] > 0]
        headline = None
        if len(usable) >= 2:
            low, high = usable[0], usable[-1]
            se_low = low["se_S_b"] or 0.0
            se_high = high["se_S_b"] or 0.0
            denom = math.sqrt(se_low**2 + se_high**2)
            z_headline = (low["S_b"] - high["S_b"]) / denom if denom > 0 else float("nan")
            headline = dict(
                low_band=low["band"], high_band=high["band"],
                S_low=low["S_b"], S_high=high["S_b"],
                K_low=low["K_b"], K_high=high["K_b"],
                z_headline=round(z_headline, 4) if math.isfinite(z_headline) else None,
                p_headline=round(two_sided_p(z_headline), 6) if math.isfinite(z_headline) else None,
            )

        pearson_r = None
        if len(usable) >= 2:
            mids = np.array([r["band_mid"] for r in usable])
            spreads = np.array([r["S_b"] for r in usable])
            if mids.std() > 0 and spreads.std() > 0:
                pearson_r = round(float(np.corrcoef(mids, spreads)[0, 1]), 4)

        summary = dict(
            granularity=label,
            even_elo_window=EVEN_ELO_WINDOW,
            rating_band_edges=RATING_BAND_EDGES,
            min_cell_np=MIN_CELL_NP,
            z_crit=Z_CRIT,
            n_games_after_gap_filter=n_games_total,
            n_bands_with_tested_openings=len(usable),
            headline_test=headline,
            pearson_r_band_mid_vs_S_b=pearson_r,
            band_table=str(band_csv.name),
            opening_detail_table=str(detail_path.name),
        )
        summary_path = RES / f"{tag}evaluation_summary.json"
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        print(f"\n[{label}]")
        print(f"  {band_csv.name}: " + ", ".join(
            f"b{r['band']}=S{r['S_b']}(K={r['K_b']})" for r in rows))
        if headline:
            print(f"  headline: S_low={headline['S_low']} S_high={headline['S_high']} "
                  f"Z={headline['z_headline']} p={headline['p_headline']}")
        print(f"  pearson r (band_mid vs S_b): {pearson_r}")

    print(f"\n=== compute_band_significance: DONE ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
