"""Step 3 of the H2 pipeline: how much of each rating band is actually covered
by openings that clear the np>5 eligibility bar.

Reads the primary (ECO-3) per-opening detail table that
compute_band_significance.py already computed (gap filter already applied
there), and reports, per band: how many distinct openings were played, how
many cleared MIN_CELL_NP, and what fraction of the band's games those
eligible openings account for. A band where eligible openings cover only a
small fraction of games means S_b for that band is estimated from a thin
slice of the population - worth knowing before trusting the headline test.

Output: results/H2/opening_coverage_by_band.csv

Run:  python profile_opening_coverage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
RES = paths.RESULTS

DETAIL_CSV = ART / "opening_effects_eco3.csv"
OUT_CSV = RES / "opening_coverage_by_band.csv"


def main() -> None:
    if not DETAIL_CSV.exists():
        raise FileNotFoundError(f"Missing {DETAIL_CSV}. Run compute_band_significance.py first.")
    RES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DETAIL_CSV)
    rows = []
    for band, g in df.groupby("band"):
        n_games_band = int(g["n_o"].sum())
        n_distinct = int(len(g))
        elig = g[g["eligible"]]
        n_eligible = int(len(elig))
        n_games_eligible = int(elig["n_o"].sum())
        coverage = n_games_eligible / n_games_band if n_games_band else 0.0
        rows.append(dict(
            band=int(band),
            n_games_band=n_games_band,
            n_distinct_openings=n_distinct,
            n_eligible_openings=n_eligible,
            n_games_in_eligible_openings=n_games_eligible,
            fraction_games_covered=round(coverage, 4),
        ))

    header = list(rows[0].keys())
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in header) + "\n")

    print("=== profile_opening_coverage: DONE ===")
    for r in rows:
        print(f"  band {r['band']}: {r['n_eligible_openings']}/{r['n_distinct_openings']} "
              f"openings eligible, covering {r['fraction_games_covered']:.1%} of "
              f"{r['n_games_band']:,} games")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
