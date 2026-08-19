"""Step 4 of the H2 pipeline: the openings most responsible for each band's
spread - the secondary diagnostic that explains *why* S_b looks the way it
does, playing the role H1's confusion-matrix dump played there.

Reads the primary (ECO-3) per-opening detail table and, per band, reports the
TOP_K eligible openings with the largest |Z| against the band's pooled rate,
whichever direction (over- or under-performing).

Output: results/H2/top_opening_effects_by_band.csv

Run:  python compute_top_opening_movers.py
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
OUT_CSV = RES / "top_opening_effects_by_band.csv"

TOP_K = 5


def main() -> None:
    if not DETAIL_CSV.exists():
        raise FileNotFoundError(f"Missing {DETAIL_CSV}. Run compute_band_significance.py first.")
    RES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DETAIL_CSV)
    elig = df[df["eligible"]].copy()
    elig["abs_z"] = elig["z"].abs()

    rows = []
    for band, g in elig.groupby("band"):
        top = g.sort_values("abs_z", ascending=False).head(TOP_K)
        for rank, (_, r) in enumerate(top.iterrows(), 1):
            rows.append(dict(
                band=int(band),
                rank=rank,
                eco3=r["opening"],
                n_o=int(r["n_o"]),
                p_hat=round(float(r["p_hat"]), 4),
                p_bar_b=round(float(r["p_bar_b"]), 4),
                z=round(float(r["z"]), 3),
                direction="above" if r["z"] > 0 else "below",
                significant=bool(r["sig"]),
            ))

    header = list(rows[0].keys()) if rows else [
        "band", "rank", "eco3", "n_o", "p_hat", "p_bar_b", "z", "direction", "significant"
    ]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in header) + "\n")

    print(f"=== compute_top_opening_movers: DONE ({len(rows)} rows) ===")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
