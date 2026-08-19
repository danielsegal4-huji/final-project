"""Check that the headline result isn't an artifact of different openings
being played at different rating levels.

compute_band_significance.py's eligible-opening set differs from band to
band - low bands and high bands don't necessarily field the same openings
often enough to test. That's itself the course's confounding concern: a
change in S_b across bands could reflect a change in *which openings get
compared*, not a change in any opening's own behavior. The course's answer to
that kind of confounding is matching (09-stats26 p56-59): compare the same
units across conditions, not just raw group summaries.

Restricts to the ECO-3 codes that are eligible (n_o * p_bar_b(1-p_bar_b) >= 5)
in every rating band, and reruns the low-vs-high headline test on that matched
panel only. If the matched-panel result points the same direction as the
full-panel headline in results/H2/evaluation_summary.json, the conclusion
survives; if it flips, the full-panel result was likely driven by which
openings are even played at each rating, not real per-opening behavior.

Output: results/H2/robustness_matched_openings.json

Run:  python robustness_matched_openings.py
"""

from __future__ import annotations

import sys
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402  (needs the path above)
ART = paths.ARTIFACTS
RES = paths.RESULTS

DETAIL_CSV = ART / "opening_effects_eco3.csv"
FULL_SUMMARY_JSON = RES / "evaluation_summary.json"
OUT_JSON = RES / "robustness_matched_openings.json"


def two_sided_p(z: float) -> float:
    return float(2 * norm.sf(abs(z))) if math.isfinite(z) else float("nan")


def band_S(g: pd.DataFrame) -> tuple[float | None, int]:
    k = len(g)
    if k == 0:
        return None, 0
    return float(g["sig"].mean()), k


def main() -> None:
    if not DETAIL_CSV.exists():
        raise FileNotFoundError(f"Missing {DETAIL_CSV}. Run compute_band_significance.py first.")
    RES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DETAIL_CSV)
    n_bands = df["band"].nunique()

    eligible = df[df["eligible"]]
    bands_per_opening = eligible.groupby("opening")["band"].nunique()
    matched = sorted(bands_per_opening[bands_per_opening == n_bands].index.tolist())

    print(f"openings eligible in all {n_bands} bands: {len(matched)}")

    matched_rows = eligible[eligible["opening"].isin(matched)]
    per_band = {int(b): band_S(g) for b, g in matched_rows.groupby("band")}
    bands_sorted = sorted(per_band)

    result = dict(
        n_matched_openings=len(matched),
        matched_openings=matched,
        per_band_S_b={str(b): per_band[b][0] for b in bands_sorted},
        per_band_K_b={str(b): per_band[b][1] for b in bands_sorted},
    )

    if len(bands_sorted) >= 2:
        low_b, high_b = bands_sorted[0], bands_sorted[-1]
        s_low, k_low = per_band[low_b]
        s_high, k_high = per_band[high_b]
        se_low = math.sqrt(s_low * (1 - s_low) / k_low) if k_low else 0.0
        se_high = math.sqrt(s_high * (1 - s_high) / k_high) if k_high else 0.0
        denom = math.sqrt(se_low**2 + se_high**2)
        z = (s_low - s_high) / denom if denom > 0 else float("nan")
        result["matched_headline_test"] = dict(
            low_band=low_b, high_band=high_b,
            S_low=round(s_low, 5), S_high=round(s_high, 5),
            K_low=k_low, K_high=k_high,
            z_headline=round(z, 4) if math.isfinite(z) else None,
            p_headline=round(two_sided_p(z), 6) if math.isfinite(z) else None,
        )
    else:
        result["matched_headline_test"] = None
        print("fewer than 2 bands have matched openings; headline test skipped")

    if FULL_SUMMARY_JSON.exists():
        with open(FULL_SUMMARY_JSON, encoding="utf-8") as fh:
            full = json.load(fh)
        result["full_panel_headline_test"] = full.get("headline_test")
    else:
        result["full_panel_headline_test"] = None
        print(f"note: {FULL_SUMMARY_JSON} not found, no full-panel comparison included")

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("=== robustness_matched_openings: DONE ===")
    if result["matched_headline_test"]:
        print(f"  matched:    {result['matched_headline_test']}")
    if result["full_panel_headline_test"]:
        print(f"  full panel: {result['full_panel_headline_test']}")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
